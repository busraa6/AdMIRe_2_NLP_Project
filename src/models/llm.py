"""LLM client with Gemini primary, OpenAI fallback, and SQLite disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

from src.config import ModelConfig


_CACHE_DB = Path(".llm_cache.db")


def _get_cache_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_CACHE_DB))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)"
    )
    return conn


def _cache_key(func_name: str, args: str) -> str:
    raw = f"{func_name}::{args}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_get(key: str) -> str | None:
    conn = _get_cache_conn()
    row = conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row[0] if row else None


def _cache_set(key: str, value: str) -> None:
    conn = _get_cache_conn()
    conn.execute(
        "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)", (key, value)
    )
    conn.commit()
    conn.close()


class LLMClient:
    """LLM client: Gemini primary, OpenAI fallback, with disk cache."""

    def __init__(self, config: ModelConfig | None = None):
        self.config = config or ModelConfig()
        self._gemini = None
        self._openai = None

    def _init_gemini(self):
        if self._gemini is not None:
            return True
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return False
        try:
            from google import genai
            self._gemini = genai.Client(api_key=api_key)
            return True
        except Exception as e:
            print(f"[LLM] Gemini init failed: {e}")
            return False

    def _init_openai(self):
        if self._openai is not None:
            return True
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return False
        try:
            from openai import OpenAI
            self._openai = OpenAI(api_key=api_key)
            return True
        except Exception as e:
            print(f"[LLM] OpenAI init failed: {e}")
            return False

    def generate(self, prompt: str, cache_name: str = "generate") -> str:
        """Generate a text response. Uses cache, then Gemini, then OpenAI."""
        key = _cache_key(cache_name, prompt)
        cached = _cache_get(key)
        if cached is not None:
            return cached

        result = None
        # Try Gemini first
        if self._init_gemini():
            try:
                response = self._gemini.models.generate_content(
                    model=self.config.gemini_model,
                    contents=prompt,
                )
                result = response.text
            except Exception as e:
                print(f"[LLM] Gemini generate failed: {e}")

        # Fallback to OpenAI
        if result is None and self._init_openai():
            try:
                response = self._openai.chat.completions.create(
                    model=self.config.openai_model,
                    messages=[{"role": "user", "content": prompt}],
                )
                result = response.choices[0].message.content
            except Exception as e:
                print(f"[LLM] OpenAI generate failed: {e}")

        if result is None:
            raise RuntimeError(
                "No LLM available. Set GEMINI_API_KEY or OPENAI_API_KEY."
            )

        _cache_set(key, result)
        return result

    def generate_json(self, prompt: str, cache_name: str = "generate_json") -> dict:
        """Generate a JSON response from the LLM."""
        full_prompt = (
            prompt
            + "\n\nRespond ONLY with valid JSON. No markdown, no code fences, no extra text."
        )

        key = _cache_key(cache_name, full_prompt)
        cached = _cache_get(key)
        if cached is not None:
            return json.loads(cached)

        result = None

        # Try Gemini with JSON mode
        if self._init_gemini():
            try:
                response = self._gemini.models.generate_content(
                    model=self.config.gemini_model,
                    contents=full_prompt,
                    config={"response_mime_type": "application/json"},
                )
                result = response.text
            except Exception as e:
                print(f"[LLM] Gemini JSON generate failed: {e}")

        # Fallback to OpenAI with JSON mode
        if result is None and self._init_openai():
            try:
                response = self._openai.chat.completions.create(
                    model=self.config.openai_model,
                    messages=[{"role": "user", "content": full_prompt}],
                    response_format={"type": "json_object"},
                )
                result = response.choices[0].message.content
            except Exception as e:
                print(f"[LLM] OpenAI JSON generate failed: {e}")

        if result is None:
            raise RuntimeError(
                "No LLM available. Set GEMINI_API_KEY or OPENAI_API_KEY."
            )

        # Clean up and parse
        text = result.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        parsed = json.loads(text)
        _cache_set(key, json.dumps(parsed))
        return parsed
