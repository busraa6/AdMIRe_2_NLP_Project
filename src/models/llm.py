"""LLM client with Gemini primary, OpenAI fallback, and SQLite disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, UTC
from pathlib import Path

from src.config import ModelConfig


_CACHE_DB = Path(".llm_cache.db")
_CACHE_LOG = Path("llm_cache_log.jsonl")


def _ensure_cache_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache (
            key TEXT PRIMARY KEY,
            value TEXT,
            cache_name TEXT,
            provider TEXT,
            model TEXT,
            temperature REAL,
            prompt TEXT,
            raw_response TEXT,
            parsed_response TEXT,
            response_format TEXT,
            created_at TEXT
        )
        """
    )

    existing = {
        row[1] for row in conn.execute("PRAGMA table_info(cache)").fetchall()
    }
    required = {
        "cache_name": "TEXT",
        "provider": "TEXT",
        "model": "TEXT",
        "temperature": "REAL",
        "prompt": "TEXT",
        "raw_response": "TEXT",
        "parsed_response": "TEXT",
        "response_format": "TEXT",
        "created_at": "TEXT",
    }
    for column, column_type in required.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE cache ADD COLUMN {column} {column_type}")


def _get_cache_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_CACHE_DB))
    _ensure_cache_schema(conn)
    return conn


def _cache_key(
    cache_name: str,
    prompt: str,
    provider: str,
    model: str,
    temperature: float | None,
    response_format: str,
) -> str:
    raw = json.dumps(
        {
            "cache_name": cache_name,
            "prompt": prompt,
            "provider": provider,
            "model": model,
            "temperature": temperature,
            "response_format": response_format,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_get(key: str) -> str | None:
    conn = _get_cache_conn()
    row = conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row[0] if row else None


def _cache_set(
    key: str,
    value: str,
    *,
    cache_name: str,
    provider: str,
    model: str,
    temperature: float | None,
    prompt: str,
    raw_response: str,
    parsed_response: str | None,
    response_format: str,
) -> None:
    conn = _get_cache_conn()
    conn.execute(
        """
        INSERT OR REPLACE INTO cache (
            key, value, cache_name, provider, model, temperature,
            prompt, raw_response, parsed_response, response_format, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            key,
            value,
            cache_name,
            provider,
            model,
            temperature,
            prompt,
            raw_response,
            parsed_response,
            response_format,
            datetime.now(UTC).isoformat(),
        ),
    )
    conn.commit()
    conn.close()

    log_record = {
        "key": key,
        "value": value,
        "cache_name": cache_name,
        "provider": provider,
        "model": model,
        "temperature": temperature,
        "prompt": prompt,
        "raw_response": raw_response,
        "parsed_response": parsed_response,
        "response_format": response_format,
        "created_at": datetime.now(UTC).isoformat(),
    }
    with _CACHE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_record, ensure_ascii=False) + "\n")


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

    def _provider_routes(self) -> list[dict[str, str]]:
        routes = [
            {"provider": "gemini", "model": self.config.gemini_model},
            {"provider": "openai", "model": self.config.openai_model},
        ]
        if self.config.primary_llm == "openai":
            return [routes[1], routes[0]]
        return routes

    def _preferred_routes(self) -> list[dict[str, str]]:
        available = []
        if os.environ.get("GEMINI_API_KEY"):
            available.append({"provider": "gemini", "model": self.config.gemini_model})
        if os.environ.get("OPENAI_API_KEY"):
            available.append({"provider": "openai", "model": self.config.openai_model})
        if not available:
            return []

        primary = self.config.primary_llm
        preferred = [route for route in available if route["provider"] == primary]
        fallback = [route for route in available if route["provider"] != primary]
        return preferred + fallback

    def _lookup_cached(
        self,
        *,
        cache_name: str,
        prompt: str,
        response_format: str,
    ) -> str | None:
        routes = self._preferred_routes() or self._provider_routes()
        for route in routes:
            key = _cache_key(
                cache_name,
                prompt,
                route["provider"],
                route["model"],
                self.config.temperature,
                response_format,
            )
            cached = _cache_get(key)
            if cached is not None:
                return cached
        return None

    def generate(self, prompt: str, cache_name: str = "generate") -> str:
        """Generate a text response. Uses cache, then Gemini, then OpenAI."""
        cached = self._lookup_cached(
            cache_name=cache_name,
            prompt=prompt,
            response_format="text",
        )
        if cached is not None:
            return cached

        result = None
        provider = None
        model = None
        for route in self._preferred_routes() or self._provider_routes():
            if route["provider"] == "gemini":
                if not self._init_gemini():
                    continue
                try:
                    request_config = {}
                    if self.config.temperature is not None:
                        request_config["temperature"] = self.config.temperature
                    response = self._gemini.models.generate_content(
                        model=self.config.gemini_model,
                        contents=prompt,
                        config=request_config or None,
                    )
                    result = response.text
                    provider = "gemini"
                    model = self.config.gemini_model
                    break
                except Exception as e:
                    print(f"[LLM] Gemini generate failed: {e}")
            elif route["provider"] == "openai":
                if not self._init_openai():
                    continue
                try:
                    request = {
                        "model": self.config.openai_model,
                        "messages": [{"role": "user", "content": prompt}],
                    }
                    if self.config.temperature is not None:
                        request["temperature"] = self.config.temperature
                    if self.config.openai_reasoning_effort is not None:
                        request["reasoning_effort"] = self.config.openai_reasoning_effort
                    response = self._openai.chat.completions.create(**request)
                    result = response.choices[0].message.content
                    provider = "openai"
                    model = self.config.openai_model
                    break
                except Exception as e:
                    print(f"[LLM] OpenAI generate failed: {e}")

        if result is None:
            raise RuntimeError(
                "No LLM available. Set GEMINI_API_KEY or OPENAI_API_KEY."
            )

        key = _cache_key(
            cache_name,
            prompt,
            provider,
            model,
            self.config.temperature,
            "text",
        )
        _cache_set(
            key,
            result,
            cache_name=cache_name,
            provider=provider,
            model=model,
            temperature=self.config.temperature,
            prompt=prompt,
            raw_response=result,
            parsed_response=None,
            response_format="text",
        )
        return result

    def generate_json(self, prompt: str, cache_name: str = "generate_json") -> dict:
        """Generate a JSON response from the LLM."""
        full_prompt = (
            prompt
            + "\n\nRespond ONLY with valid JSON. No markdown, no code fences, no extra text."
        )

        cached = self._lookup_cached(
            cache_name=cache_name,
            prompt=full_prompt,
            response_format="json",
        )
        if cached is not None:
            return json.loads(cached)

        result = None
        provider = None
        model = None

        for route in self._preferred_routes() or self._provider_routes():
            if route["provider"] == "gemini":
                if not self._init_gemini():
                    continue
                try:
                    request_config = {"response_mime_type": "application/json"}
                    if self.config.temperature is not None:
                        request_config["temperature"] = self.config.temperature
                    response = self._gemini.models.generate_content(
                        model=self.config.gemini_model,
                        contents=full_prompt,
                        config=request_config,
                    )
                    result = response.text
                    provider = "gemini"
                    model = self.config.gemini_model
                    break
                except Exception as e:
                    print(f"[LLM] Gemini JSON generate failed: {e}")
            elif route["provider"] == "openai":
                if not self._init_openai():
                    continue
                try:
                    request = {
                        "model": self.config.openai_model,
                        "messages": [{"role": "user", "content": full_prompt}],
                        "response_format": {"type": "json_object"},
                    }
                    if self.config.temperature is not None:
                        request["temperature"] = self.config.temperature
                    if self.config.openai_reasoning_effort is not None:
                        request["reasoning_effort"] = self.config.openai_reasoning_effort
                    response = self._openai.chat.completions.create(**request)
                    result = response.choices[0].message.content
                    provider = "openai"
                    model = self.config.openai_model
                    break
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
        parsed_json = json.dumps(parsed, ensure_ascii=False, sort_keys=True)
        key = _cache_key(
            cache_name,
            full_prompt,
            provider,
            model,
            self.config.temperature,
            "json",
        )
        _cache_set(
            key,
            parsed_json,
            cache_name=cache_name,
            provider=provider,
            model=model,
            temperature=self.config.temperature,
            prompt=full_prompt,
            raw_response=result,
            parsed_response=parsed_json,
            response_format="json",
        )
        return parsed
