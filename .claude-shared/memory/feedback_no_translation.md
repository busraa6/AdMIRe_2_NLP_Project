---
name: No translation for non-English PIEs
description: User explicitly wants PIEs and sentences used in their original language, not translated to English
type: feedback
---

Do NOT translate non-English PIEs or sentences to English in LLM prompts. Use the expressions and context sentences in their original language.

**Why:** The user corrected the plan which initially included "prompt includes instruction to translate compound/sentence first, then analyze." They want the original language preserved.

**How to apply:** In sense classification, paraphrase generation, and all LLM prompts, pass the PIE and sentence as-is regardless of language.
