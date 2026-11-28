"""
JSON extraction from model responses.

Model responses are usually clean JSON, but sometimes wrapped in markdown
fences or preceded by explanatory text. This module provides a minimal
extractor that handles those cases without attempting to salvage truncated
or syntactically broken output.
"""

from __future__ import annotations

import json
import re

# Matches a JSON array: the first '[' to its matching ']'. Non-greedy on the
# content with a fallback to greedy, so we capture the full array even when
# the model adds trailing text.
_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def extract_json(text: str) -> list | None:
    """
    Extract a JSON array from *text*.

    Tries, in order:

    1. Direct ``json.loads`` — the happy path (clean JSON, ~90% of cases).
    2. Regex extraction of the first ``[...]`` block — handles markdown fences
       (```` ```json ... ``` ````) and preamble text.

    Returns ``None`` when no valid JSON array can be extracted. Does NOT
    attempt to repair truncated or syntactically broken JSON.
    """
    # Happy path: the response is already valid JSON.
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        pass
    else:
        if isinstance(parsed, list):
            return parsed
        # Valid JSON but not an array (e.g. a dict) — not what we expect.
        return None

    # Fallback: extract the first [...] block (handles markdown fences + preamble).
    match = _JSON_ARRAY_RE.search(text)
    if match is None:
        return None

    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError:
        return None

    return parsed if isinstance(parsed, list) else None
