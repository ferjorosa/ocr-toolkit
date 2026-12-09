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

_PAYLOAD_START = re.compile(r"```|\[|\{")
_JSON_FENCE = re.compile(
    r"```(?:json)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
_DECODER = json.JSONDecoder()


def extract_json(text: str) -> list[object] | None:
    """
    Decode one top-level JSON array from a model response.

    Allow surrounding prose and bare or JSON Markdown fences. Use the first
    payload boundary so a nested array inside a malformed payload stays invalid.
    """
    text = text.lstrip()
    if text.startswith('"'):
        return None
    start = _PAYLOAD_START.search(text)
    if start is None or start[0] == "{":
        return None

    try:
        if start[0] == "```":
            fence = _JSON_FENCE.match(text, start.start())
            if fence is None:
                return None
            parsed = json.loads(fence[1])
            end = fence.end()
        else:
            parsed, end = _DECODER.raw_decode(text, start.start())
    except json.JSONDecodeError:
        return None

    # Reject extra JSON structure immediately after the payload.
    if text[end:].lstrip().startswith(("[", "]", "{", "}", '"', ",", ":", "```")):
        return None
    return parsed if isinstance(parsed, list) else None
