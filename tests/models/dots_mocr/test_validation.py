"""Malformed model responses produce diagnostic page results."""

import json
from unittest.mock import AsyncMock

import pytest

from ocr_toolkit.inference import InferenceResult, VLLMClient
from ocr_toolkit.models.dots_mocr import DotsMOCRParser
from ocr_toolkit.models.result import ParseResult


def test_truncation_reason_survives_a_syntactically_complete_response():
    response = InferenceResult("[]", "length", 10, 20, 0.1)
    parser = DotsMOCRParser(AsyncMock(spec=VLLMClient))
    result = parser._postprocess(response, (100, 100), 100, 100)
    assert result.finish_reason == "length"
    assert result.cells == []


def test_malformed_block_rejects_whole_page_and_preserves_diagnostics():
    blocks = [
        {"bbox": [0, 0, 10, 10], "category": "Text", "text": "Valid prefix"},
        {"bbox": [0, 0, 1], "category": "Text"},
    ]
    raw = json.dumps(blocks)
    parser = DotsMOCRParser(AsyncMock(spec=VLLMClient))
    response = InferenceResult(raw, "stop", 10, 20, 0.1)
    result = parser._postprocess(response, (100, 100), 100, 100)
    assert result.filtered
    assert result.cells is None
    assert result.error
    assert result.raw_response == raw
    assert result.model_id == "dots.mocr"
    assert result.total_completion_tokens == 20
    assert ParseResult.from_json(result.to_json()) == result


@pytest.mark.parametrize("options", [{"max_pixels": 0}, {"image_quality": 101}])
def test_invalid_parser_options_rejected(options):
    with pytest.raises(ValueError):
        DotsMOCRParser(AsyncMock(spec=VLLMClient), **options)
