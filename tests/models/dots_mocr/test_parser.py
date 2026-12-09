"""
Tests for the dots.mocr parser.

The VLLMClient is mocked — no real server is needed. We verify prompt prefix
construction, bbox rescaling, and the JSON-failure path.
"""

import base64
import io
import json
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from ocr_toolkit.inference.client import InferenceResult, VLLMClient
from ocr_toolkit.models.dots_mocr.parser import PROMPT_LAYOUT_ALL, DotsMOCRParser
from ocr_toolkit.models.dots_mocr.resize import smart_resize
from ocr_toolkit.models.result import ParseResult
from ocr_toolkit.pipeline import Pipeline

# --- helpers ----------------------------------------------------------------


def _mock_client(response_text: str) -> MagicMock:
    """Build a mock VLLMClient whose async ``infer`` returns *response_text*."""
    client = MagicMock()
    client.infer = AsyncMock(
        return_value=InferenceResult(
            text=response_text,
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=20,
            elapsed=0.1,
        )
    )
    return client


def _make_cells_json(model_w: int, model_h: int) -> str:
    """
    Return model-output JSON with one cell in model-input coordinates.

    The cell bbox spans the full model-input image (0,0)-(model_w,model_h).
    After rescaling, it should map back to the original image's full extent.
    """
    cells = [
        {
            "bbox": [0, 0, model_w, model_h],
            "category": "Text",
            "text": "hello world",
        }
    ]
    return json.dumps(cells)


def _payload_image_size(payload: str) -> tuple[int, int]:
    """Decode a data-URL payload back to a PIL image and return its size."""
    # data:image/jpeg;base64,<...>
    b64 = payload.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(b64))).size


# --- parse ------------------------------------------------------------------


async def test_repetition_stop_rejects_even_complete_json_and_keeps_raw_output():
    text = _make_cells_json(800, 600)
    client = _mock_client(text)
    client.infer.return_value = InferenceResult(
        text=text,
        finish_reason="repetition",
        prompt_tokens=10,
        completion_tokens=200,
        elapsed=1.0,
    )
    async with DotsMOCRParser(client) as parser:
        result = await parser.parse(Image.new("RGB", (800, 600)))

        assert result.filtered is True
        assert result.cells is None
        assert result.raw_response == text
        assert result.finish_reason == "repetition"
        assert result.total_completion_tokens == 200


async def test_parse_returns_parse_result():
    client = _mock_client("[]")
    async with DotsMOCRParser(client) as parser:
        img = Image.new("RGB", (800, 600), (255, 255, 255))

        result = await parser.parse(img)

        assert isinstance(result, ParseResult)
        assert result.filtered is False
        assert result.cells == []
        assert (result.page_width, result.page_height) == (800, 600)
        assert (result.total_prompt_tokens, result.total_completion_tokens) == (10, 20)


async def test_parse_prepares_image_prompt_and_sampling_parameters():
    client = _mock_client("[]")
    async with DotsMOCRParser(client) as parser:
        img = Image.new("RGB", (800, 600), (255, 255, 255))

        await parser.parse(img, temperature=0.5, top_p=0.8, max_completion_tokens=4096)

        call_args = client.infer.call_args
        prompt = call_args.args[1]  # second positional arg
        assert prompt.startswith("<|img|><|imgpad|><|endofimg|>")
        assert PROMPT_LAYOUT_ALL in prompt
        assert call_args.kwargs == {
            "temperature": 0.5,
            "top_p": 0.8,
            "max_completion_tokens": 4096,
        }
        payload = call_args.args[0]
        assert payload.startswith("data:image/jpeg;base64,")
        height, width = smart_resize(600, 800)
        assert _payload_image_size(payload) == (width, height)


async def test_parse_json_failure_returns_filtered():
    client = _mock_client("this is not JSON")
    async with DotsMOCRParser(client) as parser:
        img = Image.new("RGB", (800, 600), (255, 255, 255))

        result = await parser.parse(img)

        assert result.filtered is True
        assert result.cells is None
        assert result.raw_response == "this is not JSON"
        assert result.error
        assert (result.page_width, result.page_height) == (800, 600)
        assert (result.total_prompt_tokens, result.total_completion_tokens) == (10, 20)


async def test_truncation_reason_survives_a_syntactically_complete_response():
    client = _mock_client("[]")
    client.infer.return_value = InferenceResult("[]", "length", 10, 20, 0.1)
    async with DotsMOCRParser(client) as parser:
        result = await parser.parse(Image.new("RGB", (80, 60)))
    assert result.finish_reason == "length"
    assert result.cells == []


async def test_malformed_block_rejects_whole_page_and_preserves_diagnostics():
    blocks = [
        {"bbox": [0, 0, 10, 10], "category": "Text", "text": "Valid prefix"},
        {"bbox": [0, 0, 1], "category": "Text"},
    ]
    raw = json.dumps(blocks)
    client = _mock_client(raw)
    async with DotsMOCRParser(client) as parser:
        result = await parser.parse(Image.new("RGB", (80, 60)))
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


async def test_pipeline_retries_malformed_object_with_nested_empty_array(tmp_path):
    inputs = tmp_path / "in"
    outputs = tmp_path / "out"
    inputs.mkdir()
    with Image.new("RGB", (56, 56)) as image:
        image.save(inputs / "page.png")
    malformed = '{"cells": [],'
    client = _mock_client(malformed)
    client.configuration.return_value = {}

    async with DotsMOCRParser(client) as parser:
        pipeline = Pipeline(parser, outputs)
        first = await pipeline.arun(inputs)
        saved = outputs / "page.png.json"
        diagnostic = ParseResult.from_json(saved.read_text(encoding="utf-8"))
        assert (first.failed, first.succeeded) == (1, 0)
        assert diagnostic.filtered and diagnostic.cells is None
        assert diagnostic.raw_response == malformed

        client.infer.return_value = replace(client.infer.return_value, text="[]")
        retry = await pipeline.arun(inputs)
    assert (retry.resumed, retry.succeeded) == (0, 1)
    assert ParseResult.from_json(saved.read_text(encoding="utf-8")).cells == []


async def test_parse_rescale_proportional_cell():
    """
    Quarter-point bbox rescales proportionally.

    A cell at the quarter-point of the model-input image should map to the
    quarter-point of the original image.
    """
    img = Image.new("RGB", (800, 600), (255, 255, 255))
    input_h, input_w = smart_resize(600, 800)
    quarter_cell = [
        {"bbox": [0, 0, input_w // 2, input_h // 2], "category": "Text", "text": "q"}
    ]
    client = _mock_client(json.dumps(quarter_cell))
    async with DotsMOCRParser(client) as parser:
        result = await parser.parse(img)

        assert result.cells is not None
        assert result.cells[0]["category"] == "Text"
        assert result.cells[0]["text"] == "q"
        bbox = result.cells[0]["bbox"]
        assert bbox[0] == 0
        assert bbox[1] == 0
        # Half of the model-input maps back to half of the original (±1 px).
        assert abs(bbox[2] - 400) <= 1
        assert abs(bbox[3] - 300) <= 1
