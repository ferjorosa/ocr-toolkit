"""Validation and compatibility of saved OCR page results."""

import copy
import json

import pytest

from ocr_toolkit.models.result import ParseResult, validate_block


def page_payload():
    return {
        "schema_version": 1,
        "cells": [{"bbox": [0, 0, 100, 80], "category": "Text", "text": "España"}],
        "raw_response": "raw model output",
        "filtered": False,
        "finish_reason": "stop",
        "page_width": 100,
        "page_height": 80,
        "total_prompt_tokens": 10,
        "total_completion_tokens": 5,
        "model_id": "dots.mocr",
    }


def test_versioned_json_roundtrip_preserves_page_and_model():
    result = ParseResult.from_dict(page_payload())
    text = result.to_json()
    assert "España" in text
    assert json.loads(text)["schema_version"] == 1
    assert ParseResult.from_json(text) == result


def test_versioned_page_loads_with_missing_optional_fields():
    payload = page_payload()
    for name in ("model_id", "total_prompt_tokens", "total_completion_tokens"):
        payload.pop(name)
    result = ParseResult.from_dict(payload)
    assert result.model_id is None
    assert result.total_prompt_tokens == result.total_completion_tokens == 0
    assert ParseResult.from_json(result.to_json()) == result


def test_extra_page_metadata_is_accepted():
    payload = page_payload()
    payload["processing_metadata"] = {"source": "page.png"}
    assert ParseResult.from_dict(payload).model_id == "dots.mocr"


@pytest.mark.parametrize("version", [None, 0, 2, "1", True])
def test_unsupported_or_invalid_schema_version_rejected(version):
    payload = page_payload()
    if version is None:
        payload.pop("schema_version")
    else:
        payload["schema_version"] = version
    with pytest.raises(ValueError, match="schema version"):
        ParseResult.from_dict(payload)


@pytest.mark.parametrize("payload", [[], None, {"page_width": 100}])
def test_non_page_payload_rejected(payload):
    with pytest.raises(ValueError):
        ParseResult.from_dict(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("page_width", 0),
        ("filtered", True),
        ("cells", {}),
        ("total_prompt_tokens", -1),
    ],
)
def test_invalid_page_fields_rejected(field, value):
    with pytest.raises(ValueError):
        ParseResult.from_dict({**page_payload(), field: value})


def test_failure_result_preserves_response_and_diagnostic():
    payload = {
        **page_payload(),
        "cells": None,
        "filtered": True,
        "error": "Malformed bounding box",
        "finish_reason": "length",
    }
    result = ParseResult.from_dict(payload)
    assert ParseResult.from_json(result.to_json()) == result
    assert result.raw_response == payload["raw_response"]
    assert result.error == "Malformed bounding box"


@pytest.mark.parametrize(
    "bbox",
    [
        [],
        [0, 1, 2],
        [0, 1, 2, 3, 4],
        [0, 0, "bad", 1],
        [False, 0, 1, 1],
        [0, 0, float("inf"), 1],
        [float("nan"), 0, 1, 1],
        [2, 0, 1, 1],
    ],
)
def test_malformed_coordinates_rejected(bbox):
    with pytest.raises(ValueError):
        validate_block({"bbox": bbox, "category": "Text"})


@pytest.mark.parametrize(
    "block",
    [
        1,
        None,
        {},
        {"bbox": [0, 0, 1, 1]},
        {"bbox": [0, 0, 1, 1], "category": 1},
        {"bbox": [0, 0, 1, 1], "category": "Text", "text": []},
    ],
)
def test_malformed_blocks_rejected(block):
    with pytest.raises(ValueError):
        validate_block(block)


def test_numeric_strings_and_picture_without_text_are_supported():
    block = validate_block({"bbox": ["0", "1.5", "2", "3"], "category": "Picture"})
    assert block["bbox"] == [0, 1.5, 2, 3]
    assert "text" not in block


def test_out_of_page_coordinates_are_preserved_for_quality_checks():
    block = validate_block({"bbox": [-1, 0, 200, 100], "category": "Text"})
    assert block["bbox"] == [-1, 0, 200, 100]


def test_constructor_and_serializer_do_not_share_block_storage():
    payload = page_payload()
    original = copy.deepcopy(payload)
    result = ParseResult.from_dict(payload)
    payload["cells"][0]["bbox"][0] = 99
    assert result.to_dict()["cells"] == original["cells"]
    serialized = result.to_dict()
    serialized["cells"][0]["bbox"][0] = 88
    assert result.to_dict()["cells"] == original["cells"]
