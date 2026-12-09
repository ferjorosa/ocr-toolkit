"""Tests for the JSON extraction helper."""

import json

import pytest

from ocr_toolkit.models.dots_mocr.json_extract import extract_json

# --- happy path ------------------------------------------------------------


def test_pure_json_array():
    text = '[{"bbox": [0, 0, 10, 10], "category": "Text", "text": "hi"}]'
    result = extract_json(text)
    assert result == [{"bbox": [0, 0, 10, 10], "category": "Text", "text": "hi"}]


def test_empty_array():
    assert extract_json("[]") == []


# --- markdown fences -------------------------------------------------------


def test_json_inside_markdown_fence():
    text = '```json\n[{"bbox": [0, 0, 10, 10], "category": "Text"}]\n```'
    result = extract_json(text)
    assert result == [{"bbox": [0, 0, 10, 10], "category": "Text"}]


def test_json_inside_bare_fence():
    text = '```\n[{"bbox": [0, 0, 10, 10]}]\n```'
    result = extract_json(text)
    assert result == [{"bbox": [0, 0, 10, 10]}]


# --- preamble / trailing text ---------------------------------------------


def test_preamble_text_before_json():
    text = 'Here is the layout information:\n[{"bbox": [0, 0, 10, 10]}]'
    result = extract_json(text)
    assert result == [{"bbox": [0, 0, 10, 10]}]


def test_trailing_text_after_json():
    text = '[{"bbox": [0, 0, 10, 10]}]\n\nSee [note] for details.'
    result = extract_json(text)
    assert result == [{"bbox": [0, 0, 10, 10]}]


def test_preamble_and_fences():
    text = 'Sure! Here are the results:\n\n```json\n[{"bbox": [0, 0, 10, 10]}]\n```\n'
    result = extract_json(text)
    assert result == [{"bbox": [0, 0, 10, 10]}]


# --- failure cases ---------------------------------------------------------


def test_truncated_json_returns_none():
    """Truncated JSON should not be salvaged — retry handles that."""
    text = '[{"bbox": [0, 0, 100, 100], "category": "Tex'
    assert extract_json(text) is None


def test_truncated_array_with_one_complete_cell_returns_none():
    """Even if one cell is complete, a truncated array is not valid JSON."""
    text = '[{"bbox": [0, 0, 100, 100], "category": "Text", "text": "hi"},'
    assert extract_json(text) is None


def test_non_json_text_returns_none():
    assert extract_json("this is not json at all") is None


def test_empty_string_returns_none():
    assert extract_json("") is None


def test_valid_json_dict_returns_none():
    """A valid JSON object (not array) is not what we expect."""
    assert extract_json('{"key": "value"}') is None


@pytest.mark.parametrize(
    "text",
    [
        '{"cells": [],',
        'Layout results:\n{"cells": [],',
        '```json\n{"cells": []}\n```',
        '```json\n{"cells": [],\n```',
        "```json\n[] extra text inside the fence\n```",
        '"[]"',
        "[]]",
        "Layout results:\n[[],\n",
    ],
)
def test_rejects_responses_without_one_top_level_array(text):
    assert extract_json(text) is None


# --- realistic model output ------------------------------------------------


def test_realistic_multi_cell_output():
    cells = [
        {"bbox": [0, 0, 800, 50], "category": "Title", "text": "El Heraldo"},
        {"bbox": [0, 50, 800, 200], "category": "Text", "text": "Madrid..."},
        {"bbox": [0, 200, 400, 400], "category": "Picture"},
    ]
    text = json.dumps(cells)
    result = extract_json(text)
    assert result == cells
    assert len(result) == 3
