"""Regression tests for page bounds and geometry filtering."""

import pytest

from ocr_toolkit import ParseResult
from ocr_toolkit.geometry import filter_blocks
from ocr_toolkit.pipeline.writer import count_out_of_bounds


def page_with_boxes(*boxes: list[float]) -> ParseResult:
    return ParseResult(
        cells=[{"category": "Text", "bbox": box} for box in boxes],
        raw_response="",
        filtered=False,
        finish_reason="stop",
        page_width=100,
        page_height=80,
    )


@pytest.mark.parametrize(
    ("box", "outside"),
    [
        ([-0.1, 0, 10, 10], 1),
        ([0, -1, 10, 10], 1),
        ([0, 0, 101, 10], 1),
        ([0, 0, 10, 80.1], 1),
        ([10, 0, 10, 20], 0),
        ([0, 80, 10, 80], 0),
    ],
)
def test_resume_counts_only_overflow_but_export_also_rejects_zero_area(box, outside):
    page = page_with_boxes(box)
    assert count_out_of_bounds(page) == outside
    assert filter_blocks(page, on_invalid_box="drop-document") is None
    assert filter_blocks(page, on_invalid_box="drop-box") == []


def test_filter_keeps_overlaps_containment_and_original_positions():
    page = page_with_boxes(
        [0, 0, 100, 80], [0, 0, 101, 80], [1.5, 2, 20, 20], [10, 10, 30, 30]
    )
    before = page.to_dict()
    assert count_out_of_bounds(page) == 1
    assert filter_blocks(page, on_invalid_box="drop-box") == [
        (1, before["cells"][0]),
        (3, before["cells"][2]),
        (4, before["cells"][3]),
    ]
    assert page.to_dict() == before


def test_empty_page_is_distinct_from_a_page_dropped_for_malformed_boxes():
    page = page_with_boxes()
    assert filter_blocks(page, on_invalid_box="drop-document") == []
    assert (
        filter_blocks(page, on_invalid_box="drop-document", malformed_boxes=1) is None
    )
    assert filter_blocks(page, on_invalid_box="drop-box", malformed_boxes=1) == []
