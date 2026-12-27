"""Page geometry checks and selection of usable OCR blocks."""

from typing import Literal, get_args

from ocr_toolkit.models.result import LayoutBlock, ParseResult

InvalidBoxPolicy = Literal["drop-document", "drop-box"]
INVALID_BOX_POLICIES = get_args(InvalidBoxPolicy)


def validate_box_policy(policy: str) -> None:
    """Reject unsupported policies even when a batch has no pages."""
    if policy not in INVALID_BOX_POLICIES:
        raise ValueError(f"Unknown invalid box policy: {policy!r}")


def within_page(bbox: list[float], width: int, height: int) -> bool:
    """Check page limits for ordered coordinates, allowing edges and zero area."""
    x0, y0, x1, y1 = bbox
    return 0 <= x0 and 0 <= y0 and x1 <= width and y1 <= height


def filter_blocks(
    result: ParseResult,
    *,
    on_invalid_box: InvalidBoxPolicy,
    malformed_boxes: int = 0,
) -> list[tuple[int, LayoutBlock]] | None:
    """
    Select positive-area blocks inside the page, retaining one-based result IDs.

    Saved pages may have malformed boxes removed before ParseResult construction.
    Include those in the page decision. None drops the page, while an empty list
    keeps a page with no usable blocks.
    """
    validate_box_policy(on_invalid_box)
    if malformed_boxes and on_invalid_box == "drop-document":
        return None

    selected = []
    for index, block in enumerate(result.cells or [], start=1):
        bbox = block["bbox"]
        x0, y0, x1, y1 = bbox
        if (
            x0 < x1
            and y0 < y1
            and within_page(bbox, result.page_width, result.page_height)
        ):
            selected.append((index, block))
        elif on_invalid_box == "drop-document":
            return None
    return selected
