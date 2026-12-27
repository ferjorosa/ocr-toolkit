"""Sparse word coordinates in original page pixels."""

from collections.abc import Iterator, Mapping

from ocr_toolkit.models.result import validate_bbox

BoundingBox = tuple[float, float, float, float]
# One-based block numbers match ALTO block IDs. Word indices start at zero.
BlockAlignment = Mapping[int, BoundingBox]
PageAlignment = Mapping[int, BlockAlignment]


def aligned_words(
    text: str, block_bbox: list[float], boxes: BlockAlignment
) -> Iterator[tuple[str, BoundingBox | None]]:
    """Pair each source word with a usable box or None for paragraph fallback."""
    words = text.split()
    if any(type(i) is not int or not 0 <= i < len(words) for i in boxes):
        raise ValueError("Word indices must be zero-based positions in the block text")

    for index, word in enumerate(words):
        box = boxes.get(index)
        yield word, _word_box(box, block_bbox) if box is not None else None


def _word_box(box: BoundingBox, block_bbox: list[float]) -> BoundingBox | None:
    """Reject malformed, empty and out-of-block boxes without losing the text."""
    try:
        x0, y0, x1, y1 = validate_bbox(box)
    except ValueError:
        return None
    left, top, right, bottom = block_bbox
    if left <= x0 < x1 <= right and top <= y0 < y1 <= bottom:
        return x0, y0, x1, y1
    return None
