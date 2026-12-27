"""Model-independent word positions in the original OCR transcription."""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from ocr_toolkit.models.result import validate_bbox

_WORD = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class WordAlignment:
    """
    Attach optional page-pixel coordinates to one whitespace-delimited word.

    The half-open Python slice [start:end] refers to the original block text.
    This identifies repeated words without storing a second transcription.
    """

    start: int
    end: int
    bbox: tuple[float, float, float, float] | None = None


# Keys are one-based ParseResult block numbers, before geometry filtering.
PageAlignment = Mapping[int, Sequence[WordAlignment]]


def aligned_words(
    text: str, block_bbox: list[float], words: Sequence[WordAlignment]
) -> Iterator[WordAlignment]:
    """
    Yield every source word once, filling gaps in the supplied alignments.

    A bad span is a caller error. A failed localization is recoverable because
    we still have the original text and the parent block's geometry.
    """
    pending = iter(words)
    word = next(pending, None)
    for match in _WORD.finditer(text):
        start, end = match.span()
        if word is None or (type(word.start) is int and word.start > start):
            yield WordAlignment(start, end)
            continue
        if (
            type(word.start) is not int
            or type(word.end) is not int
            or (word.start, word.end) != (start, end)
        ):
            raise ValueError("Alignments must cover whole source words in order")
        yield WordAlignment(start, end, _word_box(word, block_bbox))
        word = next(pending, None)
    if word is not None:
        raise ValueError("Alignment does not match a remaining source word")


def _word_box(
    word: WordAlignment, block_bbox: list[float]
) -> tuple[float, float, float, float] | None:
    """Use paragraph fallback for missing, malformed or out-of-block boxes."""
    if word.bbox is None:
        return None
    try:
        x0, y0, x1, y1 = validate_bbox(word.bbox)
    except ValueError:
        return None
    left, top, right, bottom = block_bbox
    if left <= x0 < x1 <= right and top <= y0 < y1 <= bottom:
        return x0, y0, x1, y1
    return None
