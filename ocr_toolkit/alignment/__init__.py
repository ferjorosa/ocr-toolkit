"""Word alignment results and optional inference backends."""

from ocr_toolkit.alignment.kraken import KrakenAligner
from ocr_toolkit.alignment.result import (
    BlockAlignment,
    BoundingBox,
    PageAlignment,
    aligned_words,
)

__all__ = [
    "BlockAlignment",
    "BoundingBox",
    "KrakenAligner",
    "PageAlignment",
    "aligned_words",
]
