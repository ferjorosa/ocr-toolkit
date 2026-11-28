"""OCR for document images with structured page results."""

from ocr_toolkit.models.registry import create_parser, get_model, supported_models
from ocr_toolkit.models.result import LayoutBlock, ParseResult

__all__ = [
    "LayoutBlock",
    "ParseResult",
    "create_parser",
    "get_model",
    "supported_models",
]
