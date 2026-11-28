"""Shared model contracts and validated page results."""

from ocr_toolkit.models.base import Parser
from ocr_toolkit.models.result import LayoutBlock, ParseResult

__all__ = ["LayoutBlock", "ParseResult", "Parser"]
