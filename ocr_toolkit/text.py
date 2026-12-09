"""UTF-8 text export for saved OCR pages."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from functools import partial
from pathlib import Path

from ocr_toolkit.models.result import ParseResult
from ocr_toolkit.pipeline.export import export_pages, read_page
from ocr_toolkit.pipeline.writer import atomic_write, result_status

logger = logging.getLogger(__name__)
_HEADER_FOOTER_CATEGORIES = {"Page-header", "Page-footer"}
_LINE_HYPHEN = re.compile(r"(?<=[^\W\d_])[-\u00ad][ \t]*\n[ \t]*(?=[^\W\d_])")


def to_plain_text(
    result: ParseResult,
    *,
    exclude_headers_footers: bool = False,
    dehyphenate: bool = False,
) -> str:
    """Render a page's nonempty text blocks in order, separated by blank lines."""
    return _format_blocks(
        result.cells or [],
        exclude_headers_footers=exclude_headers_footers,
        dehyphenate=dehyphenate,
    )


def export_text(
    input_path: Path,
    output_dir: Path | None = None,
    *,
    exclude_headers_footers: bool = False,
    dehyphenate: bool = False,
) -> dict[str, int]:
    """Export saved OCR results to matching TXT files and return outcome counts."""
    return export_pages(
        input_path,
        output_dir,
        suffix=".txt",
        write_page=partial(
            _export_page,
            exclude_headers_footers=exclude_headers_footers,
            dehyphenate=dehyphenate,
        ),
        outcomes=("exported", "empty_skipped", "skipped", "failed"),
    )


def _format_blocks(
    blocks: Iterable[object],
    *,
    exclude_headers_footers: bool,
    dehyphenate: bool,
) -> str:
    parts = []
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("Each layout block must be an object")
        category = block.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError("A layout block must have a nonempty category")
        if exclude_headers_footers and category in _HEADER_FOOTER_CATEGORIES:
            continue
        text = block.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Layout block text must be a string")
        if not text.strip():
            continue
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
        if dehyphenate:
            text = _LINE_HYPHEN.sub("", text)
        parts.append(text)
    return "\n\n".join(parts) + "\n" if parts else ""


def _export_page(
    path: Path,
    destination: Path,
    *,
    exclude_headers_footers: bool,
    dehyphenate: bool,
) -> str:
    page_data = read_page(path)
    if page_data is None:
        logger.info("%s: skipped by manifest status", path)
        return "skipped"
    content, _ = page_data
    payload = json.loads(content)
    if not isinstance(payload, dict) or "cells" not in payload:
        raise ValueError("Page JSON must contain a cells field")
    blocks = payload["cells"]
    if blocks is not None and not isinstance(blocks, list):
        raise ValueError("Page JSON cells must be an array or null")

    # Validate the page metadata separately so unusable geometry cannot discard text.
    result = ParseResult.from_dict(
        {**payload, "cells": [] if blocks is not None else None}
    )
    if result_status(result) != "ok":
        logger.info("%s: skipped due to failed or truncated OCR", path)
        return "skipped"
    text = _format_blocks(
        blocks or [],
        exclude_headers_footers=exclude_headers_footers,
        dehyphenate=dehyphenate,
    )
    if not text:
        logger.info("%s: skipped because the page has no exportable text", path)
        return "empty_skipped"
    atomic_write(destination, text)
    return "exported"
