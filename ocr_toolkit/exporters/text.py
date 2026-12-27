"""UTF-8 text export for saved OCR pages."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from functools import partial
from pathlib import Path

from ocr_toolkit.exporters.common import export_pages, load_page
from ocr_toolkit.models.result import ParseResult, validate_block_content
from ocr_toolkit.pipeline.writer import atomic_write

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
    resume: bool = False,
) -> dict[str, int | float]:
    """
    Export TXT files and return outcome counts, elapsed seconds and pages/s.

    Set resume=True to trust non-empty TXT files without checking inputs or
    formatting settings. These pages count as resumed.
    """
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
        resume=resume,
    )


def _format_blocks(
    blocks: Iterable[object],
    *,
    exclude_headers_footers: bool,
    dehyphenate: bool,
) -> str:
    parts = []
    for raw in blocks:
        block = validate_block_content(raw)
        if exclude_headers_footers and block["category"] in _HEADER_FOOTER_CATEGORIES:
            continue
        text = block.get("text", "")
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
    page = load_page(path)
    if page is None:
        return "skipped"
    text = _format_blocks(
        page.blocks,
        exclude_headers_footers=exclude_headers_footers,
        dehyphenate=dehyphenate,
    )
    if not text:
        logger.info("%s: skipped because the page has no exportable text", path)
        return "empty_skipped"
    atomic_write(destination, text)
    return "exported"
