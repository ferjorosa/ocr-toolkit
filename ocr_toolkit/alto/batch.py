"""Export saved OCR results while preserving the source directory layout."""

from __future__ import annotations

import json
import logging
from functools import partial
from pathlib import Path

from ocr_toolkit.alto.converter import InvalidBoxPolicy, to_alto_xml
from ocr_toolkit.models.result import ParseResult, validate_bbox
from ocr_toolkit.pipeline.export import export_pages, read_page
from ocr_toolkit.pipeline.writer import atomic_write, result_status

logger = logging.getLogger(__name__)


def export_alto(
    input_path: Path,
    output_dir: Path | None = None,
    *,
    on_invalid_box: InvalidBoxPolicy = "drop-document",
) -> dict[str, int]:
    """Export a saved page or a directory of saved pages, returning outcome counts."""
    if on_invalid_box not in ("drop-document", "drop-box"):
        raise ValueError(f"Unknown invalid box policy: {on_invalid_box!r}")
    return export_pages(
        input_path,
        output_dir,
        suffix=".xml",
        write_page=partial(_export_page, on_invalid_box=on_invalid_box),
        outcomes=("exported", "dropped_documents", "skipped", "failed"),
    )


def _read_result(content: bytes) -> tuple[ParseResult, int]:
    """Load a page, recovering other blocks when saved coordinates are malformed."""
    payload = json.loads(content)
    try:
        return ParseResult.from_dict(payload), 0
    except ValueError:
        if not isinstance(payload, dict) or not isinstance(
            cells := payload.get("cells"), list
        ):
            raise

        valid_cells = []
        for cell in cells:
            if isinstance(cell, dict):
                try:
                    validate_bbox(cell.get("bbox"))
                except ValueError:
                    continue
            valid_cells.append(cell)
        malformed = len(cells) - len(valid_cells)
        if not malformed:
            raise
        return ParseResult.from_dict({**payload, "cells": valid_cells}), malformed


def _export_page(
    path: Path, destination: Path, on_invalid_box: InvalidBoxPolicy
) -> str:
    """Apply the selected policy and atomically write one eligible page."""
    page_data = read_page(path)
    if page_data is None:
        logger.info("%s: skipped by manifest status", path)
        return "skipped"
    content, source_name = page_data
    result, malformed = _read_result(content)
    if result_status(result) != "ok":
        logger.info("%s: skipped due to failed or truncated OCR", path)
        return "skipped"

    xml = None
    if not malformed or on_invalid_box == "drop-box":
        xml = to_alto_xml(
            result, source_image_filename=source_name, on_invalid_box=on_invalid_box
        )
    if xml is None:
        logger.warning("%s: dropped ALTO document with invalid bounding boxes", path)
        return "dropped_documents"
    if malformed:
        logger.warning("%s: dropped %d malformed bounding box(es)", path, malformed)
    atomic_write(destination, xml)
    return "exported"
