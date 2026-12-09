"""Export saved OCR results while preserving the source directory layout."""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

from ocr_toolkit.alto.converter import InvalidBoxPolicy, to_alto_xml
from ocr_toolkit.pipeline.export import export_pages, load_page
from ocr_toolkit.pipeline.writer import atomic_write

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


def _export_page(
    path: Path, destination: Path, on_invalid_box: InvalidBoxPolicy
) -> str:
    """Apply the selected policy and atomically write one eligible page."""
    page = load_page(path)
    if page is None:
        return "skipped"

    xml = None
    if not page.malformed_boxes or on_invalid_box == "drop-box":
        xml = to_alto_xml(
            page.result,
            source_image_filename=page.source_name,
            on_invalid_box=on_invalid_box,
        )
    if xml is None:
        logger.warning("%s: dropped ALTO document with invalid bounding boxes", path)
        return "dropped_documents"
    if page.malformed_boxes:
        logger.warning(
            "%s: dropped %d malformed bounding box(es)", path, page.malformed_boxes
        )
    atomic_write(destination, xml)
    return "exported"
