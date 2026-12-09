"""Model-aware ALTO v3.0 serialization and batch export for saved OCR pages."""

from __future__ import annotations

import logging
import re
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

from ocr_toolkit.exporters.common import export_pages, load_page
from ocr_toolkit.models.result import ParseResult
from ocr_toolkit.pipeline.writer import atomic_write

InvalidBoxPolicy = Literal["drop-document", "drop-box"]

logger = logging.getLogger(__name__)
_ALTO_NS = "http://www.loc.gov/standards/alto/ns-v3#"
_ALTO_SCHEMA = "https://www.loc.gov/standards/alto/v3/alto-3-0.xsd"
_INVALID_XML_CHARS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_DOTS_MOCR_BLOCK_TYPES = {"Picture": "Illustration", "Table": "ComposedBlock"}


def to_alto_xml(
    result: ParseResult,
    *,
    source_image_filename: str,
    on_invalid_box: InvalidBoxPolicy = "drop-document",
) -> str | None:
    """
    Serialize one page, returning None when the bounds policy drops it.

    Boxes must have positive area and fit within the original image, including
    its edges. The drop-box policy omits invalid blocks and their text.
    """
    if on_invalid_box not in ("drop-document", "drop-box"):
        raise ValueError(f"Unknown invalid box policy: {on_invalid_box!r}")

    alto = ET.Element(
        "alto",
        {
            "xmlns": _ALTO_NS,
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:schemaLocation": f"{_ALTO_NS} {_ALTO_SCHEMA}",
            "SCHEMAVERSION": "3.0",
        },
    )
    description = ET.SubElement(alto, "Description")
    ET.SubElement(description, "MeasurementUnit").text = "pixel"
    source = ET.SubElement(description, "sourceImageInformation")
    ET.SubElement(source, "fileName").text = _INVALID_XML_CHARS.sub(
        "", source_image_filename
    )
    processing = ET.SubElement(description, "OCRProcessing", {"ID": "OCR1"})
    step = ET.SubElement(processing, "ocrProcessingStep")
    software = ET.SubElement(step, "processingSoftware")
    model = result.model_id
    name = f"ocr-toolkit ({model})" if model else "ocr-toolkit"
    ET.SubElement(software, "softwareName").text = _INVALID_XML_CHARS.sub("", name)
    ET.SubElement(software, "softwareVersion").text = version("ocr-toolkit")

    page_width, page_height = result.page_width, result.page_height
    page_size = {"WIDTH": str(page_width), "HEIGHT": str(page_height)}
    layout = ET.SubElement(alto, "Layout")
    page = ET.SubElement(
        layout,
        "Page",
        {"ID": "PAGE1", "PHYSICAL_IMG_NR": "1", "PROCESSING": "OCR1", **page_size},
    )
    print_space = ET.SubElement(
        page, "PrintSpace", {"HPOS": "0", "VPOS": "0", **page_size}
    )
    block_types = _DOTS_MOCR_BLOCK_TYPES if model in (None, "dots.mocr") else {}
    dropped = 0
    for index, cell in enumerate(result.cells or [], start=1):
        x0, y0, x1, y1 = cell["bbox"]
        if not (0 <= x0 < x1 <= page_width and 0 <= y0 < y1 <= page_height):
            if on_invalid_box == "drop-document":
                return None
            dropped += 1
            continue
        geometry = {
            "HPOS": str(x0),
            "VPOS": str(y0),
            "WIDTH": str(x1 - x0),
            "HEIGHT": str(y1 - y0),
        }
        block_type = block_types.get(cell["category"], "TextBlock")
        block_id = f"B{index}"
        block = ET.SubElement(print_space, block_type, {"ID": block_id, **geometry})
        text = _INVALID_XML_CHARS.sub("", cell.get("text", ""))
        if text and block_type != "Illustration":
            _add_text(block, block_type, block_id, geometry, text)

    if dropped:
        logger.warning(
            "%s: dropped %d invalid bounding box(es)", source_image_filename, dropped
        )
    ET.indent(alto)
    return ET.tostring(alto, encoding="utf-8", xml_declaration=True).decode() + "\n"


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


def _add_text(
    block: ET.Element,
    block_type: str,
    block_id: str,
    geometry: dict[str, str],
    text: str,
) -> None:
    """Store a block's transcription in one line and retain text within tables."""
    if block_type == "ComposedBlock":
        block = ET.SubElement(block, "TextBlock", {"ID": f"{block_id}_T", **geometry})
    line = ET.SubElement(block, "TextLine", {"ID": f"{block_id}_L", **geometry})
    ET.SubElement(line, "String", {"CONTENT": text, **geometry})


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
