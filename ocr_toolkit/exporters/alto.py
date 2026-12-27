"""Model-aware ALTO v3.0 serialization and batch export for saved OCR pages."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from functools import partial
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree as ET

from ocr_toolkit.alignment import PageAlignment, WordAlignment, aligned_words
from ocr_toolkit.exporters.common import export_pages, load_page
from ocr_toolkit.geometry import InvalidBoxPolicy, filter_blocks, validate_box_policy
from ocr_toolkit.models.result import LayoutBlock, ParseResult
from ocr_toolkit.pipeline.writer import atomic_write

logger = logging.getLogger(__name__)
_FALLBACK_TAG = "paragraph-fallback"
_AlignPage = Callable[[Path, Sequence[tuple[int, LayoutBlock]]], PageAlignment]
_ALTO_NS = "http://www.loc.gov/standards/alto/ns-v3#"
_ALTO_SCHEMA = "https://www.loc.gov/standards/alto/v3/alto-3-0.xsd"
_INVALID_XML_CHARS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_DOTS_MOCR_BLOCK_TYPES = {"Picture": "Illustration", "Table": "ComposedBlock"}


def to_alto_xml(
    result: ParseResult,
    *,
    source_image_filename: str,
    alignment: PageAlignment | None = None,
    on_invalid_box: InvalidBoxPolicy = "drop-document",
) -> str | None:
    """
    Serialize one page, returning None when the bounds policy drops it.

    Boxes must have positive area and fit within the original image, including
    its edges. The drop-box policy omits invalid blocks and their text.
    Supply alignment by one-based block number for one String per word.
    Each unlocated word uses tagged paragraph coordinates.
    """
    blocks = filter_blocks(result, on_invalid_box=on_invalid_box)
    if blocks is None:
        return None
    return _serialize(result, source_image_filename, blocks, alignment)


def _serialize(
    result: ParseResult,
    source_image_filename: str,
    blocks: list[tuple[int, LayoutBlock]],
    alignment: PageAlignment | None,
) -> str:
    """Write the selected blocks in result order with stable IDs."""
    if alignment is not None:
        count = len(result.cells or [])
        if any(type(i) is not int or not 1 <= i <= count for i in alignment):
            raise ValueError("Alignment keys must be one-based block numbers")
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
    layout = ET.Element("Layout")
    page = ET.SubElement(
        layout,
        "Page",
        {"ID": "PAGE1", "PHYSICAL_IMG_NR": "1", "PROCESSING": "OCR1", **page_size},
    )
    print_space = ET.SubElement(
        page, "PrintSpace", {"HPOS": "0", "VPOS": "0", **page_size}
    )
    block_types = _DOTS_MOCR_BLOCK_TYPES if model == "dots.mocr" else {}
    for index, cell in blocks:
        geometry = _geometry(cell["bbox"])
        block_type = block_types.get(cell["category"], "TextBlock")
        block_id = f"B{index}"
        block = ET.SubElement(print_space, block_type, {"ID": block_id, **geometry})
        if block_type != "Illustration" and cell.get("text"):
            words = alignment.get(index, ()) if alignment is not None else None
            _add_text(block, block_type, block_id, geometry, cell, words)

    if alignment is not None and layout.find(".//String[@TAGREFS]") is not None:
        tags = ET.SubElement(alto, "Tags")
        ET.SubElement(tags, "OtherTag", ID=_FALLBACK_TAG, LABEL="Paragraph fallback")
    alto.append(layout)

    dropped = len(result.cells or []) - len(blocks)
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
    align_page: _AlignPage | None = None,
) -> dict[str, int]:
    """
    Export a saved page or a directory of saved pages, returning outcome counts.

    An optional aligner receives the page JSON path and numbered blocks after
    filtering. Return an empty mapping to fall back for the entire page.
    """
    validate_box_policy(on_invalid_box)
    return export_pages(
        input_path,
        output_dir,
        suffix=".xml",
        write_page=partial(
            _export_page, on_invalid_box=on_invalid_box, align_page=align_page
        ),
        outcomes=("exported", "dropped_documents", "skipped", "failed"),
    )


def _geometry(bbox: Sequence[float]) -> dict[str, str]:
    """Convert page-pixel corners to ALTO position and size."""
    x0, y0, x1, y1 = bbox
    return {
        "HPOS": str(x0),
        "VPOS": str(y0),
        "WIDTH": str(x1 - x0),
        "HEIGHT": str(y1 - y0),
    }


def _add_text(
    block: ET.Element,
    block_type: str,
    block_id: str,
    geometry: dict[str, str],
    cell: LayoutBlock,
    words: Sequence[WordAlignment] | None,
) -> None:
    """Preserve the logical block line, including text nested inside tables."""
    text = cell["text"]
    content = _INVALID_XML_CHARS.sub("", text)
    if not content or (words is not None and not content.strip()):
        return
    if block_type == "ComposedBlock":
        block = ET.SubElement(block, "TextBlock", {"ID": f"{block_id}_T", **geometry})
    line = ET.SubElement(block, "TextLine", {"ID": f"{block_id}_L", **geometry})
    if words is None:
        ET.SubElement(line, "String", {"CONTENT": content, **geometry})
        return

    cursor = 0
    for word in aligned_words(text, cell["bbox"], words):
        content = _INVALID_XML_CHARS.sub("", text[word.start : word.end])
        if not content:
            continue
        gap = _INVALID_XML_CHARS.sub("", text[cursor : word.start])
        if gap == " " and len(line):
            ET.SubElement(line, "SP")
        else:
            # SP represents a single space. Keep tabs, newlines and runs of
            # spaces verbatim without inventing whitespace-only word boxes.
            content = gap + content
        if word.bbox is None:
            attributes = {"CONTENT": content, "TAGREFS": _FALLBACK_TAG, **geometry}
        else:
            attributes = {"CONTENT": content, **_geometry(word.bbox)}
        ET.SubElement(line, "String", attributes)
        cursor = word.end
    if cursor < len(text):
        line[-1].attrib["CONTENT"] += _INVALID_XML_CHARS.sub("", text[cursor:])


def _export_page(
    path: Path,
    destination: Path,
    on_invalid_box: InvalidBoxPolicy,
    align_page: _AlignPage | None,
) -> str:
    """Apply the selected policy and atomically write one eligible page."""
    page = load_page(path)
    if page is None:
        return "skipped"

    blocks = filter_blocks(
        page.result, on_invalid_box=on_invalid_box, malformed_boxes=page.malformed_boxes
    )
    if blocks is None:
        logger.warning("%s: dropped ALTO document with invalid bounding boxes", path)
        return "dropped_documents"
    alignment = align_page(path, blocks) if align_page is not None else None
    xml = _serialize(page.result, page.source_name, blocks, alignment)
    if page.malformed_boxes:
        logger.warning(
            "%s: dropped %d malformed bounding box(es)", path, page.malformed_boxes
        )
    atomic_write(destination, xml)
    return "exported"
