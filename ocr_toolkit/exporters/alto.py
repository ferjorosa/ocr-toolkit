"""Model-aware ALTO v3.0 serialization and batch export for saved OCR pages."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from functools import cached_property, partial
from importlib.metadata import version
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

from PIL import Image

from ocr_toolkit.alignment import BlockAlignment, PageAlignment, aligned_words
from ocr_toolkit.alignment.kraken import (
    KrakenAligner,
    KrakenOutOfMemoryError,
    has_alignable_text,
    validate_cuda_memory_limit,
)
from ocr_toolkit.exporters.common import export_pages, load_page
from ocr_toolkit.geometry import InvalidBoxPolicy, filter_blocks, validate_box_policy
from ocr_toolkit.models.result import LayoutBlock, ParseResult
from ocr_toolkit.pipeline.discover import IMAGE_EXTENSIONS
from ocr_toolkit.pipeline.render import render_image
from ocr_toolkit.pipeline.writer import atomic_write

logger = logging.getLogger(__name__)
_FALLBACK_TAG = "paragraph-fallback"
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
    Word indices start at zero within each block, using text.split() order.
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
    alignment: PageAlignment | None = None,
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
            boxes = alignment.get(index, {}) if alignment is not None else None
            _add_text(block, block_type, block_id, geometry, cell, boxes)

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
    images: Path | None = None,
    device: Literal["cpu", "cuda"] | None = None,
    resume: bool = False,
    workers: int = 1,
    cuda_memory_limit_mib: int | None = None,
    reuse_recognition: bool = False,
) -> dict[str, int | float]:
    """
    Export saved pages and return outcome counts, elapsed seconds and pages/s.

    Set resume=True to trust non-empty XML files without checking inputs,
    alignment mode or other settings. These pages count as resumed.

    With workers > 1, each process reuses its own lazily loaded Kraken aligner.
    cuda_memory_limit_mib optionally limits PyTorch's CUDA allocator per process.
    reuse_recognition uses the first recognition pass for forced alignment.
    """
    validate_box_policy(on_invalid_box)
    if device is not None and images is None:
        raise ValueError("--device requires --images")
    if reuse_recognition and images is None:
        raise ValueError("--reuse-recognition requires --images")
    validate_cuda_memory_limit(device, cuda_memory_limit_mib)
    words = (
        _WordExport(
            input_path,
            images,
            device or "cpu",
            num_threads=1 if workers > 1 else None,
            cuda_memory_limit_mib=cuda_memory_limit_mib,
            reuse_recognition=reuse_recognition,
        )
        if images
        else None
    )
    return export_pages(
        input_path,
        output_dir,
        suffix=".xml",
        write_page=partial(_export_page, on_invalid_box=on_invalid_box, words=words),
        outcomes=("exported", "dropped_documents", "skipped", "failed"),
        resume=resume,
        workers=workers,
    )


class _WordExport:
    """Pair JSON paths with scans and reuse one aligner within each process."""

    def __init__(
        self,
        input_path: Path,
        images: Path,
        device: Literal["cpu", "cuda"],
        *,
        num_threads: int | None,
        cuda_memory_limit_mib: int | None,
        reuse_recognition: bool,
    ) -> None:
        single = input_path.is_file()
        self.root = input_path.resolve().parent if single else input_path.resolve()
        self.images = images
        self.single_image = images.is_file()
        if self.single_image and not single:
            raise ValueError("A single image requires a single page JSON file")
        if not self.single_image and not images.is_dir():
            raise ValueError(f"Image path does not exist: {images}")
        self.device = device
        self.num_threads = num_threads
        self.cuda_memory_limit_mib = cuda_memory_limit_mib
        self.reuse_recognition = reuse_recognition
        self._indexed_folder: Path | None = None
        self._by_stem: dict[str, list[Path]] = {}

    @cached_property
    def aligner(self) -> KrakenAligner:
        """Delay loading until a scan has passed the page checks."""
        try:
            return KrakenAligner(
                device=self.device,
                num_threads=self.num_threads,
                cuda_memory_limit_mib=self.cuda_memory_limit_mib,
                reuse_recognition=self.reuse_recognition,
            )
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Could not initialize Kraken: {error}") from error

    def scan(self, path: Path, source_name: str) -> Path:
        """Mirror the JSON tree, using only the source basename from a manifest."""
        if self.single_image:
            return self.images
        folder = self.images / path.parent.relative_to(self.root)
        if Path(source_name).suffix.lower() in IMAGE_EXTENSIONS:
            return folder / source_name
        # Discovery visits each folder's pages together. Keep only that folder's
        # index, and build it only for JSON names without an image extension.
        if folder != self._indexed_folder:
            by_stem: dict[str, list[Path]] = {}
            for scan in folder.iterdir():
                if scan.suffix.lower() in IMAGE_EXTENSIONS and scan.is_file():
                    by_stem.setdefault(scan.stem, []).append(scan)
            self._by_stem = by_stem
            self._indexed_folder = folder
        matches = self._by_stem.get(source_name, [])
        if len(matches) != 1:
            raise ValueError(
                f"Expected one matching scan for {path.name}, found {len(matches)}"
            )
        return matches[0]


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
    boxes: BlockAlignment | None,
) -> None:
    """Preserve the logical block line, including text nested inside tables."""
    text = cell["text"]
    content = _INVALID_XML_CHARS.sub("", text)
    if not content or (boxes is not None and not content.strip()):
        return
    if block_type == "ComposedBlock":
        block = ET.SubElement(block, "TextBlock", {"ID": f"{block_id}_T", **geometry})
    line = ET.SubElement(block, "TextLine", {"ID": f"{block_id}_L", **geometry})
    if boxes is None:
        ET.SubElement(line, "String", {"CONTENT": content, **geometry})
        return

    for word, box in aligned_words(text, cell["bbox"], boxes):
        content = _INVALID_XML_CHARS.sub("", word)
        if not content:
            continue
        if len(line):
            ET.SubElement(line, "SP")
        if box is None:
            attributes = {"CONTENT": content, "TAGREFS": _FALLBACK_TAG, **geometry}
        else:
            attributes = {"CONTENT": content, **_geometry(box)}
        ET.SubElement(line, "String", attributes)


def _export_page(
    path: Path,
    destination: Path,
    on_invalid_box: InvalidBoxPolicy,
    words: _WordExport | None,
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
    source_name = page.source_name
    alignment = None
    if words is not None:
        try:
            scan = words.scan(path, source_name)
            source_name = scan.name
            with render_image(scan) as image:
                expected = (page.result.page_width, page.result.page_height)
                if image.size != expected:
                    raise ValueError(
                        f"Image size {image.size} does not match OCR size {expected}"
                    )
                alignment = {}
                if any(has_alignable_text(block) for _, block in blocks):
                    alignment = words.aligner.align_page(image, blocks)
        except (Image.DecompressionBombError, KrakenOutOfMemoryError) as error:
            logger.error("%s: %s", path, error)
            return "failed"
    xml = _serialize(page.result, source_name, blocks, alignment)
    if page.malformed_boxes:
        logger.warning(
            "%s: dropped %d malformed bounding box(es)", path, page.malformed_boxes
        )
    atomic_write(destination, xml)
    return "exported"
