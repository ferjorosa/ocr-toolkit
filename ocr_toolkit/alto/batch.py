"""Export saved OCR results while preserving the source directory layout."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path, PureWindowsPath

from filelock import FileLock

from ocr_toolkit.alto.converter import InvalidBoxPolicy, to_alto_xml
from ocr_toolkit.models.result import ParseResult, validate_bbox
from ocr_toolkit.pipeline.writer import (
    atomic_write,
    read_verified_result,
    result_status,
)

logger = logging.getLogger(__name__)
_SIDECAR_SUFFIXES = (".manifest.json", "_manifest.json", "_metadata.json")
_RUN_SUMMARY = re.compile(r"(?:run_[0-9a-f]{32}|metrics_[0-9]{8}_[0-9]{4})\.json")


def export_alto(
    input_path: Path,
    output_dir: Path | None = None,
    *,
    on_invalid_box: InvalidBoxPolicy = "drop-document",
) -> dict[str, int]:
    """Export a saved page or a directory of saved pages, returning outcome counts."""
    if on_invalid_box not in ("drop-document", "drop-box"):
        raise ValueError(f"Unknown invalid box policy: {on_invalid_box!r}")
    input_path = input_path.resolve()
    if input_path.is_dir():
        root = input_path
        pages = _discover_pages(root)
    elif input_path.is_file() and _is_page_json(input_path.name):
        root = input_path.parent
        pages = iter((input_path,))
    else:
        raise ValueError(f"Input is not a page JSON file or directory: {input_path}")

    output_dir = Path(output_dir or root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = dict.fromkeys(("exported", "dropped_documents", "skipped", "failed"), 0)
    with FileLock(output_dir / ".ocr-toolkit.lock", timeout=0):
        for path in pages:
            relative = path.relative_to(root)
            destination = output_dir / relative.with_suffix(".xml")
            try:
                status = _export_page(path, destination, on_invalid_box)
            except (OSError, ValueError) as error:
                logger.error("%s: %s", relative, error)
                status = "failed"
            summary[status] += 1
    return summary


def _is_page_json(name: str) -> bool:
    """Match JSON files while excluding the pipeline's bookkeeping files."""
    return (
        name.endswith(".json")
        and not name.endswith(_SIDECAR_SUFFIXES)
        and _RUN_SUMMARY.fullmatch(name) is None
    )


def _raise_walk_error(error: OSError) -> None:
    raise error


def _discover_pages(root: Path) -> Iterator[Path]:
    """Yield page JSON paths recursively, reporting inaccessible directories."""
    for folder, _, names in root.walk(on_error=_raise_walk_error):
        for name in names:
            if _is_page_json(name):
                yield folder / name


def _read_page(path: Path) -> tuple[bytes, str] | None:
    """Read page data and source name, honoring a manifest when present."""
    manifest_path = path.with_suffix(".manifest.json")
    toolkit_manifest = manifest_path.is_file()
    if not toolkit_manifest:
        manifest_path = path.with_name(f"{path.stem}_manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if toolkit_manifest:
            raise
        return path.read_bytes(), path.stem

    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid page manifest: {manifest_path.name}")
    if toolkit_manifest and manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported manifest schema: {manifest_path.name}")
    if manifest.get("status") != "ok":
        return None

    if toolkit_manifest:
        source = manifest.get("source")
        source_path = source.get("path") if isinstance(source, dict) else None
        content = read_verified_result(path, manifest.get("result_sha256"))
    else:
        source_path = manifest.get("source_path")
        content = path.read_bytes()
    name = PureWindowsPath(source_path).name if isinstance(source_path, str) else ""
    return content, name or path.stem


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
    page_data = _read_page(path)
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
