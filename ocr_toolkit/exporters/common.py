"""Discover, verify, and load saved OCR pages for offline export."""

from __future__ import annotations

import json
import logging
import re
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath
from time import perf_counter
from typing import Any, cast

from filelock import FileLock

from ocr_toolkit.models.result import (
    LayoutBlock,
    ParseResult,
    validate_bbox,
    validate_block_content,
)
from ocr_toolkit.pipeline.writer import read_verified_result, result_status

logger = logging.getLogger(__name__)
_RUN_SUMMARY = re.compile(r"run_[0-9a-f]{32}\.json")


@dataclass(frozen=True)
class ExportPage:
    """An eligible saved page ready for offline format conversion."""

    result: ParseResult
    source_name: str
    blocks: list[dict[str, Any]]
    malformed_boxes: int


def export_pages(
    input_path: Path,
    output_dir: Path | None,
    *,
    suffix: str,
    write_page: Callable[[Path, Path], str],
    outcomes: tuple[str, ...],
    resume: bool = False,
) -> dict[str, int | float]:
    """
    Run a page exporter over an input file or tree and count the outcomes.

    With resume enabled, trust existing non-empty outputs without reading the
    inputs or comparing settings. Count these pages separately from skipped OCR.
    Throughput counts newly exported pages over the full batch duration.
    """
    started = perf_counter()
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
    summary = dict.fromkeys(outcomes, 0)
    if resume:
        summary["resumed"] = 0
    with FileLock(output_dir / ".ocr-toolkit.lock", timeout=0):
        for path in pages:
            relative = path.relative_to(root)
            destination = output_dir / relative.with_suffix(suffix)
            try:
                if resume and _has_output(destination):
                    status = "resumed"
                else:
                    status = write_page(path, destination)
            except (OSError, ValueError) as error:
                logger.error("%s: %s", relative, error)
                status = "failed"
            summary[status] += 1
    elapsed = perf_counter() - started
    return {
        **summary,
        "elapsed_seconds": elapsed,
        "pages_per_second": summary["exported"] / elapsed if elapsed > 0 else 0.0,
    }


def _has_output(path: Path) -> bool:
    """Check for a non-empty regular file with one filesystem lookup."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def _is_page_json(name: str) -> bool:
    """Match JSON files while excluding the pipeline's bookkeeping files."""
    return (
        name.endswith(".json")
        and not name.endswith(".manifest.json")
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


def load_page(path: Path) -> ExportPage | None:
    """Load an eligible saved page, preserving blocks when geometry is malformed."""
    page_data = _read_page(path)
    if page_data is None:
        logger.info("%s: skipped by manifest status", path)
        return None
    content, source_name = page_data
    payload = json.loads(content)
    if not isinstance(payload, dict):
        raise ValueError("A page result must be an object")
    if "cells" not in payload:
        raise ValueError("Page JSON must contain a cells field")
    raw_cells = payload["cells"]
    if raw_cells is not None and not isinstance(raw_cells, list):
        raise ValueError("Page JSON cells must be an array or null")

    # Validate page metadata first so malformed geometry cannot hide failed OCR.
    metadata = ParseResult.from_dict(
        {**payload, "cells": [] if raw_cells is not None else None}
    )
    if result_status(metadata) != "ok":
        logger.info("%s: skipped due to failed or truncated OCR", path)
        return None

    blocks: list[dict[str, Any]] = []
    valid_cells: list[LayoutBlock] = []
    malformed_boxes = 0
    for raw in raw_cells or []:
        block = validate_block_content(raw)
        blocks.append(block)
        try:
            coordinates = validate_bbox(block.get("bbox"))
        except ValueError:
            malformed_boxes += 1
        else:
            valid_cells.append(cast(LayoutBlock, {**block, "bbox": coordinates}))

    return ExportPage(
        result=replace(metadata, cells=valid_cells),
        source_name=source_name,
        blocks=blocks,
        malformed_boxes=malformed_boxes,
    )


def _read_page(path: Path) -> tuple[bytes, str] | None:
    """Read page data and source name, honoring a page manifest when present."""
    manifest_path = path.with_suffix(".manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return path.read_bytes(), path.stem

    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid page manifest: {manifest_path.name}")
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported manifest schema: {manifest_path.name}")
    if manifest.get("status") != "ok":
        return None

    source = manifest.get("source")
    source_path = source.get("path") if isinstance(source, dict) else None
    content = read_verified_result(path, manifest.get("result_sha256"))
    name = PureWindowsPath(source_path).name if isinstance(source_path, str) else ""
    return content, name or path.stem
