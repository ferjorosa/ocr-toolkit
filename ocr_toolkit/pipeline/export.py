"""Discover, verify, and export saved OCR pages."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator
from pathlib import Path, PureWindowsPath

from filelock import FileLock

from ocr_toolkit.pipeline.writer import read_verified_result

logger = logging.getLogger(__name__)
_SIDECAR_SUFFIXES = (".manifest.json", "_manifest.json", "_metadata.json")
_RUN_SUMMARY = re.compile(r"(?:run_[0-9a-f]{32}|metrics_[0-9]{8}_[0-9]{4})\.json")


def export_pages(
    input_path: Path,
    output_dir: Path | None,
    *,
    suffix: str,
    write_page: Callable[[Path, Path], str],
    outcomes: tuple[str, ...],
) -> dict[str, int]:
    """Run a page exporter over an input file or tree and count the outcomes."""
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
    with FileLock(output_dir / ".ocr-toolkit.lock", timeout=0):
        for path in pages:
            relative = path.relative_to(root)
            destination = output_dir / relative.with_suffix(suffix)
            try:
                status = write_page(path, destination)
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


def read_page(path: Path) -> tuple[bytes, str] | None:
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
