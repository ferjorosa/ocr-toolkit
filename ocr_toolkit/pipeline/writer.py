"""Atomic page storage, source fingerprints, and resume verification."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

from ocr_toolkit.models.result import ParseResult
from ocr_toolkit.pipeline.config import ResumeMode

ResultStatus = Literal["ok", "error", "length"]


def atomic_write(path: Path, text: str) -> None:
    """Replace a file using a unique sibling temporary file and clean up on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def fingerprint_source(path: Path) -> dict[str, Any]:
    """Hash source content and detect changes while reading the file."""
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise OSError(f"Source changed while being read: {path}")
    return {
        "path": str(path),
        "size": after.st_size,
        "mtime_ns": after.st_mtime_ns,
        "sha256": digest,
    }


def page_paths(output_dir: Path, relative: Path) -> tuple[Path, Path]:
    """Preserve the complete source name when deriving result and manifest paths."""
    base = output_dir / relative
    return base.with_name(base.name + ".json"), base.with_name(
        base.name + ".manifest.json"
    )


def result_status(result: ParseResult) -> ResultStatus:
    """Distinguish token truncation, unusable responses, and usable page results."""
    if result.finish_reason == "length":
        return "length"
    if result.filtered or result.finish_reason == "repetition":
        return "error"
    return "ok"


def count_out_of_bounds(result: ParseResult) -> int:
    """Count blocks extending beyond the original page dimensions."""
    return sum(
        1
        for block in result.cells or []
        if block["bbox"][0] < 0
        or block["bbox"][1] < 0
        or block["bbox"][2] > result.page_width
        or block["bbox"][3] > result.page_height
    )


def read_verified_result(result_path: Path, expected_sha256: object) -> bytes:
    """Read the exact result recorded by a completed page manifest."""
    content = result_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"Result does not match its manifest: {result_path}")
    return content


def _matches_result_configuration(saved: object, current: dict[str, Any]) -> bool:
    """Compare configurations, ignoring the selection policy in older manifests."""
    if (
        isinstance(saved, dict)
        and isinstance(generation := saved.get("generation"), dict)
        and generation.get("on_oversize") in ("skip", "downscale")
    ):
        generation = generation.copy()
        del generation["on_oversize"]
        saved = {**saved, "generation": generation}
    return saved == current


def can_resume(
    result_path: Path,
    manifest_path: Path,
    source: dict[str, Any],
    configuration: dict[str, Any],
    mode: ResumeMode,
) -> bool:
    """Verify provenance, result integrity, and completion status before skipping."""
    if mode == "none":
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            return False
        if manifest.get("source") != source or not _matches_result_configuration(
            manifest.get("configuration"), configuration
        ):
            return False
        if manifest.get("status") not in ("ok", "error", "length"):
            return False
        content = read_verified_result(result_path, manifest.get("result_sha256"))
        result = ParseResult.from_json(content.decode("utf-8"))
    except (OSError, ValueError, UnicodeError):
        return False
    status = result_status(result)
    if manifest.get("status") != status:
        return False
    if mode == "any":
        return True
    if status != "ok":
        return False
    return mode != "bounds" or count_out_of_bounds(result) == 0


def begin_page(
    result_path: Path, manifest_path: Path, manifest: dict[str, Any]
) -> None:
    """Mark a page in progress before invalidating a previous result."""
    atomic_write(manifest_path, json.dumps(manifest, indent=2) + "\n")
    result_path.unlink(missing_ok=True)


def finish_page(
    result_path: Path,
    manifest_path: Path,
    result: ParseResult | None,
    manifest: dict[str, Any],
) -> None:
    """Write result content first and commit its hash in the final manifest."""
    manifest = {**manifest, "result_sha256": None}
    if result is not None:
        text = result.to_json() + "\n"
        atomic_write(result_path, text)
        manifest["result_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    else:
        result_path.unlink(missing_ok=True)
    atomic_write(manifest_path, json.dumps(manifest, indent=2) + "\n")
