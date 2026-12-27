"""Verify text formatting and export of saved OCR pages."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import ANY

import pytest

from ocr_toolkit.cli import txt_main
from ocr_toolkit.exporters import export_text, to_plain_text
from ocr_toolkit.models.result import ParseResult
from ocr_toolkit.pipeline.writer import finish_page, page_paths


@pytest.fixture
def page_result() -> ParseResult:
    """Provide text in OCR block order, with furniture and explicit line wraps."""
    return ParseResult(
        cells=[
            {"bbox": [0, 0, 40, 10], "category": "Page-header", "text": "Gazette"},
            {
                "bbox": [0, 10, 40, 20],
                "category": "Text",
                "text": "élec-\r\n\ttrique et franco-espagnol",
            },
            {"bbox": [-5, 20, 40, 30], "category": "Table", "text": "re\u00ad\nvue"},
            {"bbox": [0, 30, 40, 40], "category": "Picture"},
            {"bbox": [0, 40, 40, 50], "category": "Page-footer", "text": "42"},
        ],
        raw_response="",
        filtered=False,
        finish_reason="stop",
        page_width=40,
        page_height=50,
    )


def test_plain_text_preserves_order_and_makes_cleanup_optional(page_result):
    assert to_plain_text(page_result) == (
        "Gazette\n\nélec-\n\ttrique et franco-espagnol\n\nre\u00ad\nvue\n\n42\n"
    )
    assert to_plain_text(
        page_result, exclude_headers_footers=True, dehyphenate=True
    ) == ("électrique et franco-espagnol\n\nrevue\n")


def test_single_page_exports_text_with_malformed_boxes(tmp_path, capsys, page_result):
    path = tmp_path / "page.json"
    payload = page_result.to_dict()
    payload["cells"][1]["bbox"] = [12, 4]
    del payload["cells"][2]["bbox"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert (
        txt_main(["--input", str(path), "--exclude-headers-footers", "--dehyphenate"])
        == 0
    )
    assert (tmp_path / "page.txt").read_bytes() == (
        "électrique et franco-espagnol\n\nrevue\n".encode()
    )
    assert json.loads(capsys.readouterr().out)["exported"] == 1
    assert json.loads(path.read_text(encoding="utf-8")) == payload


def test_resume_txt_keeps_completed_outputs_until_explicit_regeneration(
    tmp_path, capsys, page_result
):
    page = tmp_path / "page.json"
    page.write_text(page_result.to_json(), encoding="utf-8")
    output = tmp_path / "page.txt"
    output.write_text("previous")
    args = ["--input", str(page), "--dehyphenate"]
    assert txt_main([*args, "--resume"]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts["resumed"] == 1 and counts["exported"] == 0
    assert counts["pages_per_second"] == 0.0
    assert export_text(page, resume=True) == {**counts, "elapsed_seconds": ANY}
    assert output.read_text() == "previous"

    assert txt_main(args) == 0
    counts = json.loads(capsys.readouterr().out)
    assert "resumed" not in counts and counts["exported"] == 1
    assert output.read_text(encoding="utf-8") == to_plain_text(
        page_result, dehyphenate=True
    )


def test_text_batch_checks_manifests_and_skips_empty_or_failed_pages(
    tmp_path, capsys, page_result
):
    root = tmp_path / "ocr"
    pages = root / "volume"
    output = tmp_path / "txt"
    manifest = {"schema_version": 1, "status": "ok"}

    finish_page(*page_paths(pages, Path("page.jpg")), page_result, manifest)
    finish_page(*page_paths(pages, Path("page.png")), page_result, manifest)
    finish_page(
        *page_paths(pages, Path("blank.jpg")), replace(page_result, cells=[]), manifest
    )
    truncated = replace(page_result, finish_reason="length")
    (pages / "truncated.jpg.json").write_text(truncated.to_json(), encoding="utf-8")
    finish_page(
        *page_paths(pages, Path("unfinished.jpg")),
        page_result,
        {**manifest, "status": "processing"},
    )
    damaged, sidecar = page_paths(pages, Path("damaged.jpg"))
    finish_page(damaged, sidecar, page_result, manifest)
    damaged.write_text("changed after OCR", encoding="utf-8")
    (root / f"run_{'a' * 32}.json").write_text("{}", encoding="utf-8")

    assert txt_main(["--input", str(root), "--output", str(output)]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "exported": 2,
        "empty_skipped": 1,
        "skipped": 2,
        "failed": 1,
        "elapsed_seconds": ANY,
        "pages_per_second": ANY,
    }
    expected = {output / "volume" / name for name in ("page.jpg.txt", "page.png.txt")}
    assert set(output.rglob("*.txt")) == expected
    for path in expected:
        assert path.read_text(encoding="utf-8") == to_plain_text(page_result)
