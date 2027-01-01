"""Verify ALTO geometry policies and export of saved batch results."""

import json
from pathlib import Path
from typing import cast
from xml.etree import ElementTree as ET

import pytest

from ocr_toolkit import ParseResult
from ocr_toolkit.cli import alto_main
from ocr_toolkit.exporters import InvalidBoxPolicy, export_alto, to_alto_xml
from ocr_toolkit.pipeline.writer import finish_page, page_paths

NS = {"a": "http://www.loc.gov/standards/alto/ns-v3#"}


@pytest.fixture
def page_result() -> ParseResult:
    """Provide text, a table with transcription, and a picture on the page edge."""
    return ParseResult(
        cells=[
            {"category": "Text", "bbox": [0, 0, 30, 20], "text": "Café & té\x00"},
            {"category": "Table", "bbox": [40, 0, 100, 30], "text": "Table text"},
            {"category": "Picture", "bbox": [30, 30, 100, 80]},
        ],
        raw_response="",
        filtered=False,
        finish_reason="stop",
        page_width=100,
        page_height=80,
        model_id="dots.mocr",
    )


def test_alto_preserves_block_geometry_and_table_text(page_result):
    xml = to_alto_xml(page_result, source_image_filename="page&scan.jpg")
    assert xml is not None
    root = ET.fromstring(xml)
    assert root.get("SCHEMAVERSION") == "3.0"
    assert root.findtext(".//a:fileName", namespaces=NS) == "page&scan.jpg"
    assert "dots.mocr" in (root.findtext(".//a:softwareName", namespaces=NS) or "")
    page = root.find(".//a:Page", NS)
    assert page is not None
    assert (page.get("WIDTH"), page.get("HEIGHT")) == ("100", "80")
    picture = page.find(".//a:Illustration", NS)
    assert picture is not None
    assert (picture.get("HPOS"), picture.get("WIDTH")) == ("30", "70")
    assert [element.get("CONTENT") for element in page.findall(".//a:String", NS)] == [
        "Café & té",
        "Table text",
    ]
    assert (
        page.find(".//a:ComposedBlock/a:TextBlock/a:TextLine/a:String", NS) is not None
    )


@pytest.mark.parametrize("policy", ["drop-document", "drop-box"])
def test_cli_applies_box_policy_to_saved_json(tmp_path, capsys, policy, page_result):
    page = tmp_path / "page.json"
    document = tmp_path / "page.xml"
    payload = page_result.to_dict()
    payload["cells"].extend(
        [
            {"category": "Text", "bbox": [-1, 0, 1, 10], "text": "out of bounds"},
            {"category": "Text", "bbox": [1, 0, 1, 10], "text": "zero width"},
            {"category": "Text", "bbox": [1, 0, 2], "text": "malformed box"},
        ]
    )
    page.write_text(json.dumps(payload), encoding="utf-8")
    args = ["--input", str(page), "--on-invalid-box", policy]

    assert alto_main(args) == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts["exported"] == int(policy == "drop-box")
    assert counts["dropped_documents"] == int(policy == "drop-document")
    assert counts["resumed"] == 0
    if policy == "drop-document":
        assert counts["pages_per_second"] == 0.0
        assert not document.exists()
    else:
        xml = document.read_text(encoding="utf-8")
        blocks = ET.fromstring(xml).findall(".//a:PrintSpace/*", NS)
        assert len(blocks) == 3
        assert blocks[0].get("WIDTH") == "30"
        assert alto_main(["--input", str(page)]) == 0
        assert document.read_text(encoding="utf-8") == xml
    assert json.loads(page.read_text(encoding="utf-8")) == payload


def test_batch_export_honors_toolkit_manifests(tmp_path, capsys, page_result):
    input_dir = tmp_path / "ocr"
    output_dir = tmp_path / "alto"
    manifest = {
        "schema_version": 1,
        "status": "ok",
        "source": {"path": "scans/original.jpg"},
    }
    source = input_dir / "volume"
    source.mkdir(parents=True)

    finish_page(*page_paths(source, Path("page.jpg")), page_result, manifest)
    finish_page(
        *page_paths(source, Path("page.png")),
        page_result,
        {**manifest, "status": "processing"},
    )
    damaged_page, damaged_manifest = page_paths(source, Path("damaged.jpg"))
    finish_page(damaged_page, damaged_manifest, page_result, manifest)
    damaged_page.write_text("changed after OCR", encoding="utf-8")
    (input_dir / f"run_{'a' * 32}.json").write_text("{}", encoding="utf-8")

    assert alto_main(["--input", str(input_dir), "--output", str(output_dir)]) == 1
    counts = json.loads(capsys.readouterr().out)
    assert counts["exported"] == 1
    assert counts["skipped"] == 1
    assert counts["failed"] == 1
    xml = output_dir / "volume" / "page.jpg.xml"
    assert set(output_dir.rglob("*.xml")) == {xml}
    assert ET.parse(xml).findtext(".//a:fileName", namespaces=NS) == "original.jpg"


def test_parallel_alto_matches_serial_export(tmp_path, page_result):
    source = tmp_path / "ocr" / "volume"
    source.mkdir(parents=True)
    for name in ("one", "two", "three"):
        (source / f"{name}.jpg.json").write_text(page_result.to_json())
    (source / "invalid.json").write_text("invalid json")
    invalid_box = page_result.to_dict()
    invalid_box["cells"][0]["bbox"] = [-1, 0, 30, 20]
    (source / "dropped.json").write_text(json.dumps(invalid_box))

    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    for output, workers in ((serial, 1), (parallel, 2)):
        counts = export_alto(source.parent, output, workers=workers)
        assert counts["exported"] == 3
        assert counts["failed"] == counts["dropped_documents"] == 1
        assert counts["resumed"] == counts["skipped"] == 0

    files = sorted(path.relative_to(serial) for path in serial.rglob("*.xml"))
    assert files == sorted(
        path.relative_to(parallel) for path in parallel.rglob("*.xml")
    )
    assert all(
        (serial / path).read_bytes() == (parallel / path).read_bytes() for path in files
    )


@pytest.mark.parametrize("workers", [0, -1])
def test_invalid_worker_count_rejected(tmp_path, workers):
    with pytest.raises(ValueError, match="workers must be a positive integer"):
        export_alto(tmp_path, workers=workers)


def test_single_and_batch_exports_preserve_block_ids_after_filtering(
    tmp_path, page_result
):
    payload = page_result.to_dict()
    payload["cells"][1]["bbox"] = [40, 0, 101, 30]
    result = ParseResult.from_dict(payload)
    page = tmp_path / "page.jpg.json"
    page.write_text(result.to_json(), encoding="utf-8")

    assert to_alto_xml(result, source_image_filename="page.jpg") is None
    xml = to_alto_xml(
        result, source_image_filename="page.jpg", on_invalid_box="drop-box"
    )
    assert xml is not None
    blocks = ET.fromstring(xml).findall(".//a:PrintSpace/*", NS)
    assert [block.get("ID") for block in blocks] == ["B1", "B3"]
    assert "Table text" not in xml
    assert export_alto(page, on_invalid_box="drop-box")["exported"] == 1
    assert page.with_suffix(".xml").read_text(encoding="utf-8") == xml


def test_malformed_box_alone_triggers_saved_page_policy(tmp_path, page_result):
    payload = page_result.to_dict()
    del payload["cells"][1]["bbox"]
    page = tmp_path / "page.json"
    page.write_text(json.dumps(payload), encoding="utf-8")
    assert export_alto(page)["dropped_documents"] == 1
    assert not page.with_suffix(".xml").exists()
    assert export_alto(page, on_invalid_box="drop-box")["exported"] == 1
    assert "Table text" not in page.with_suffix(".xml").read_text(encoding="utf-8")


def test_unknown_box_policy_rejected_even_for_empty_batch(tmp_path, page_result):
    invalid = cast(InvalidBoxPolicy, "unknown")
    with pytest.raises(ValueError, match="Unknown invalid box policy"):
        export_alto(tmp_path, on_invalid_box=invalid)
    with pytest.raises(ValueError, match="Unknown invalid box policy"):
        to_alto_xml(
            page_result, source_image_filename="page.jpg", on_invalid_box=invalid
        )
