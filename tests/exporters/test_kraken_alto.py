"""Exercise image pairing and word-level batch export without model downloads."""

import json
import struct
import zlib
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import pytest
from PIL import Image

from ocr_toolkit import ParseResult
from ocr_toolkit.alignment.kraken import KrakenOutOfMemoryError
from ocr_toolkit.cli import alto_main
from ocr_toolkit.exporters import alto, export_alto
from ocr_toolkit.pipeline.writer import finish_page, page_paths


@pytest.fixture
def backend(monkeypatch):
    factory = Mock()
    factory.return_value.align_page.return_value = {2: {1: (14, 8, 24, 13)}}
    monkeypatch.setattr(alto, "KrakenAligner", factory)
    return factory


@pytest.fixture
def result():
    return ParseResult(
        cells=[
            {"category": "Text", "bbox": [-1, 0, 10, 4], "text": "invalid"},
            {"category": "Text", "bbox": [10, 5, 70, 30], "text": "El año 1654"},
        ],
        page_width=80,
        page_height=40,
        raw_response="",
        filtered=False,
        finish_reason="stop",
        model_id="dots.mocr",
    )


def scan(path: Path, size=(80, 40)):
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("L", size) as im:
        im.save(path)


def test_cli_mirrors_tree_loads_once_and_preserves_every_word(
    tmp_path, result, backend, capsys
):
    pages, images, out = tmp_path / "ocr", tmp_path / "scans", tmp_path / "alto"
    for volume in ("one", "two"):
        scan(images / volume / "p.JPG")
        paths = page_paths(pages, Path(volume, "p.JPG"))
        finish_page(*paths, result, {"schema_version": 1, "status": "ok"})
    args = [
        "--input",
        str(pages),
        "--images",
        str(images),
        "--output",
        str(out),
        "--device",
        "cuda",
        "--on-invalid-box",
        "drop-box",
    ]
    assert alto_main(args) == 0
    assert json.loads(capsys.readouterr().out)["exported"] == 2
    backend.assert_called_once_with(
        device="cuda",
        num_threads=None,
        cuda_memory_limit_mib=None,
        reuse_recognition=False,
    )
    calls = backend.return_value.align_page.call_args_list
    assert len(calls) == 2
    for call in calls:
        assert [idx for idx, _ in call.args[1]] == [2]
    for volume in ("one", "two"):
        doc = ET.parse(out / volume / "p.JPG.xml")
        assert doc.findtext(".//{*}fileName") == "p.JPG"
        words = doc.findall(".//{*}String")
        assert [w.get("CONTENT") for w in words] == ["El", "año", "1654"]
        assert [w.get("HPOS") for w in words] == ["10", "14", "10"]
        assert [w.get("TAGREFS") for w in words] == [
            "paragraph-fallback",
            None,
            "paragraph-fallback",
        ]
        assert (pages / volume / "p.JPG.json").read_text() == result.to_json() + "\n"


def test_explicit_scan_and_default_cpu(tmp_path, result, backend):
    page = tmp_path / "page.json"
    page.write_text(result.to_json())
    image = tmp_path / "original.tif"
    scan(image)
    assert export_alto(page, images=image, on_invalid_box="drop-box")["exported"] == 1
    backend.assert_called_once_with(
        device="cpu",
        num_threads=None,
        cuda_memory_limit_mib=None,
        reuse_recognition=False,
    )
    doc = ET.parse(tmp_path / "page.xml")
    assert doc.findtext(".//{*}fileName") == "original.tif"


def test_resume_bypasses_json_scans_and_kraken(tmp_path, backend, capsys):
    page = tmp_path / "page.jpg.json"
    page.write_text("invalid JSON")
    output = tmp_path / "page.jpg.xml"
    output.write_text("<alto/>")
    args = ["--input", str(page), "--images", str(tmp_path), "--resume"]

    assert alto_main(args) == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts["resumed"] == 1
    assert counts["exported"] == 0
    assert counts["pages_per_second"] == 0.0
    assert export_alto(page, images=tmp_path, resume=True)["resumed"] == 1
    backend.assert_not_called()
    assert output.read_text() == "<alto/>"


def test_cuda_memory_limit_is_forwarded_to_kraken(tmp_path, result, backend, capsys):
    page = tmp_path / "page.json"
    page.write_text(result.to_json())
    image = tmp_path / "page.png"
    scan(image)
    args = [
        "--input",
        str(page),
        "--images",
        str(image),
        "--device",
        "cuda",
        "--on-invalid-box",
        "drop-box",
        "--cuda-memory-limit-mib",
        "2750",
    ]
    assert alto_main(args) == 0
    assert json.loads(capsys.readouterr().out)["exported"] == 1
    backend.assert_called_once_with(
        device="cuda",
        num_threads=None,
        cuda_memory_limit_mib=2750,
        reuse_recognition=False,
    )


def test_cli_enables_recognition_reuse(tmp_path, result, backend, capsys):
    page = tmp_path / "page.json"
    page.write_text(result.to_json())
    image = tmp_path / "page.png"
    scan(image)
    args = [
        "--input",
        str(page),
        "--images",
        str(image),
        "--reuse-recognition",
        "--on-invalid-box",
        "drop-box",
    ]
    assert alto_main(args) == 0
    assert json.loads(capsys.readouterr().out)["exported"] == 1
    backend.assert_called_once_with(
        device="cpu",
        num_threads=None,
        cuda_memory_limit_mib=None,
        reuse_recognition=True,
    )


@pytest.mark.parametrize(("device", "limit"), [("cpu", 2750), ("cuda", 0)])
def test_invalid_cuda_memory_limit_rejected(tmp_path, backend, device, limit):
    with pytest.raises(ValueError, match="cuda_memory_limit_mib"):
        export_alto(
            tmp_path, images=tmp_path, device=device, cuda_memory_limit_mib=limit
        )
    backend.assert_not_called()


def test_resume_realigns_only_empty_or_missing_xml(tmp_path, result, backend):
    for name in ("done", "empty", "missing"):
        (tmp_path / f"{name}.jpg.json").write_text(result.to_json())
    for name in ("empty", "missing"):
        scan(tmp_path / f"{name}.jpg")
    (tmp_path / "done.jpg.xml").write_text("<alto/>")
    (tmp_path / "empty.jpg.xml").touch()

    counts = export_alto(
        tmp_path, images=tmp_path, on_invalid_box="drop-box", resume=True
    )
    assert counts["exported"] == 2 and counts["resumed"] == 1
    assert backend.return_value.align_page.call_count == 2
    assert (tmp_path / "done.jpg.xml").read_text() == "<alto/>"
    for name in ("empty", "missing"):
        assert ET.parse(tmp_path / f"{name}.jpg.xml").find(".//{*}String") is not None


def test_index_scans_once_per_folder_only_for_plain_json(
    tmp_path, result, backend, monkeypatch
):
    for volume, suffix in (("one", ".jpg"), ("two", ".PNG"), ("exact", ".jpg")):
        folder = tmp_path / volume
        for stem in ("a", "b"):
            scan(folder / (stem + suffix))
            name = stem + suffix if volume == "exact" else stem
            (folder / f"{name}.json").write_text(result.to_json())

    visited = []
    iterdir = Path.iterdir

    def track(folder):
        visited.append(folder.name)
        return iterdir(folder)

    monkeypatch.setattr(Path, "iterdir", track)
    counts = export_alto(tmp_path, images=tmp_path, on_invalid_box="drop-box")
    assert counts["exported"] == 6
    assert sorted(visited) == ["one", "two"]
    for volume, name in (("one", "a.jpg"), ("two", "a.PNG")):
        doc = ET.parse(tmp_path / volume / "a.xml")
        assert doc.findtext(".//{*}fileName") == name


@pytest.mark.parametrize(
    "cells",
    [
        [],
        [{"category": "Picture", "bbox": [1, 1, 20, 20], "text": "illustration"}],
        [{"category": "Text", "bbox": [1, 1, 20, 20], "text": "  "}],
        [{"category": "Text", "bbox": [-1, 1, 20, 20], "text": "dropped"}],
    ],
)
def test_no_retained_text_exports_without_loading_kraken(
    tmp_path, result, backend, cells
):
    (tmp_path / "page.json").write_text(replace(result, cells=cells).to_json())
    scan(tmp_path / "page.png")
    counts = export_alto(tmp_path, images=tmp_path, on_invalid_box="drop-box")
    assert counts["exported"] == 1
    assert ET.parse(tmp_path / "page.xml").find(".//{*}String") is None
    backend.assert_not_called()


def test_invalid_document_and_skipped_pages_never_need_models(
    tmp_path, result, backend
):
    (tmp_path / "page.json").write_text(result.to_json())
    (tmp_path / "bad.json").write_text("{}")
    (tmp_path / "bad.manifest.json").write_text(
        '{"schema_version":1,"status":"failed"}'
    )
    counts = export_alto(tmp_path, images=tmp_path)
    assert counts["skipped"] == 1
    assert counts["dropped_documents"] == 1
    assert counts["pages_per_second"] == 0.0
    backend.assert_not_called()


def test_missing_ambiguous_and_wrong_size_scans_fail_only_their_page(
    tmp_path, result, backend
):
    for name in ("missing.jpg", "ambiguous", "wrong", "good"):
        (tmp_path / f"{name}.json").write_text(result.to_json())
    old = tmp_path / "wrong.xml"
    old.write_text("unchanged")
    scan(tmp_path / "ambiguous.png")
    scan(tmp_path / "ambiguous.jpg")
    scan(tmp_path / "wrong.jpg", (81, 40))
    scan(tmp_path / "good.png")
    counts = export_alto(tmp_path, images=tmp_path, on_invalid_box="drop-box")
    assert counts["failed"] == 3 and counts["exported"] == 1
    assert old.read_text() == "unchanged"
    assert (tmp_path / "good.xml").exists()
    backend.return_value.align_page.assert_called_once()


def test_cuda_oom_fails_only_one_page_and_resume_retries_it(tmp_path, result, backend):
    for name in ("one", "two", "three"):
        (tmp_path / f"{name}.json").write_text(result.to_json())
        scan(tmp_path / f"{name}.png")
    align = backend.return_value.align_page
    align.side_effect = [KrakenOutOfMemoryError("CUDA out of memory"), {}, {}]
    counts = export_alto(tmp_path, images=tmp_path, on_invalid_box="drop-box")
    assert counts["failed"] == 1 and counts["exported"] == 2
    assert align.call_count == 3
    completed = {p: p.stat().st_mtime_ns for p in tmp_path.glob("*.xml")}
    assert len(completed) == 2

    align.side_effect = None
    counts = export_alto(
        tmp_path, images=tmp_path, on_invalid_box="drop-box", resume=True
    )
    assert counts["resumed"] == 2 and counts["exported"] == 1
    assert align.call_count == 4
    assert len(list(tmp_path.glob("*.xml"))) == 3
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in completed.items())


def test_oversized_image_does_not_stop_parallel_export(tmp_path, result):
    page = replace(result, cells=[])
    for name in ("huge", "one", "two"):
        (tmp_path / f"{name}.json").write_text(page.to_json())
        scan(tmp_path / f"{name}.png")
    huge = tmp_path / "huge.png"
    # Change the PNG dimensions in its header without allocating a large image.
    content = bytearray(huge.read_bytes())
    content[16:24] = struct.pack(">II", 20_000, 20_000)
    content[29:33] = struct.pack(">I", zlib.crc32(content[12:29]))
    huge.write_bytes(content)
    with pytest.raises(Image.DecompressionBombError):
        Image.open(huge)

    counts = export_alto(tmp_path, images=tmp_path, workers=2)
    assert counts["failed"] == 1 and counts["exported"] == 2
    assert {path.name for path in tmp_path.glob("*.xml")} == {"one.xml", "two.xml"}


def test_manifest_uses_basename_and_verifies_json_before_alignment(
    tmp_path, result, backend
):
    image = tmp_path / "original.jpg"
    scan(image)
    paths = page_paths(tmp_path, Path("renamed.jpg"))
    finish_page(
        *paths,
        result,
        {"schema_version": 1, "status": "ok", "source": {"path": "../original.jpg"}},
    )
    counts = export_alto(tmp_path, images=tmp_path, on_invalid_box="drop-box")
    assert counts["exported"] == 1
    paths[0].write_text(result.to_json() + " ")
    counts = export_alto(tmp_path, images=tmp_path, on_invalid_box="drop-box")
    assert counts["failed"] == 1
    backend.assert_called_once()


def test_cli_rejects_invalid_combinations(tmp_path, backend):
    with pytest.raises(SystemExit) as exc:
        alto_main(["--input", str(tmp_path), "--device", "cuda"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        alto_main(["--input", str(tmp_path), "--reuse-recognition"])
    assert exc.value.code == 2
    scan(tmp_path / "p.jpg")
    with pytest.raises(ValueError, match="single page"):
        export_alto(tmp_path, images=tmp_path / "p.jpg")
    backend.assert_not_called()


def test_missing_extra_fails_without_silently_emitting_fallback_xml(
    tmp_path, result, backend, caplog
):
    backend.side_effect = ImportError("install the 'kraken' extra")
    (tmp_path / "page.json").write_text(result.to_json())
    scan(tmp_path / "page.png")
    args = [
        "--input",
        str(tmp_path),
        "--images",
        str(tmp_path),
        "--on-invalid-box",
        "drop-box",
    ]
    assert alto_main(args) == 1
    assert "install the 'kraken' extra" in caplog.text
    assert not (tmp_path / "page.xml").exists()
