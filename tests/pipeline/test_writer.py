"""Atomic replacement keeps existing content intact when a write fails."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from ocr_toolkit.pipeline.writer import atomic_write


def test_atomic_writes_use_unique_temporary_files_and_clean_up(tmp_path, monkeypatch):
    target = tmp_path / "page.json"
    target.write_text("original", encoding="utf-8")

    def fail(source, destination):
        raise OSError("Replacement failed")

    with monkeypatch.context() as patch:
        patch.setattr("ocr_toolkit.pipeline.writer.os.replace", fail)
        with pytest.raises(OSError, match="Replacement failed"):
            atomic_write(target, "replacement")
    assert target.read_text() == "original"
    assert not list(tmp_path.glob(".*.tmp"))
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [
            executor.submit(atomic_write, target, value) for value in ("one", "two")
        ]
        for result in results:
            result.result()
    assert target.read_text() in ("one", "two")
    assert not list(tmp_path.glob(".*.tmp"))
