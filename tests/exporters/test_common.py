"""Test export resumption, parallel processing and batch timing."""

import os
from collections import defaultdict
from pathlib import Path
from unittest.mock import Mock

import pytest

from ocr_toolkit.exporters import common
from ocr_toolkit.exporters.common import export_pages
from ocr_toolkit.pipeline.writer import atomic_write

OUTCOMES = ("exported", "skipped", "failed")


class _RecordingWriter:
    def __init__(self):
        self.calls = 0

    def __call__(self, path: Path, destination: Path) -> str:
        self.calls += 1
        atomic_write(destination, f"{os.getpid()} {self.calls}")
        return "exported"


def test_parallel_export_reuses_writer_in_each_process(tmp_path):
    source, output = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    for i in range(7):
        (source / f"{i}.json").touch()
    writer = _RecordingWriter()

    counts = export_pages(
        source,
        output,
        suffix=".xml",
        write_page=writer,
        outcomes=OUTCOMES,
        workers=2,
    )

    assert counts["exported"] == 7
    assert counts["failed"] == 0
    assert writer.calls == 0
    calls = defaultdict(list)
    for path in output.glob("*.xml"):
        pid, call = map(int, path.read_text().split())
        assert pid != os.getpid()
        calls[pid].append(call)
    assert 1 <= len(calls) <= 2
    assert sum(map(len, calls.values())) == 7
    for sequence in calls.values():
        assert sorted(sequence) == list(range(1, len(sequence) + 1))


def test_fully_resumed_parallel_export_does_not_start_pool(tmp_path, monkeypatch):
    (tmp_path / "page.json").write_text("invalid json")
    (tmp_path / "page.xml").write_text("existing output")
    pool = Mock(side_effect=AssertionError("Pool must not start"))
    monkeypatch.setattr(common, "ProcessPoolExecutor", pool)

    counts = export_pages(
        tmp_path,
        None,
        suffix=".xml",
        write_page=Mock(),
        outcomes=OUTCOMES,
        resume=True,
        workers=8,
    )

    assert counts["resumed"] == 1
    assert counts["exported"] == counts["failed"] == 0
    assert counts["pages_per_second"] == 0
    pool.assert_not_called()


def test_parallel_resume_checks_outputs_in_parent(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    output.mkdir()
    for name in ("done", "empty", "missing", "inaccessible"):
        (source / f"{name}.json").touch()
    existing = output / "done.xml"
    existing.write_text("original")
    previous_mtime = existing.stat().st_mtime_ns
    (output / "empty.xml").touch()
    has_output = common._has_output
    checked = []

    def check(path):
        assert os.getpid() == parent_pid
        checked.append(path.name)
        if path.name == "inaccessible.xml":
            raise PermissionError("test")
        return has_output(path)

    parent_pid = os.getpid()
    monkeypatch.setattr(common, "_has_output", check)
    counts = export_pages(
        source,
        output,
        suffix=".xml",
        write_page=_RecordingWriter(),
        outcomes=OUTCOMES,
        resume=True,
        workers=2,
    )
    assert counts["resumed"] == 1 and counts["exported"] == 2
    assert counts["failed"] == 1
    assert set(checked) == {"done.xml", "empty.xml", "missing.xml", "inaccessible.xml"}
    assert existing.read_text() == "original"
    assert existing.stat().st_mtime_ns == previous_mtime
    assert (output / "empty.xml").stat().st_size > 0
    assert (output / "missing.xml").stat().st_size > 0
    assert not (output / "inaccessible.xml").exists()


@pytest.mark.parametrize("suffix", [".xml", ".txt"])
def test_resume_only_nonempty_outputs_and_keep_skips_separate(
    tmp_path, suffix, monkeypatch
):
    monkeypatch.setattr(common, "perf_counter", Mock(side_effect=[10.0, 14.0]))
    source, output = tmp_path / "ocr", tmp_path / "out"
    pages, results = source / "book", output / "book"
    pages.mkdir(parents=True)
    results.mkdir(parents=True)
    for name in ("done", "empty", "missing", "skip"):
        (pages / f"{name}.jpg.json").touch()
    done = results / f"done.jpg{suffix}"
    done.write_text("original")
    (results / f"empty.jpg{suffix}").touch()

    def write_page(path: Path, destination: Path) -> str:
        assert path.name != "done.jpg.json"
        if path.name == "skip.jpg.json":
            return "skipped"
        atomic_write(destination, "new")
        return "exported"

    counts = export_pages(
        source,
        output,
        suffix=suffix,
        write_page=write_page,
        outcomes=OUTCOMES,
        resume=True,
    )
    assert counts == {
        "exported": 2,
        "resumed": 1,
        "skipped": 1,
        "failed": 0,
        "elapsed_seconds": 4.0,
        "pages_per_second": 0.5,
    }
    assert done.read_text() == "original"
    for name in ("empty", "missing"):
        assert (results / f"{name}.jpg{suffix}").read_text() == "new"


def test_single_page_resume_is_opt_in(tmp_path):
    page = tmp_path / "page.json"
    page.touch()
    output = tmp_path / "page.xml"
    output.write_text("existing")
    writer = Mock(return_value="exported")
    counts = export_pages(
        page, None, suffix=".xml", write_page=writer, outcomes=OUTCOMES
    )
    assert counts["exported"] == 1
    assert counts["resumed"] == 0
    writer.assert_called_once_with(page, output)

    counts = export_pages(
        page, None, suffix=".xml", write_page=writer, outcomes=OUTCOMES, resume=True
    )
    assert counts["exported"] == 0
    assert counts["resumed"] == 1
    assert counts["pages_per_second"] == 0.0
    writer.assert_called_once()


def test_directory_at_output_path_is_not_a_completed_page(tmp_path):
    page = tmp_path / "page.json"
    page.touch()
    (tmp_path / "page.xml").mkdir()

    def write_page(path: Path, destination: Path) -> str:
        atomic_write(destination, "new")
        return "exported"

    counts = export_pages(
        page, None, suffix=".xml", write_page=write_page, outcomes=OUTCOMES, resume=True
    )
    assert counts["resumed"] == 0
    assert counts["failed"] == 1
    assert counts["pages_per_second"] == 0.0


def test_empty_batch_reports_time_and_zero_throughput(tmp_path):
    writer = Mock()
    summary = export_pages(
        tmp_path, None, suffix=".txt", write_page=writer, outcomes=OUTCOMES
    )
    assert summary["resumed"] == 0
    assert summary["elapsed_seconds"] >= 0
    assert summary["pages_per_second"] == 0.0
    writer.assert_not_called()


def test_zero_elapsed_time_avoids_division_by_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "perf_counter", lambda: 5.0)
    (tmp_path / "page.json").touch()
    summary = export_pages(
        tmp_path,
        None,
        suffix=".xml",
        write_page=Mock(return_value="exported"),
        outcomes=OUTCOMES,
    )
    assert summary["exported"] == 1
    assert summary["elapsed_seconds"] == summary["pages_per_second"] == 0.0
