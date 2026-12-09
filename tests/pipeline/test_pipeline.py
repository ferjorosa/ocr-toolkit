"""Batch outcomes, bounded concurrency, and safe resume behavior."""

import asyncio
import json
import os
import threading
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from filelock import FileLock, Timeout
from PIL import Image

from ocr_toolkit.models.base import Parser
from ocr_toolkit.models.result import LayoutBlock, ParseResult
from ocr_toolkit.pipeline import Pipeline, PipelineConfig
from ocr_toolkit.pipeline.discover import discover


class ScriptedParser(Parser):
    """A controllable parser that records concurrency and cleanup."""

    def __init__(self, outcome="ok", profile="default", budget=None):
        """Configure the response and resume identity for a simulated model."""
        self.outcome = outcome
        self.profile = profile
        self.budget = budget
        self.calls = self.active = self.peak = 0
        self.closed = False
        self.started = asyncio.Event()
        self.start_threshold = 1
        self.release = None

    @property
    def pixel_budget(self):
        """Return a simulated model's pixel budget."""
        return self.budget

    def configuration(self):
        """Expose output-affecting settings independently from scripted responses."""
        return {
            **super().configuration(),
            "profile": self.profile,
            "budget": self.budget,
        }

    async def parse(self, image: Image.Image, **kwargs):
        """Simulate asynchronous inference while exercising image ownership."""
        self.calls += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        if self.active >= self.start_threshold:
            self.started.set()
        try:
            if self.release is not None:
                await self.release.wait()
            await asyncio.sleep(0.005)
            if self.outcome == "raise":
                raise RuntimeError("Inference failed")
            filtered = self.outcome == "filtered"
            extra = 1 if self.outcome == "bounds" else 0
            cells: list[LayoutBlock] | None = (
                None
                if filtered
                else [
                    {
                        "bbox": [0, 0, image.width + extra, image.height],
                        "category": "Text",
                        "text": "hello",
                    }
                ]
            )
            return ParseResult(
                cells=cells,
                raw_response="raw",
                filtered=filtered,
                finish_reason="length" if self.outcome == "length" else "stop",
                page_width=image.width,
                page_height=image.height,
                model_id="dots.mocr",
                error="Invalid response" if filtered else None,
                total_prompt_tokens=2,
                total_completion_tokens=3,
            )
        finally:
            self.active -= 1

    async def aclose(self):
        """Record deterministic parser cleanup."""
        assert self.active == 0
        self.closed = True


def make_image(path, size=(80, 60)):
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", size) as image:
        image.save(path)


async def test_batch_preserves_names_and_bounds_concurrency(tmp_path):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    for name in ("volume/page.jpg", "volume/page.png", "page.tiff", "other.png"):
        make_image(inputs / name)
    parser = ScriptedParser()
    parser.release = asyncio.Event()
    parser.start_threshold = 2
    task = asyncio.create_task(
        Pipeline(
            parser,
            outputs,
            config=PipelineConfig(infer_concurrency=2, queue_depth=1),
        ).arun(inputs)
    )
    try:
        await asyncio.wait_for(parser.started.wait(), timeout=5)
    finally:
        parser.release.set()
    summary = await task
    assert (summary.total, summary.succeeded, summary.failed) == (4, 4, 0)
    assert (summary.prompt_tokens, summary.completion_tokens) == (8, 12)
    assert parser.peak == 2
    assert parser.closed
    for spec in discover(inputs):
        saved = outputs / (spec.relative_path.as_posix() + ".json")
        result = ParseResult.from_json(saved.read_text(encoding="utf-8"))
        assert result.cells is not None
        assert result.cells[0]["text"] == "hello"
    saved_summary = json.loads((outputs / f"run_{summary.run_id}.json").read_text())
    assert saved_summary == summary.to_dict()


async def test_empty_and_invalid_directories_close_parser(tmp_path):
    parser = ScriptedParser()
    summary = await Pipeline(parser, tmp_path / "out").arun(tmp_path)
    assert summary.total == summary.succeeded == 0
    assert parser.closed
    invalid = ScriptedParser()
    pipeline = Pipeline(invalid, tmp_path / "out")
    with pytest.raises(NotADirectoryError):
        await pipeline.arun(tmp_path / "missing")
    assert invalid.closed
    with pytest.raises(RuntimeError, match="run only once"):
        await pipeline.arun(tmp_path)


def test_pipeline_reuse_preserves_completed_output(tmp_path):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    parser = ScriptedParser()
    pipeline = Pipeline(parser, outputs, config=PipelineConfig(resume="none"))

    summary = pipeline.run(inputs)
    assert summary.succeeded == 1
    result = outputs / "page.png.json"
    manifest = outputs / "page.png.manifest.json"
    saved_result, saved_manifest = result.read_bytes(), manifest.read_bytes()

    with pytest.raises(RuntimeError, match="run only once"):
        pipeline.run(inputs)

    assert result.read_bytes() == saved_result
    assert manifest.read_bytes() == saved_manifest
    assert list(outputs.glob("run_*.json")) == [outputs / f"run_{summary.run_id}.json"]
    assert parser.calls == 1


async def test_overlapping_pipeline_call_does_not_close_active_parser(
    tmp_path, monkeypatch
):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    parser = ScriptedParser()
    parser.release = asyncio.Event()
    close = AsyncMock(wraps=parser.aclose)
    monkeypatch.setattr(parser, "aclose", close)
    pipeline = Pipeline(parser, outputs)
    running = asyncio.create_task(pipeline.arun(inputs))

    try:
        await asyncio.wait_for(parser.started.wait(), timeout=5)
        with pytest.raises(RuntimeError, match="run only once"):
            await pipeline.arun(inputs)
        close.assert_not_awaited()
    finally:
        parser.release.set()
        summary = await running

    assert summary.succeeded == parser.calls == 1
    close.assert_awaited_once()


@pytest.mark.parametrize("outcome", ["raise", "filtered", "length"])
async def test_failed_pages_are_reported_and_retried(tmp_path, outcome):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    first = await Pipeline(ScriptedParser(outcome), outputs).arun(inputs)
    assert (first.succeeded, first.failed) == (0, 1)
    manifest = json.loads((outputs / "page.png.manifest.json").read_text())
    assert manifest["error_stage"] == "inference"
    if outcome != "raise":
        assert (first.prompt_tokens, first.completion_tokens) == (2, 3)
        assert (outputs / "page.png.json").exists()
    retry = ScriptedParser()
    summary = await Pipeline(retry, outputs).arun(inputs)
    assert summary.succeeded == retry.calls == 1


@pytest.mark.parametrize("change", ["source", "settings", "model"])
async def test_changed_inputs_or_processing_settings_are_reprocessed(tmp_path, change):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    image = inputs / "page.png"
    make_image(image)
    image.write_bytes(image.read_bytes() + b"marker0")
    await Pipeline(ScriptedParser(), outputs).arun(inputs)
    config = PipelineConfig()
    parser = ScriptedParser()
    if change == "source":
        original = image.stat()
        image.write_bytes(image.read_bytes()[:-1] + b"1")
        os.utime(image, ns=(original.st_atime_ns, original.st_mtime_ns))
        assert image.stat().st_size == original.st_size
    elif change == "settings":
        config = replace(config, max_completion_tokens=4096)
    else:
        parser.profile = "different-model"
    summary = await Pipeline(parser, outputs, config=config).arun(inputs)
    assert summary.succeeded == parser.calls == 1
    unchanged = ScriptedParser(profile=parser.profile)
    summary = await Pipeline(
        unchanged,
        outputs,
        config=replace(
            config,
            infer_concurrency=3,
            queue_depth=1,
        ),
    ).arun(inputs)
    assert summary.resumed == 1
    assert unchanged.calls == 0


@pytest.mark.parametrize("damage", ["missing", "modified", "manifest"])
async def test_missing_or_damaged_outputs_are_reprocessed(tmp_path, damage):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    await Pipeline(ScriptedParser(), outputs).arun(inputs)
    result = outputs / "page.png.json"
    if damage == "missing":
        result.unlink()
    elif damage == "modified":
        payload = json.loads(result.read_text())
        payload["cells"][0]["text"] = "modified"
        result.write_text(json.dumps(payload))
    else:
        (outputs / "page.png.manifest.json").write_text("[]")
    retry = ScriptedParser()
    summary = await Pipeline(retry, outputs).arun(inputs)
    assert summary.succeeded == retry.calls == 1


@pytest.mark.parametrize(
    ("outcome", "mode", "resumes"),
    [
        ("filtered", "any", True),
        ("length", "any", True),
        ("raise", "any", False),
        ("bounds", "bounds", False),
    ],
)
async def test_resume_policies_respect_saved_result_quality(
    tmp_path, outcome, mode, resumes
):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    await Pipeline(ScriptedParser(outcome), outputs).arun(inputs)
    retry = ScriptedParser()
    summary = await Pipeline(retry, outputs, config=PipelineConfig(resume=mode)).arun(
        inputs
    )
    assert retry.calls == (0 if resumes else 1)
    assert summary.resumed == summary.skipped == (1 if resumes else 0)


@pytest.mark.parametrize("legacy_manifest", [False, True])
async def test_oversize_policy_changes_only_affect_oversized_pages(
    tmp_path, legacy_manifest
):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    make_image(inputs / "large.png", size=(160, 120))
    budget = 80 * 60
    parser = ScriptedParser(budget=budget)
    first = await Pipeline(parser, outputs).arun(inputs)
    assert first.skipped == first.oversize == 1
    assert first.succeeded == parser.calls == 1

    small_result = outputs / "page.png.json"
    small_manifest = outputs / "page.png.manifest.json"
    if legacy_manifest:
        manifest = json.loads(small_manifest.read_bytes())
        manifest["configuration"]["generation"]["on_oversize"] = "skip"
        small_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    saved_result = small_result.read_bytes()
    saved_manifest = small_manifest.read_bytes()

    downscale = PipelineConfig(on_oversize="downscale")
    parser = ScriptedParser(budget=budget)
    second = await Pipeline(parser, outputs, config=downscale).arun(inputs)
    assert (second.resumed, second.oversize, second.succeeded) == (1, 0, 1)
    assert parser.calls == 1
    large_result = outputs / "large.png.json"
    assert large_result.is_file()

    parser = ScriptedParser(budget=budget)
    repeat = await Pipeline(parser, outputs, config=downscale).arun(inputs)
    assert repeat.resumed == 2
    assert parser.calls == 0

    parser = ScriptedParser(budget=budget)
    last = await Pipeline(parser, outputs).arun(inputs)
    assert (last.skipped, last.resumed, last.oversize) == (2, 1, 1)
    assert parser.calls == 0
    assert not large_result.exists()
    large_manifest = json.loads((outputs / "large.png.manifest.json").read_bytes())
    assert large_manifest["status"] == "skipped"
    assert small_result.read_bytes() == saved_result
    assert small_manifest.read_bytes() == saved_manifest


async def test_oversize_manifest_write_failure_counts_as_failed(tmp_path, monkeypatch):
    from ocr_toolkit.pipeline import writer

    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    original = writer.atomic_write

    def fail_skip_commit(path, text):
        if (
            path.name.endswith(".manifest.json")
            and json.loads(text)["status"] == "skipped"
        ):
            raise OSError("Could not save skip status")
        original(path, text)

    monkeypatch.setattr(writer, "atomic_write", fail_skip_commit)
    summary = await Pipeline(ScriptedParser(budget=100), outputs).arun(inputs)
    assert (summary.failed, summary.skipped, summary.oversize) == (1, 0, 0)
    manifest = json.loads((outputs / "page.png.manifest.json").read_bytes())
    assert manifest["status"] == "processing"


async def test_another_run_cannot_write_the_same_output_root(tmp_path):
    make_image(tmp_path / "in/page.png")
    outputs = tmp_path / "out"
    outputs.mkdir()
    parser = ScriptedParser()
    with FileLock(outputs / ".ocr-toolkit.lock", timeout=0):
        with pytest.raises(Timeout):
            await Pipeline(parser, outputs).arun(tmp_path / "in")
    assert parser.closed
    assert parser.calls == 0


async def test_cancellation_closes_resources_and_leaves_page_retryable(tmp_path):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    parser = ScriptedParser()
    parser.release = asyncio.Event()
    pipeline = Pipeline(parser, outputs)
    task = asyncio.create_task(pipeline.arun(inputs))
    await asyncio.wait_for(parser.started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert parser.closed
    run = next(outputs.glob("run_*.json"))
    assert json.loads(run.read_text())["interrupted"]
    parser.release.set()
    with pytest.raises(RuntimeError, match="run only once"):
        await pipeline.arun(inputs)
    summary = await Pipeline(ScriptedParser(), outputs).arun(inputs)
    assert summary.succeeded == 1


async def test_interrupted_result_manifest_pair_is_repaired(tmp_path, monkeypatch):
    from ocr_toolkit.pipeline import writer

    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    original = writer.atomic_write

    def interrupt_commit(path, text):
        if path.name.endswith(".manifest.json") and json.loads(text)["status"] == "ok":
            raise OSError("Interrupted manifest commit")
        original(path, text)

    with monkeypatch.context() as patch:
        patch.setattr(writer, "atomic_write", interrupt_commit)
        first = await Pipeline(ScriptedParser(), outputs).arun(inputs)
    assert first.failed == 1
    assert (outputs / "page.png.json").exists()
    parser = ScriptedParser()
    summary = await Pipeline(parser, outputs).arun(inputs)
    assert summary.succeeded == parser.calls == 1


def test_discovery_rejects_result_file_directory_collisions(tmp_path):
    make_image(tmp_path / "page.jpg")
    make_image(tmp_path / "page.jpg.json/other.png")
    with pytest.raises(ValueError, match="Conflicting output"):
        discover(tmp_path)


async def test_source_changed_during_inference_is_failed_with_usage_preserved(
    tmp_path,
    monkeypatch,
):
    inputs, outputs = tmp_path / "in", tmp_path / "out"
    source = inputs / "page.png"
    make_image(source)
    parser = ScriptedParser()
    original = parser.parse

    async def change_source(image, **kwargs):
        result = await original(image, **kwargs)
        source.write_bytes(source.read_bytes() + b"changed")
        return result

    monkeypatch.setattr(parser, "parse", change_source)
    summary = await Pipeline(parser, outputs).arun(inputs)
    assert summary.failed == 1
    assert (summary.prompt_tokens, summary.completion_tokens) == (2, 3)
    assert not (outputs / "page.png.json").exists()
    manifest = json.loads((outputs / "page.png.manifest.json").read_text())
    assert manifest["error_stage"] == "input"


async def test_cancelled_decoder_releases_its_image_before_returning(
    tmp_path,
    monkeypatch,
):
    from ocr_toolkit.pipeline import pipeline as module

    inputs, outputs = tmp_path / "in", tmp_path / "out"
    make_image(inputs / "page.png")
    started, release = threading.Event(), threading.Event()
    rendered = Image.new("RGB", (80, 60))

    def decode(path):
        started.set()
        assert release.wait(5)
        return rendered

    monkeypatch.setattr(module, "render_image", decode)
    parser = ScriptedParser()
    task = asyncio.create_task(Pipeline(parser, outputs).arun(inputs))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        with pytest.raises(ValueError, match="closed image"):
            rendered.getpixel((0, 0))
        assert parser.closed
        assert parser.calls == 0
    finally:
        release.set()
        rendered.close()
