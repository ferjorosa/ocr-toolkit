"""Bounded image processing with resumable page results and run summaries."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from typing import Any, Literal, ParamSpec, TypeVar
from uuid import uuid4

from filelock import FileLock
from PIL import Image

from ocr_toolkit.models.base import Parser
from ocr_toolkit.models.result import ParseResult
from ocr_toolkit.pipeline.config import PipelineConfig
from ocr_toolkit.pipeline.discover import ImageSpec, discover
from ocr_toolkit.pipeline.render import probe_pixels, render_image
from ocr_toolkit.pipeline.writer import (
    ResultStatus,
    atomic_write,
    begin_page,
    can_resume,
    count_out_of_bounds,
    fingerprint_source,
    finish_page,
    page_paths,
    result_status,
)

logger = logging.getLogger(__name__)
P = ParamSpec("P")
T = TypeVar("T")
_PageStage = Literal["input", "inference", "write"]
_PageStatus = ResultStatus | Literal["skipped"]


@dataclass(frozen=True)
class _PageResponse:
    result: ParseResult
    out_of_bounds_cells: int


@dataclass(frozen=True)
class _PageFailure:
    stage: _PageStage
    error: str


_PageOutcome = _PageResponse | _PageFailure | Literal["skipped"]


def _commit_page(
    result_path: Path,
    manifest_path: Path,
    outcome: _PageOutcome,
    manifest: dict[str, Any],
    elapsed_sec: float,
) -> _PageStatus:
    """Commit an outcome and return the status recorded in the manifest."""
    result = None
    status: _PageStatus
    fields: dict[str, object]
    if isinstance(outcome, _PageResponse):
        result = outcome.result
        status = result_status(result)
        fields = {
            "error": result.error,
            "error_stage": None if status == "ok" else "inference",
            "finish_reason": result.finish_reason,
            "out_of_bounds_cells": outcome.out_of_bounds_cells,
        }
    elif isinstance(outcome, _PageFailure):
        status = "error"
        fields = {"error": outcome.error, "error_stage": outcome.stage}
    else:
        status = outcome
        fields = {}
    finish_page(
        result_path,
        manifest_path,
        result,
        {**manifest, "status": status, **fields, "elapsed_sec": elapsed_sec},
    )
    return status


async def _io(function: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Finish a synchronous file operation before propagating cancellation."""
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(Exception):
            await task
        raise


async def _load_image(path: Path) -> Image.Image:
    """Release pixels if cancellation arrives while the decoder is running."""
    task = asyncio.create_task(asyncio.to_thread(render_image, path))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(Exception):
            image = await task
            image.close()
        raise


@dataclass
class RunSummary:
    """Counts and token usage for one batch, including skipped and failed pages."""

    total: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    resumed: int = 0
    oversize: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_sec: float = 0.0
    interrupted: bool = False
    run_id: str = field(default_factory=lambda: uuid4().hex)

    def to_dict(self) -> dict[str, Any]:
        """Return the run summary as JSON-compatible data."""
        return asdict(self)

    def _record_page(self, status: _PageStatus | Literal["resumed"]) -> None:
        if status == "ok":
            self.succeeded += 1
        elif status == "resumed":
            self.skipped += 1
            self.resumed += 1
        elif status == "skipped":
            self.skipped += 1
            self.oversize += 1
        else:
            self.failed += 1


class Pipeline:
    """
    Process one image directory and close its parser when the run ends.

    Input names retain image extensions in output paths. The output root is
    locked while processing, and every page has a versioned result and manifest.
    ``arun`` supports existing event loops; ``run`` is the synchronous entry point.
    """

    def __init__(
        self,
        parser: Parser,
        output_dir: Path,
        *,
        config: PipelineConfig | None = None,
    ) -> None:
        """Transfer the parser's lifecycle to this pipeline for one batch."""
        self._parser = parser
        self._output_dir = Path(output_dir).resolve()
        self._config = config or PipelineConfig()
        self._start_lock = Lock()
        self._started = False

    def run(self, input_dir: Path) -> RunSummary:
        """Process images synchronously and return the batch outcome."""
        return asyncio.run(self.arun(input_dir))

    async def arun(self, input_dir: Path) -> RunSummary:
        """Run the batch once, releasing the parser when the run ends."""
        with self._start_lock:
            if self._started:
                raise RuntimeError("A Pipeline instance can run only once")
            self._started = True

        started = time.monotonic()
        summary = RunSummary()
        try:
            images = await _io(discover, input_dir)
            summary.total = len(images)
            configuration = {
                "package_version": version("ocr-toolkit"),
                "result_schema_version": ParseResult.SCHEMA_VERSION,
                "parser": self._parser.configuration(),
                "generation": self._config.result_settings(),
            }
            # Normalize into the same representation used by the saved manifests.
            configuration = json.loads(json.dumps(configuration, allow_nan=False))
            await _io(self._output_dir.mkdir, parents=True, exist_ok=True)
            with FileLock(self._output_dir / ".ocr-toolkit.lock", timeout=0):
                try:
                    await self._process(images, configuration, summary)
                finally:
                    summary.elapsed_sec = round(time.monotonic() - started, 3)
                    summary.interrupted = (
                        summary.succeeded + summary.failed + summary.skipped
                        < summary.total
                    )
                    await _io(
                        atomic_write,
                        self._output_dir / f"run_{summary.run_id}.json",
                        json.dumps(summary.to_dict(), indent=2) + "\n",
                    )
            return summary
        finally:
            await self._parser.aclose()

    async def _process(
        self,
        images: list[ImageSpec],
        configuration: dict[str, Any],
        summary: RunSummary,
    ) -> None:
        queue: asyncio.Queue[ImageSpec | None] = asyncio.Queue(self._config.queue_depth)
        workers = min(self._config.infer_concurrency, len(images))

        async def feed() -> None:
            for image in images:
                await queue.put(image)
            for _ in range(workers):
                await queue.put(None)

        async def worker() -> None:
            while (image := await queue.get()) is not None:
                await self._process_image(image, configuration, summary)

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(feed())
            for _ in range(workers):
                tasks.create_task(worker())

    async def _process_image(
        self,
        image: ImageSpec,
        configuration: dict[str, Any],
        summary: RunSummary,
    ) -> None:
        started = time.monotonic()
        result_path, manifest_path = page_paths(self._output_dir, image.relative_path)
        stage: _PageStage = "input"
        outcome: _PageOutcome
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "source": None,
            "configuration": configuration,
            "status": "processing",
            "result_sha256": None,
            "error": None,
            "error_stage": None,
        }
        try:
            source = await _io(fingerprint_source, image.image_path)
            manifest["source"] = source
            skip_oversize = False
            if self._config.on_oversize == "skip":
                budget = self._parser.pixel_budget
                if budget is not None:
                    pixels = await _io(probe_pixels, image.image_path)
                    skip_oversize = pixels is not None and pixels > budget
            if not skip_oversize and await _io(
                can_resume,
                result_path,
                manifest_path,
                source,
                configuration,
                self._config.resume,
            ):
                summary._record_page("resumed")
                logger.info("resumed %s", image.relative_path)
                return
            stage = "write"
            await _io(begin_page, result_path, manifest_path, manifest)
            stage = "input"
            if skip_oversize:
                outcome = "skipped"
            else:
                rendered = await _load_image(image.image_path)
                stage = "inference"
                result = await self._parser.parse_owned(
                    rendered,
                    temperature=self._config.temperature,
                    top_p=self._config.top_p,
                    max_completion_tokens=self._config.max_completion_tokens,
                )
                summary.prompt_tokens += result.total_prompt_tokens
                summary.completion_tokens += result.total_completion_tokens
                stage = "input"
                current = await _io(image.image_path.stat)
                if (current.st_size, current.st_mtime_ns) != (
                    source["size"],
                    source["mtime_ns"],
                ):
                    raise OSError("Source changed during OCR")
                outcome = _PageResponse(
                    result=result,
                    out_of_bounds_cells=count_out_of_bounds(result),
                )
        except Exception as error:
            outcome = _PageFailure(stage, str(error))
            logger.error("%s failed during %s: %s", image.relative_path, stage, error)
        elapsed_sec = round(time.monotonic() - started, 3)
        try:
            status = await _io(
                _commit_page, result_path, manifest_path, outcome, manifest, elapsed_sec
            )
        except Exception as error:
            status = "error"
            logger.error("could not save %s: %s", image.relative_path, error)
        summary._record_page(status)
        logger.info(
            "%s: %s (%d/%d)",
            image.relative_path,
            status,
            summary.succeeded + summary.failed + summary.skipped,
            summary.total,
        )
