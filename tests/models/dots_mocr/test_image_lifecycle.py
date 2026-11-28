"""Owned pixel buffers must not outlive encoding or be closed during encoding."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from ocr_toolkit.inference.client import InferenceResult
from ocr_toolkit.models.dots_mocr.parser import DotsMOCRParser
from ocr_toolkit.models.dots_mocr.resize import smart_resize


def assert_closed(image):
    with pytest.raises(ValueError, match="closed image"):
        image.getpixel((0, 0))


@pytest.mark.parametrize("response", ["cells", "invalid JSON"])
async def test_owned_image_closed_before_inference_preserves_dimensions(response):
    image = Image.new("RGB", (800, 600))
    height, width = smart_resize(600, 800, max_pixels=160000)
    text = json.dumps([{"bbox": [0, 0, width, height], "category": "Text"}])
    if response != "cells":
        text = response

    async def infer(*args, **kwargs):
        assert_closed(image)
        return InferenceResult(text, "stop", 100, 20, 0.1)

    client = MagicMock()
    client.infer = AsyncMock(side_effect=infer)
    with ThreadPoolExecutor(max_workers=1) as pool:
        parser = DotsMOCRParser(client, max_pixels=160000, encode_executor=pool)
        result = await parser.parse_owned(image)
    assert (result.page_width, result.page_height) == (800, 600)
    if response == "cells":
        assert result.cells is not None
        bbox = result.cells[0]["bbox"]
        assert bbox[:2] == [0, 0]
        assert abs(bbox[2] - 800) <= 1
        assert abs(bbox[3] - 600) <= 1
    else:
        assert result.filtered


async def test_cancellation_keeps_queued_cleanup_job_alive():
    image = Image.new("RGB", (80, 60))
    started = threading.Event()
    release = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)

    def block():
        started.set()
        release.wait(5)

    pool.submit(block)
    assert await asyncio.to_thread(started.wait, 5)
    client = MagicMock()
    client.infer = AsyncMock()
    parser = DotsMOCRParser(client, encode_executor=pool)
    try:
        task = asyncio.create_task(parser.parse_owned(image))
        await asyncio.sleep(0)  # Queue preprocessing behind the blocking job.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert image.getpixel((0, 0)) == (0, 0, 0)
    finally:
        release.set()
        await asyncio.to_thread(pool.shutdown, wait=True)
    assert_closed(image)
    client.infer.assert_not_awaited()


async def test_borrowed_image_remains_usable():
    image = Image.new("RGB", (80, 60), "red")
    client = MagicMock()
    client.infer = AsyncMock(return_value=InferenceResult("[]", "stop", 1, 1, 0.1))
    with ThreadPoolExecutor(max_workers=1) as pool:
        parser = DotsMOCRParser(client, encode_executor=pool)
        await parser.parse(image)
    assert image.getpixel((0, 0)) == (255, 0, 0)
    assert image.size == (80, 60)
    image.close()


@pytest.mark.parametrize("fail", [False, True])
def test_resized_temporary_closed_after_encoding(monkeypatch, fail):
    from ocr_toolkit.models.dots_mocr import parser as module

    images = []

    def encode(image, **kwargs):
        images.append(image)
        assert image.getpixel((0, 0)) == (0, 0, 0)
        if fail:
            raise RuntimeError("encoding failed")
        return "payload"

    monkeypatch.setattr(module, "encode_to_base64", encode)
    parser = DotsMOCRParser(MagicMock())
    with Image.new("RGB", (80, 60)) as image:
        if fail:
            with pytest.raises(RuntimeError, match="encoding failed"):
                parser._preprocess(image)
        else:
            parser._preprocess(image)
        assert image.getpixel((0, 0)) == (0, 0, 0)
    assert len(images) == 1
    assert_closed(images[0])
