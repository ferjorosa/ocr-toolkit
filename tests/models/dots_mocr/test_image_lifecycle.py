"""Owned pixel buffers must not outlive encoding or be closed during encoding."""

import asyncio
import json
import threading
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
    parser = DotsMOCRParser(client, max_pixels=160000)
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


async def test_owned_image_closed_after_cancelled_parse(monkeypatch):
    image = Image.new("RGB", (80, 60))
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    client = MagicMock()
    client.infer = AsyncMock()
    parser = DotsMOCRParser(client)
    original = parser._preprocess_owned

    def preprocess_owned(img):
        started.set()
        assert release.wait(5)
        try:
            return original(img)
        finally:
            finished.set()

    monkeypatch.setattr(parser, "_preprocess_owned", preprocess_owned)
    try:
        task = asyncio.create_task(parser.parse_owned(image))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert image.getpixel((0, 0)) == (0, 0, 0)
        release.set()
        assert await asyncio.to_thread(finished.wait, 5)
        assert_closed(image)
        client.infer.assert_not_awaited()
    finally:
        release.set()
        image.close()


async def test_borrowed_image_remains_usable():
    image = Image.new("RGB", (80, 60), "red")
    client = MagicMock()
    client.infer = AsyncMock(return_value=InferenceResult("[]", "stop", 1, 1, 0.1))
    parser = DotsMOCRParser(client)
    await parser.parse(image)
    assert image.getpixel((0, 0)) == (255, 0, 0)
    assert image.size == (80, 60)
    image.close()


async def test_borrowed_image_safe_after_cancelled_parse(monkeypatch):
    client = MagicMock()
    client.infer = AsyncMock(return_value=InferenceResult("[]", "stop", 1, 1, 0.1))
    parser = DotsMOCRParser(client)
    image = Image.new("RGB", (28, 28))
    started = threading.Event()
    release = threading.Event()
    original = parser._preprocess

    def preprocess(img):
        started.set()
        assert release.wait(5)
        return original(img)

    monkeypatch.setattr(parser, "_preprocess", preprocess)
    try:
        task = asyncio.create_task(parser.parse(image))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert image.getpixel((0, 0)) == (0, 0, 0)
        image.close()
        client.infer.assert_not_awaited()
    finally:
        release.set()
        image.close()
