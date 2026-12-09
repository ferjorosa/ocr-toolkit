"""Parser-owned and borrowed resources across errors and cancellation."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from ocr_toolkit.inference import InferenceResult, VLLMClient
from ocr_toolkit.models.dots_mocr import DotsMOCRParser


def make_client():
    client = AsyncMock(spec=VLLMClient)
    client.infer.return_value = InferenceResult("[]", "stop", 1, 1, 0.1)
    return client


async def test_parser_closes_owned_pool_and_borrows_client():
    client = make_client()
    async with DotsMOCRParser(client) as parser:
        with Image.new("RGB", (28, 28)) as image:
            await parser.parse(image)
        pool = parser.encode_executor
    with pytest.raises(RuntimeError, match="shutdown"):
        pool.submit(lambda: None)
    client.aclose.assert_not_awaited()
    await parser.aclose()


async def test_parser_preserves_borrowed_executor():
    client = make_client()
    with ThreadPoolExecutor(max_workers=1) as pool:
        async with DotsMOCRParser(client, encode_executor=pool) as parser:
            with Image.new("RGB", (28, 28)) as image:
                await parser.parse(image)
        assert pool.submit(lambda: 42).result() == 42
    client.aclose.assert_not_awaited()


@pytest.mark.parametrize("failure", [None, "encode", "infer"])
async def test_owned_resources_close_after_success_and_failures(monkeypatch, failure):
    client = make_client()
    if failure == "infer":
        client.infer.side_effect = RuntimeError("failed")
    parser = DotsMOCRParser(client, owns_client=True)
    pool = parser.encode_executor

    def fail(*args):
        raise RuntimeError("failed")

    if failure == "encode":
        monkeypatch.setattr(parser, "_preprocess", fail)
    image = Image.new("RGB", (28, 28))
    try:
        async with parser:
            if failure:
                with pytest.raises(RuntimeError, match="failed"):
                    await parser.parse_owned(image)
            else:
                await parser.parse_owned(image)
        with pytest.raises(ValueError, match="closed image"):
            image.getpixel((0, 0))
        with pytest.raises(RuntimeError, match="shutdown"):
            pool.submit(lambda: None)
        await parser.aclose()
        client.aclose.assert_awaited_once()
    finally:
        image.close()


async def test_parser_closes_owned_client_without_ever_parsing():
    client = make_client()
    parser = DotsMOCRParser(client, owns_client=True)
    await asyncio.gather(parser.aclose(), parser.aclose())
    client.aclose.assert_awaited_once()


async def test_closed_parser_rejects_parsing_and_releases_transferred_image():
    parser = DotsMOCRParser(make_client())
    await parser.aclose()
    with Image.new("RGB", (28, 28)) as borrowed:
        with pytest.raises(RuntimeError, match="closed"):
            await parser.parse(borrowed)
        assert borrowed.getpixel((0, 0)) == (0, 0, 0)
    transferred = Image.new("RGB", (28, 28))
    with pytest.raises(RuntimeError, match="closed"):
        await parser.parse_owned(transferred)
    with pytest.raises(ValueError, match="closed image"):
        transferred.getpixel((0, 0))


async def test_cancellation_drains_owned_encoding_before_cleanup(monkeypatch):
    client = make_client()
    parser = DotsMOCRParser(client, owns_client=True)
    pool = parser.encode_executor
    started = threading.Event()
    release = threading.Event()
    image = Image.new("RGB", (28, 28))
    original = parser._preprocess

    def preprocess(image):
        started.set()
        assert release.wait(5)
        return original(image)

    monkeypatch.setattr(parser, "_preprocess", preprocess)
    task = asyncio.create_task(parser.parse_owned(image))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        closing = asyncio.create_task(parser.aclose())
        await asyncio.sleep(0)
        assert not closing.done()
        with Image.new("RGB", (28, 28)) as incoming:
            with pytest.raises(RuntimeError, match="Parser is closed"):
                await parser.parse(incoming)
        closing.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
        await parser.aclose()
        with pytest.raises(ValueError, match="closed image"):
            image.getpixel((0, 0))
        client.infer.assert_not_awaited()
        client.aclose.assert_awaited_once()
        with pytest.raises(RuntimeError, match="shutdown"):
            pool.submit(lambda: None)
    finally:
        release.set()
        await parser.aclose()
        image.close()


async def test_borrowed_image_safe_after_cancelled_parse(
    monkeypatch,
):
    client = make_client()
    parser = DotsMOCRParser(client)
    image = Image.new("RGB", (28, 28))
    started = threading.Event()
    release = threading.Event()
    original = parser._preprocess

    def preprocess(image):
        started.set()
        assert release.wait(5)
        return original(image)

    monkeypatch.setattr(parser, "_preprocess", preprocess)
    try:
        async with parser:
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
