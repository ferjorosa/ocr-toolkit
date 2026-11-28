"""Fallback ownership cleanup for parsers without early image release."""

import asyncio

import pytest
from PIL import Image

from ocr_toolkit.models.base import Parser
from ocr_toolkit.models.result import ParseResult


@pytest.mark.parametrize("failure", [None, RuntimeError, asyncio.CancelledError])
async def test_default_owned_parser_closes_image_on_every_exit(failure):
    class TestParser(Parser):
        async def parse(self, image, **kwargs):
            assert image.getpixel((0, 0)) == (0, 0, 0)
            if failure:
                raise failure()
            return ParseResult(
                cells=[],
                raw_response="[]",
                filtered=False,
                finish_reason="stop",
                page_width=20,
                page_height=30,
            )

    image = Image.new("RGB", (20, 30))
    parser = TestParser()
    if failure:
        with pytest.raises(failure):
            await parser.parse_owned(image)
    else:
        result = await parser.parse_owned(image)
        assert (result.page_width, result.page_height) == (20, 30)
    with pytest.raises(ValueError, match="closed image"):
        image.getpixel((0, 0))
