"""Supported integration selection and model-specific parser defaults."""

from unittest.mock import AsyncMock

import pytest

from ocr_toolkit import create_parser, get_model, supported_models
from ocr_toolkit.inference import VLLMClient
from ocr_toolkit.models.dots_mocr import DotsMOCRParser
from ocr_toolkit.models.dots_mocr.resize import MAX_PIXELS


def test_supported_models_exposes_dots_mocr():
    assert supported_models() == ("dots.mocr",)
    spec = get_model("dots.mocr")
    assert spec.name == "dots.mocr"
    assert spec.default_model == "rednote-hilab/dots.mocr"


async def test_registry_preserves_server_alias_and_parser_defaults():
    client = AsyncMock(spec=VLLMClient)
    client.model = "deployment-alias"
    async with create_parser("dots.mocr", client) as parser:
        assert isinstance(parser, DotsMOCRParser)
        assert parser.max_pixels == MAX_PIXELS
        assert client.model == "deployment-alias"
    client.aclose.assert_not_awaited()


async def test_registry_forwards_model_specific_options_and_ownership():
    client = AsyncMock(spec=VLLMClient)
    async with create_parser(
        "dots.mocr", client, max_pixels=160000, owns_client=True
    ) as parser:
        assert isinstance(parser, DotsMOCRParser)
        assert parser.max_pixels == 160000
    client.aclose.assert_awaited_once()


def test_unknown_model_lists_supported_names():
    with pytest.raises(ValueError, match=r"Unknown model.*Supported models: dots.mocr"):
        create_parser("unknown", AsyncMock(spec=VLLMClient))
