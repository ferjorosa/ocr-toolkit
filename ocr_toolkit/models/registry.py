"""Supported model integrations and parser construction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ocr_toolkit.inference.client import VLLMClient
from ocr_toolkit.models.base import Parser
from ocr_toolkit.models.dots_mocr.parser import DotsMOCRParser


@dataclass(frozen=True)
class ModelSpec:
    """A model integration, default server model name, and parser factory."""

    name: str
    default_model: str
    parser_factory: Callable[..., Parser]


_MODELS = {
    "dots.mocr": ModelSpec(
        name="dots.mocr",
        default_model="rednote-hilab/dots.mocr",
        parser_factory=DotsMOCRParser,
    ),
}


def supported_models() -> tuple[str, ...]:
    """Return the supported integration names in deterministic order."""
    return tuple(sorted(_MODELS))


def get_model(name: str) -> ModelSpec:
    """Look up an integration, reporting supported names on failure."""
    try:
        return _MODELS[name]
    except KeyError:
        supported = ", ".join(supported_models())
        raise ValueError(
            f"Unknown model {name!r}. Supported models: {supported}"
        ) from None


def create_parser(name: str, client: VLLMClient, **options: Any) -> Parser:
    """
    Construct a parser using an independently configured inference client.

    The caller owns the supplied client. Pass ``owns_client=True`` to transfer
    its ownership to the parser. Model-specific options use the parser's defaults.
    """
    return get_model(name).parser_factory(client, **options)
