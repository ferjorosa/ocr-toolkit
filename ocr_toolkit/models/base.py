"""Shared interface for asynchronous image parsers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

from PIL import Image

from ocr_toolkit.models.result import ParseResult


class Parser(ABC):
    """Parse page images and manage the resources owned by an integration."""

    @abstractmethod
    async def parse(
        self,
        image: Image.Image,
        *,
        temperature: float = 0.1,
        top_p: float = 1.0,
        max_completion_tokens: int = 32768,
    ) -> ParseResult:
        """Parse a borrowed image, leaving it usable when the call finishes."""
        raise NotImplementedError

    async def parse_owned(
        self,
        image: Image.Image,
        *,
        temperature: float = 0.1,
        top_p: float = 1.0,
        max_completion_tokens: int = 32768,
    ) -> ParseResult:
        """Consume an image and release its pixels on every exit."""
        try:
            return await self.parse(
                image,
                temperature=temperature,
                top_p=top_p,
                max_completion_tokens=max_completion_tokens,
            )
        finally:
            image.close()

    @property
    def pixel_budget(self) -> int | None:
        """Return the model's image pixel limit when the integration defines one."""
        return None

    def configuration(self) -> dict[str, object]:
        """Describe parser behavior for resume checks; integrations extend this."""
        return {"parser": f"{type(self).__module__}.{type(self).__qualname__}"}

    async def aclose(self) -> None:
        """Release owned resources; integrations override this as needed."""
        return None

    async def __aenter__(self) -> Self:
        """Enter the parser's resource scope."""
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Release parser resources when its scope ends."""
        await self.aclose()
