"""Validated page results and versioned JSON serialization."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from typing import Any, ClassVar, NotRequired, TypedDict, cast


class LayoutBlock(TypedDict):
    """A layout block with original-image pixel coordinates and optional text."""

    bbox: list[float]
    category: str
    text: NotRequired[str]


def validate_bbox(bbox: object) -> list[float]:
    """Normalize four finite, ordered bounding-box coordinates."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("A bounding box must contain four coordinates")
    coordinates = []
    for coordinate in bbox:
        if isinstance(coordinate, bool) or not isinstance(
            coordinate, (int, float, str)
        ):
            raise ValueError("Bounding-box coordinates must be numeric")
        try:
            number = float(coordinate)
        except (ValueError, OverflowError) as exc:
            raise ValueError("Bounding-box coordinates must be finite numbers") from exc
        if not math.isfinite(number):
            raise ValueError("Bounding-box coordinates must be finite numbers")
        coordinates.append(coordinate if isinstance(coordinate, int) else number)
    if coordinates[0] > coordinates[2] or coordinates[1] > coordinates[3]:
        raise ValueError("Bounding-box coordinates must be ordered")
    return coordinates


def validate_block_content(value: object) -> dict[str, Any]:
    """Validate a layout block's structure, category, and optional text."""
    if not isinstance(value, dict):
        raise ValueError("Each layout block must be an object")
    if not isinstance(value.get("category"), str) or not value["category"].strip():
        raise ValueError("A layout block must have a nonempty category")
    if "text" in value and not isinstance(value["text"], str):
        raise ValueError("Layout block text must be a string")
    return value.copy()


def validate_block(value: object) -> LayoutBlock:
    """Validate a block and normalize its coordinates into JSON numbers."""
    block = validate_block_content(value)
    block["bbox"] = validate_bbox(block.get("bbox"))
    return cast(LayoutBlock, block)


@dataclass(frozen=True)
class ParseResult:
    """
    A page's layout, original dimensions, model provenance, and inference usage.

    ``filtered`` indicates an unusable response whose ``cells`` are ``None``.
    An empty list represents a successfully parsed page without layout blocks.
    ``finish_reason`` preserves truncation and other server stop reasons.
    ``error`` describes parsing failures while ``raw_response`` retains evidence.
    Legacy files can have an unknown ``model_id``.
    """

    cells: list[LayoutBlock] | None
    raw_response: str
    filtered: bool
    finish_reason: str
    page_width: int
    page_height: int
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    model_id: str | None = None
    error: str | None = None

    SCHEMA_VERSION: ClassVar[int] = 1

    def __post_init__(self) -> None:
        """Validate page fields and copy normalized blocks."""
        for name in ("page_width", "page_height"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("total_prompt_tokens", "total_completion_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(self.raw_response, str):
            raise ValueError("raw_response must be a string")
        if not isinstance(self.finish_reason, str) or not self.finish_reason:
            raise ValueError("finish_reason must be a nonempty string")
        if type(self.filtered) is not bool or self.filtered != (self.cells is None):
            raise ValueError("filtered must be true exactly when cells is null")
        if self.model_id is not None and (
            not isinstance(self.model_id, str) or not self.model_id.strip()
        ):
            raise ValueError("model_id must be a nonempty string or null")
        if self.error is not None and not isinstance(self.error, str):
            raise ValueError("error must be a string or null")
        if self.cells is not None:
            if not isinstance(self.cells, list):
                raise ValueError("cells must be an array or null")
            object.__setattr__(
                self, "cells", [validate_block(cell) for cell in self.cells]
            )

    def to_dict(self) -> dict[str, Any]:
        """Return an independent, versioned JSON-compatible page payload."""
        return {"schema_version": self.SCHEMA_VERSION, **asdict(self)}

    def to_json(self) -> str:
        """Serialize the page as UTF-8-compatible JSON text."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=2)

    @classmethod
    def from_dict(cls, payload: object) -> ParseResult:
        """Load version 1 or legacy unversioned page JSON, allowing extra metadata."""
        if not isinstance(payload, dict):
            raise ValueError("A page result must be an object")
        version = payload.get("schema_version", 0)
        if type(version) is not int or version not in (0, cls.SCHEMA_VERSION):
            raise ValueError(f"Unsupported page schema version: {version!r}")
        kwargs: dict[str, Any] = {
            field.name: payload[field.name]
            for field in fields(cls)
            if field.name in payload
        }
        try:
            return cls(**kwargs)
        except TypeError as exc:
            raise ValueError(f"Invalid page result: {exc}") from exc

    @classmethod
    def from_json(cls, text: str) -> ParseResult:
        """Deserialize and validate a saved page result."""
        return cls.from_dict(json.loads(text))
