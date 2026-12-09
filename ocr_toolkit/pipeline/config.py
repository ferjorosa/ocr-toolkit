"""Validated batch execution and resume settings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

ResumeMode = Literal["successful", "bounds", "any", "none"]
OversizeMode = Literal["skip", "downscale"]


@dataclass(frozen=True)
class PipelineConfig:
    """Concurrency, generation parameters, and image selection for a batch."""

    infer_concurrency: int = 1
    # Deprecated. Accepted for compatibility with existing callers.
    queue_depth: int = 32
    temperature: float = 0.1
    top_p: float = 1.0
    max_completion_tokens: int = 8192
    resume: ResumeMode = "successful"
    on_oversize: OversizeMode = "skip"

    def __post_init__(self) -> None:
        """Reject invalid execution settings before starting work."""
        for name in ("infer_concurrency", "queue_depth", "max_completion_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be between 0 (exclusive) and 1")
        if self.resume not in ("successful", "bounds", "any", "none"):
            raise ValueError("Unknown resume mode")
        if self.on_oversize not in ("skip", "downscale"):
            raise ValueError("Unknown oversize mode")

    def result_settings(self) -> dict[str, object]:
        """Return generation settings that affect saved page content."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_completion_tokens": self.max_completion_tokens,
        }
