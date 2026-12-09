"""
Qwen-VL image resizing utilities.

Shared by all Qwen3-VL-derived models (dots.ocr, dots.mocr, ...). The
``smart_resize`` algorithm constrains both dimensions to multiples of a factor
(28 for Qwen-VL) while keeping the total pixel count within configurable
bounds. Ported from dots.mocr's ``image_utils.py`` (originally from
Qwen2.5-VL).
"""

from __future__ import annotations

import math
from itertools import product

IMAGE_FACTOR = 28
MIN_PIXELS = 3136
MAX_PIXELS = 11289600


def _round_by_factor(number: float, factor: int) -> int:
    """Return the closest integer to *number* divisible by *factor*."""
    return round(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    """Return the smallest integer >= *number* divisible by *factor*."""
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    """Return the largest integer <= *number* divisible by *factor*."""
    return math.floor(number / factor) * factor


def _fit_tight_pixel_budget(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """Find the closest aspect ratio among neighboring factor multiples."""
    scale = math.sqrt(max_pixels / (height * width))
    scaled_height, scaled_width = height * scale, width * scale
    heights = (
        max(factor, _floor_by_factor(scaled_height, factor)),
        _ceil_by_factor(scaled_height, factor),
    )
    widths = (
        max(factor, _floor_by_factor(scaled_width, factor)),
        _ceil_by_factor(scaled_width, factor),
    )
    candidates = (
        (h, w) for h, w in product(heights, widths) if min_pixels <= h * w <= max_pixels
    )
    # Compare ratios on a log scale to penalize widening and narrowing equally.
    aspect = math.log(height / width)
    best = min(
        candidates,
        key=lambda size: abs(math.log(size[0] / size[1]) - aspect),
        default=None,
    )
    if best is None:
        raise ValueError(
            "No nearby image dimensions fit between min_pixels and max_pixels "
            "at this image factor"
        )
    return best


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """
    Rescale dimensions to Qwen-VL factor-28 bounds.

    Both sides become divisible by *factor* and the total pixel count is
    constrained within ``[min_pixels, max_pixels]``. Ported from dots.mocr's
    ``image_utils.py`` (originally from Qwen2.5-VL).

    Returns ``(resized_height, resized_width)``. Raises ``ValueError`` when
    nearby factor-aligned dimensions cannot satisfy the pixel bounds.
    """
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got "
            f"{max(height, width) / min(height, width)}",
        )

    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, _floor_by_factor(height / beta, factor))
        w_bar = max(factor, _floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
        if h_bar * w_bar > max_pixels:  # max_pixels first to control token length
            beta = math.sqrt((h_bar * w_bar) / max_pixels)
            h_bar = max(factor, _floor_by_factor(h_bar / beta, factor))
            w_bar = max(factor, _floor_by_factor(w_bar / beta, factor))

    if h_bar * w_bar > max_pixels:
        raise ValueError(
            "Image aspect ratio cannot fit max_pixels at this image factor"
        )
    if h_bar * w_bar < min_pixels:
        return _fit_tight_pixel_budget(height, width, factor, min_pixels, max_pixels)
    return h_bar, w_bar
