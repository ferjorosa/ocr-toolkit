"""Tests for the Qwen-VL smart_resize algorithm."""

import pytest

from ocr_toolkit.models.dots_mocr.resize import (
    IMAGE_FACTOR,
    MAX_PIXELS,
    MIN_PIXELS,
    smart_resize,
)


def test_smart_resize_divisible_by_factor():
    """Both output dimensions must be divisible by the factor (28)."""
    h, w = smart_resize(1000, 800)
    assert h % IMAGE_FACTOR == 0
    assert w % IMAGE_FACTOR == 0


def test_smart_resize_small_image_upscaled():
    """Tiny images should be upscaled to at least min_pixels."""
    h, w = smart_resize(10, 10)
    assert h * w >= MIN_PIXELS
    assert h % IMAGE_FACTOR == 0
    assert w % IMAGE_FACTOR == 0


def test_smart_resize_large_image_downscaled():
    """Huge images should be downscaled to at most max_pixels."""
    h, w = smart_resize(10000, 10000)
    assert h * w <= MAX_PIXELS
    assert h % IMAGE_FACTOR == 0
    assert w % IMAGE_FACTOR == 0


def test_smart_resize_aspect_ratio_preserved():
    """The output aspect ratio should be close to the input's."""
    h, w = smart_resize(2000, 1000)
    original_ratio = 2000 / 1000
    resized_ratio = h / w
    assert abs(resized_ratio - original_ratio) < 0.1


def test_smart_resize_extreme_aspect_ratio_raises():
    with pytest.raises(ValueError, match="aspect ratio"):
        smart_resize(1, 5000)


def test_smart_resize_exact_factor_multiple():
    """Dimensions already divisible by factor and within range stay the same."""
    h, w = smart_resize(56, 84)  # both divisible by 28, within pixel range
    assert h == 56
    assert w == 84
