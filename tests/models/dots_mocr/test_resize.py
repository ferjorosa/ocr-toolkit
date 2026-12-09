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


def test_narrow_image_cannot_silently_exceed_a_custom_pixel_budget():
    with pytest.raises(ValueError, match="cannot fit max_pixels"):
        smart_resize(200, 1, max_pixels=MIN_PIXELS)


@pytest.mark.parametrize("height,width", [(38, 78), (60, 80), (10, 22)])
def test_tight_pixel_budget_uses_nearby_dimensions_that_meet_minimum(height, width):
    assert smart_resize(height, width, max_pixels=MIN_PIXELS) == (56, 56)


def test_pixel_range_without_a_valid_factor_multiple_raises():
    with pytest.raises(ValueError, match="between min_pixels and max_pixels"):
        smart_resize(38, 78, min_pixels=3000, max_pixels=3100)
