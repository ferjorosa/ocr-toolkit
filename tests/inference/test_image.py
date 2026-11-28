"""Tests for image encoding utilities."""

import base64

from PIL import Image

from ocr_toolkit.inference.image import encode_to_base64, to_rgb

# --- to_rgb -----------------------------------------------------------------


def test_to_rgb_rgb_passthrough():
    img = Image.new("RGB", (10, 10), (255, 0, 0))
    result = to_rgb(img)
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (255, 0, 0)


def test_to_rgb_rgba_composites_on_white():
    # Fully transparent red — should become white, not black.
    img = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
    result = to_rgb(img)
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (255, 255, 255)


def test_to_rgb_grayscale_converts():
    img = Image.new("L", (10, 10), 128)
    result = to_rgb(img)
    assert result.mode == "RGB"


# --- encode_to_base64 -------------------------------------------------------


def test_encode_jpeg_valid_base64():
    img = Image.new("RGB", (10, 10), (0, 0, 255))
    result = encode_to_base64(img)
    assert result.startswith("data:image/jpeg;base64,")
    _, b64 = result.split(",", 1)
    decoded = base64.b64decode(b64)
    # JPEG magic bytes.
    assert decoded[:2] == b"\xff\xd8"


def test_encode_png_valid_base64():
    img = Image.new("RGB", (10, 10), (0, 0, 255))
    result = encode_to_base64(img, format="PNG")
    assert result.startswith("data:image/png;base64,")
    _, b64 = result.split(",", 1)
    decoded = base64.b64decode(b64)
    # PNG magic bytes.
    assert decoded[:8] == b"\x89PNG\r\n\x1a\n"


def test_encode_rgba_to_jpeg():
    """RGBA images should be composited onto white before JPEG encoding."""
    img = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
    result = encode_to_base64(img, format="JPEG")
    assert result.startswith("data:image/jpeg;base64,")


def test_encode_rgb_does_not_copy_or_close_caller_pixels(monkeypatch):
    from ocr_toolkit.inference import image as module

    def unexpected_copy(image):
        raise AssertionError("RGB JPEG encoding should not convert pixels")

    monkeypatch.setattr(module, "to_rgb", unexpected_copy)
    with Image.new("RGB", (10, 10), "red") as image:
        assert encode_to_base64(image).startswith("data:image/jpeg;base64,")
        assert image.getpixel((0, 0)) == (255, 0, 0)
