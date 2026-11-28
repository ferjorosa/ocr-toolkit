"""Load page images into independent RGB pixel buffers."""

from pathlib import Path

from PIL import Image

from ocr_toolkit.inference.image import to_rgb


def probe_pixels(path: Path) -> int | None:
    """Read the pixel count from the header, leaving invalid input for decoding."""
    try:
        with Image.open(path) as image:
            return image.width * image.height
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def render_image(path: Path) -> Image.Image:
    """Decode one image and return caller-owned RGB pixels."""
    with Image.open(path) as image:
        image.load()
        return to_rgb(image)
