"""
Image utilities for the vLLM client.

These helpers are model-agnostic: they handle only the mechanical work of
normalising a PIL image and encoding it to a base64 data URL suitable for
the OpenAI-compatible ``image_url`` message field.
"""

from __future__ import annotations

import base64
from io import BytesIO

from PIL import Image


def to_rgb(image: Image.Image) -> Image.Image:
    """
    Normalise a PIL image to RGB.

    RGBA images are composited onto a white background (matching the
    Qwen-VL convention used by dots.ocr / dots.mocr) so that transparent
    regions don't become black. All other modes are converted directly.
    """
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        alpha = image.getchannel("A")
        try:
            background.paste(image, mask=alpha)
        except BaseException:
            background.close()
            raise
        finally:
            alpha.close()
        return background
    return image.convert("RGB")


def encode_to_base64(
    image: Image.Image,
    format: str = "JPEG",
    quality: int = 85,
) -> str:
    """
    Encode a PIL image to a base64 data URL.

    Defaults to JPEG at quality 85 (5-10x smaller than PNG for document
    images), which means faster encoding, less network transfer, and faster
    decoding on the vLLM worker.

    Use ``format="PNG"`` for lossless edge
    cases (e.g. text-heavy screenshots where JPEG artefacts hurt).

    JPEG does not support alpha or palette modes, so the image is
    converted to RGB first via :func:`to_rgb` when JPEG is requested.
    """
    fmt = format.upper()
    converted = None
    try:
        # RGB input needs no extra pixel copy just to write a JPEG.
        if fmt == "JPEG" and image.mode != "RGB":
            converted = to_rgb(image)
        with BytesIO() as buffer:
            if fmt == "JPEG":
                (converted if converted is not None else image).save(
                    buffer, format="JPEG", quality=quality
                )
                mime = "jpeg"
            else:
                image.save(buffer, format=fmt)
                mime = fmt.lower()
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    finally:
        if converted is not None:
            converted.close()
    return f"data:image/{mime};base64,{encoded}"
