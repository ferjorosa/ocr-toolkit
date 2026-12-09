"""
Model parser for dots.mocr via vLLM.

Uses the dots.mocr ``prompt_layout_all_en`` prompt for full layout and text.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from ocr_toolkit.inference.client import InferenceResult, VLLMClient
from ocr_toolkit.inference.image import encode_to_base64
from ocr_toolkit.models.base import Parser
from ocr_toolkit.models.dots_mocr.json_extract import extract_json
from ocr_toolkit.models.dots_mocr.resize import (
    IMAGE_FACTOR,
    MAX_PIXELS,
    MIN_PIXELS,
    smart_resize,
)
from ocr_toolkit.models.result import LayoutBlock, ParseResult, validate_block

logger = logging.getLogger(__name__)

# --- Prompt ----------------------------------------------------------------

PROMPT_LAYOUT_ALL = """\
Please output the layout information from the PDF image, including each layout \
element's bbox, its category, and the corresponding text content within the bbox.

1. Bbox format: [x1, y1, x2, y2]

2. Layout Categories: The possible categories are ['Caption', 'Footnote', \
'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', \
'Section-header', 'Table', 'Text', 'Title'].

3. Text Extraction & Formatting Rules:
    - Picture: For the 'Picture' category, the text field should be omitted.
    - Formula: Format its text as LaTeX.
    - Table: Format its text as HTML.
    - All Others (Text, Title, etc.): Format their text as Markdown.

4. Constraints:
    - The output text must be the original text from the image, with no \
translation.
    - All layout elements must be sorted according to human reading order.

5. Final Output: Return a single JSON array of layout element objects. \
Use [] when the page contains no layout elements.
"""

# Prefix required by vLLM v1 so it doesn't insert a stray newline before the
# prompt text.
_IMG_PREFIX = "<|img|><|imgpad|><|endofimg|>"


# --- Parser ---------------------------------------------------------------


class DotsMOCRParser(Parser):
    """
    Parser for the dots.mocr vision-language model via vLLM.

    The parser owns image preprocessing (``smart_resize`` to Qwen-VL
    factor-28 dimensions, then base64 encode), delegates inference to the
    async :class:`VLLMClient`, and post-processes the response into
    structured layout cells with bboxes in the original image's coordinate
    space.

    Preprocessing runs in a dedicated encoding executor while inference runs
    asynchronously. The parser can own an executor or borrow one supplied by
    its caller.

    Parameters
    ----------
    client:
        A persistent :class:`VLLMClient` instance.  Reused across every
        :meth:`parse` call.
    min_pixels:
        Minimum pixel count for ``smart_resize``.  Images smaller than this
        are upscaled so the model can read fine detail.
    max_pixels:
        Maximum pixel count for ``smart_resize``.  Caps the token count (and
        therefore latency / memory) for very large inputs.
    image_factor:
        Dimension divisibility factor (28 for Qwen-VL architectures).
    image_format / image_quality:
        Encoding used when base64-encoding the resized image for the client.
        JPEG/85 by default.  Use ``image_format="PNG"`` for lossless edge cases.
    encode_executor:
        Thread pool for CPU-bound preprocessing.  If ``None``, a default
        pool sized to the CPU count is created lazily on first use (fine for
        standalone use); it is drained by ``aclose``. A supplied pool remains
        owned by the caller.
    owns_client:
        Transfer ownership of the supplied client to this parser when True.
    """

    def __init__(  # noqa: D107
        self,
        client: VLLMClient,
        min_pixels: int = MIN_PIXELS,
        max_pixels: int = MAX_PIXELS,
        image_factor: int = IMAGE_FACTOR,
        image_format: str = "JPEG",
        image_quality: int = 85,
        encode_executor: ThreadPoolExecutor | None = None,
        *,
        owns_client: bool = False,
    ):
        if image_factor <= 0 or min_pixels < image_factor**2 or max_pixels < min_pixels:
            raise ValueError(
                "Require a positive image factor and factor² <= min <= max"
            )
        if not 1 <= image_quality <= 100:
            raise ValueError("image_quality must be between 1 and 100")
        self._client = client
        self._owns_client = owns_client
        self._owns_encode_executor = encode_executor is None
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.image_factor = image_factor
        self.image_format = image_format
        self.image_quality = image_quality
        self._encode_executor = encode_executor

    @property
    def encode_executor(self) -> ThreadPoolExecutor:
        """The CPU-bound preprocessing pool, created lazily if unset."""
        if self._closed:
            raise RuntimeError("Parser is closed")
        if self._encode_executor is None:
            import os

            self._encode_executor = ThreadPoolExecutor(
                max_workers=max(1, os.cpu_count() or 4),
                thread_name_prefix="ocr-encode",
            )
        return self._encode_executor

    @property
    def pixel_budget(self) -> int:
        """Return the configured dots.mocr preprocessing budget."""
        return self.max_pixels

    def configuration(self) -> dict[str, object]:
        """Capture model preparation, prompting, and inference settings for resume."""
        return {
            **super().configuration(),
            "model_id": "dots.mocr",
            "inference": self._client.configuration(),
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
            "image_factor": self.image_factor,
            "image_format": self.image_format,
            "image_quality": self.image_quality,
            "prompt_sha256": hashlib.sha256(
                (_IMG_PREFIX + PROMPT_LAYOUT_ALL).encode("utf-8")
            ).hexdigest(),
        }

    async def aclose(self) -> None:
        """Drain owned resources once, including when a close waiter is cancelled."""
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close_resources())
        try:
            await asyncio.shield(self._close_task)
        except asyncio.CancelledError:
            await self._close_task
            raise

    async def _close_resources(self) -> None:
        try:
            if self._owns_encode_executor and self._encode_executor is not None:
                await asyncio.to_thread(self._encode_executor.shutdown, wait=True)
        finally:
            if self._owns_client:
                await self._client.aclose()

    async def parse(
        self,
        image: Image.Image,
        *,
        temperature: float = 0.1,
        top_p: float = 1.0,
        max_completion_tokens: int = 32768,
        close_image: bool = False,
    ) -> ParseResult:
        """
        Parse a single image and return structured layout cells.

        Preprocessing (``smart_resize`` + resize + base64) runs on the
        encode executor so the GIL-holding encode doesn't block the loop;
        inference is :func:`await`ed on the event loop.

        Parameters
        ----------
        image:
            The PIL image to parse.
        close_image:
            Transfer ownership and release pixels after preprocessing, including
            on failure. Defaults to False for callers that reuse the image.
        temperature, top_p, max_completion_tokens:
            Sampling parameters forwarded to :meth:`VLLMClient.infer`.

        Returns:
        -------
        ParseResult
            Cells with bboxes in original-image pixel coordinates, or the raw
            response when parsing fails (``filtered=True``).
        """
        if self._closed:
            if close_image:
                image.close()
            raise RuntimeError("Parser is closed")
        loop = asyncio.get_running_loop()
        original_size = image.size

        # --- preprocess: smart_resize + resize + base64 (on the encode pool) -
        try:
            preprocessing = loop.run_in_executor(
                self.encode_executor,
                self._preprocess_owned if close_image else self._preprocess,
                image,
            )
        except BaseException:
            if close_image:
                image.close()
            raise
        # Encoding owns transferred images until its thread has finished.
        try:
            payload, input_w, input_h = await asyncio.shield(preprocessing)
        except asyncio.CancelledError:
            if close_image:
                preprocessing.add_done_callback(_consume_preprocessing_error)
            else:
                # Borrowers may release their image as soon as this call returns.
                try:
                    await preprocessing
                except Exception:
                    pass
            raise

        # --- inference (on the event loop) ----------------------------------
        prompt = f"{_IMG_PREFIX}{PROMPT_LAYOUT_ALL}"
        result = await self._client.infer(
            payload,
            prompt,
            temperature=temperature,
            top_p=top_p,
            max_completion_tokens=max_completion_tokens,
        )

        # --- post-process: extract JSON + rescale bboxes --------------------
        return self._postprocess(result, original_size, input_w, input_h)

    async def parse_owned(
        self,
        image: Image.Image,
        *,
        temperature: float = 0.1,
        top_p: float = 1.0,
        max_completion_tokens: int = 32768,
    ) -> ParseResult:
        """Consume a batch image, releasing its pixels before the HTTP request."""
        return await self.parse(
            image,
            temperature=temperature,
            top_p=top_p,
            max_completion_tokens=max_completion_tokens,
            close_image=True,
        )

    def _preprocess_owned(self, image: Image.Image) -> tuple[str, int, int]:
        try:
            return self._preprocess(image)
        finally:
            image.close()

    def _preprocess(self, image: Image.Image) -> tuple[str, int, int]:
        """
        CPU-bound preprocessing (runs on the encode executor).

        Returns the base64 data-URL payload and the model-input dimensions
        ``(input_w, input_h)`` used, so the caller can rescale bboxes back.
        """
        original_w, original_h = image.size
        if original_w * original_h > self.max_pixels:
            logger.warning(
                "downscaling %dx%d (%.2f MP) to fit max_pixels %.2f MP",
                original_w,
                original_h,
                original_w * original_h / 1e6,
                self.max_pixels / 1e6,
            )
        input_h, input_w = smart_resize(
            original_h,
            original_w,
            factor=self.image_factor,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        resized = image.resize((input_w, input_h))
        logger.debug(
            "smart_resize: %dx%d -> %dx%d",
            original_w,
            original_h,
            input_w,
            input_h,
        )
        try:
            payload = encode_to_base64(
                resized, format=self.image_format, quality=self.image_quality
            )
        finally:
            resized.close()
        return payload, input_w, input_h

    def _postprocess(
        self,
        result: InferenceResult,
        original_size: tuple[int, int],
        input_w: int,
        input_h: int,
    ) -> ParseResult:
        """Validate model blocks and map their coordinates to the original image."""
        cells = None
        error = None
        if result.finish_reason == "repetition":
            error = "Model response stopped because of repetition"
        else:
            extracted = extract_json(result.text)
            if extracted is None:
                error = "Model response does not contain a complete JSON array"
            else:
                try:
                    cells = self._rescale_bboxes(
                        extracted, *original_size, input_w, input_h
                    )
                except (ValueError, OverflowError) as exc:
                    error = str(exc)
        if error is not None:
            logger.warning("unusable model output: %s", error)
        return ParseResult(
            cells=cells,
            raw_response=result.text,
            filtered=cells is None,
            finish_reason=result.finish_reason,
            page_width=original_size[0],
            page_height=original_size[1],
            total_prompt_tokens=result.prompt_tokens,
            total_completion_tokens=result.completion_tokens,
            model_id="dots.mocr",
            error=error,
        )

    def _rescale_bboxes(
        self,
        cells: list[object],
        original_w: int,
        original_h: int,
        input_w: int,
        input_h: int,
    ) -> list[LayoutBlock]:
        """Validate blocks and rescale their boxes into original-image pixels."""
        rescaled = []
        for value in cells:
            block = validate_block(value)
            x0, y0, x1, y1 = block["bbox"]
            block["bbox"] = [
                int(x0 * original_w / input_w),
                int(y0 * original_h / input_h),
                int(x1 * original_w / input_w),
                int(y1 * original_h / input_h),
            ]
            rescaled.append(block)
        return rescaled


def _consume_preprocessing_error(future: asyncio.Future) -> None:
    """Retrieve an abandoned encoding job's exception after cancellation."""
    if not future.cancelled():
        future.exception()
