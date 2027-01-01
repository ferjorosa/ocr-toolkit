"""Reusable Kraken segmentation and recognition models for word alignment."""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from ocr_toolkit.alignment.result import BlockAlignment, PageAlignment
from ocr_toolkit.models.result import LayoutBlock

_REPO = "small-models-for-glam/kraken-ppocrv6-medium"
_REVISION = "f7fd70f3fd22b615f41bada4674ac2462f938339"
_SHA256 = "15313b51ace64cbfa81f8f6ef25ad64f04e5a6fb7f7823e67b107527bc081ac9"


class KrakenOutOfMemoryError(RuntimeError):
    """CUDA memory exhaustion during alignment of an individual page."""


@dataclass(frozen=True)
class _RecognizedLine:
    """Kraken's line record and its individual network-to-input scale."""

    record: Any
    net_scale: float | None


def _recognizer_path(hub: Any, cache_dir: Path | None) -> Path:
    """Fetch the pinned recognizer and verify cached and downloaded weights."""
    path = Path(
        hub.hf_hub_download(
            repo_id=_REPO,
            filename="medium.safetensors",
            revision=_REVISION,
            cache_dir=cache_dir,
            token=False,
        )
    )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _SHA256:
            raise ValueError(f"Kraken recognizer checksum mismatch at {path}")
    return path


def _apply_cuda_alignment_workaround(net: Any, torch: Any) -> None:
    """Keep Kraken 7.3's forced alignment tensors on the same device as emissions."""
    # Kraken yields inside Fabric's CUDA context but moves emissions to CPU.
    # Switch devices only while the caller builds the labels and trellis.
    predict = net.predict

    def cpu_records(*args, **kwargs):
        for record in predict(*args, **kwargs):
            with torch.device("cpu"):
                yield record

    net.predict = cpu_records


def has_alignable_text(block: LayoutBlock) -> bool:
    """Skip pictures and blocks without words before requesting a model."""
    return block["category"] != "Picture" and bool(block.get("text", "").strip())


def validate_cuda_memory_limit(
    device: Literal["cpu", "cuda"] | None, limit_mib: int | None
) -> None:
    """Validate an optional per-process PyTorch CUDA allocator budget."""
    if limit_mib is None:
        return
    if device != "cuda":
        raise ValueError("cuda_memory_limit_mib requires the CUDA device")
    if type(limit_mib) is not int or limit_mib < 1:
        raise ValueError("cuda_memory_limit_mib must be a positive integer")


class KrakenAligner:
    """
    Load Kraken's bundled BLLA and the historical PP-OCRv6 Medium recognizer.

    Create one instance per worker and reuse it across images. Optional
    dependencies and model weights are only needed when creating an instance.
    """

    def __init__(
        self,
        *,
        device: Literal["cpu", "cuda"] = "cpu",
        cache_dir: Path | None = None,
        num_threads: int | None = None,
        cuda_memory_limit_mib: int | None = None,
        reuse_recognition: bool = False,
    ) -> None:
        """
        Select a device and load the pinned weights from the Hugging Face cache.

        Thread settings and CUDA allocator limits apply to the current process.
        Set num_threads once, before running any models in that process.
        Set reuse_recognition to align using the first pass's recognition scores.
        """
        if device not in ("cpu", "cuda"):
            raise ValueError(f"Expected 'cpu' or 'cuda', got {device!r}")
        validate_cuda_memory_limit(device, cuda_memory_limit_mib)
        if num_threads is not None and (
            type(num_threads) is not int or num_threads < 1
        ):
            raise ValueError("num_threads must be a positive integer")

        try:
            torch = import_module("torch")
            hub = import_module("huggingface_hub")
            configs = import_module("kraken.configs")
            tasks = import_module("kraken.tasks")
        except ModuleNotFoundError as exc:
            if exc.name not in {"torch", "huggingface_hub", "kraken"}:
                raise
            raise ImportError(
                "KrakenAligner requires the 'kraken' extra. "
                "Run 'uv sync --extra kraken' or install 'ocr-toolkit[kraken]'."
            ) from exc

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but PyTorch cannot access a CUDA device. "
                "Check the driver and PyTorch installation or use device='cpu'."
            )
        self._out_of_memory_error = torch.cuda.OutOfMemoryError
        self._torch = torch
        self._reuse_recognition = reuse_recognition
        if num_threads is not None:
            torch.set_num_threads(num_threads)
            torch.set_num_interop_threads(num_threads)
        if cuda_memory_limit_mib is not None:
            total_memory = torch.cuda.get_device_properties(0).total_memory
            fraction = cuda_memory_limit_mib * 2**20 / total_memory
            if fraction > 1:
                raise ValueError("cuda_memory_limit_mib exceeds CUDA device memory")
            torch.cuda.set_per_process_memory_fraction(fraction, device=0)
        # Kraken delegates placement to Lightning during prediction. Explicitly
        # select CPU as well, since the default accelerator is auto-detected.
        devices = [0] if device == "cuda" else 1
        self._segmentation_config = configs.SegmentationInferenceConfig(
            accelerator=device, device=devices
        )
        self._recognition_config = configs.RecognitionInferenceConfig(
            accelerator=device,
            device=devices,
            num_line_workers=0,
            batch_size=8,
            return_logits=reuse_recognition,
            return_line_image=reuse_recognition,
        )
        self._force_config = configs.RecognitionInferenceConfig(
            accelerator=device, device=devices, num_line_workers=0, batch_size=1
        )

        path = _recognizer_path(hub, cache_dir)
        self._segmenter = tasks.SegmentationTaskModel.load_model()
        self._recognizer = tasks.RecognitionTaskModel.load_model(path)
        net = self._recognizer.net
        self._forced = tasks.ForcedAlignmentTaskModel([net])
        if device == "cuda":
            _apply_cuda_alignment_workaround(net, torch)

    def _segment_crop(self, image: Image.Image, page_height: int) -> Any | None:
        # BLLA normally scales a whole page to a fixed height. Keep the same
        # character scale in a crop instead of enlarging it to a full page.
        model = self._segmenter.seg_models[0]
        original = model.input
        batch, channels, height, width = original
        target = max(64, round(height * image.height / page_height))
        # Kraken truncates the scaled width to an integer. A narrow sliver
        # can become zero pixels wide even though its page box was valid.
        if image.width * target < image.height or image.height < 2:
            return None
        model.input = (batch, channels, target, width)
        try:
            return self._segmenter.predict(image, self._segmentation_config)
        finally:
            model.input = original

    def _recognize_lines(
        self, image: Image.Image, segmentation: Any
    ) -> list[_RecognizedLine]:
        """Retain recognition scores and unpadded line scales for this paragraph."""
        records = self._recognizer.predict(
            image, segmentation, self._recognition_config
        )
        recognized = []
        for record in records:
            scale = None
            if record.logits is not None:
                # Forced alignment uses CPU emissions. Release each retained GPU
                # tensor as soon as the recognition result becomes available.
                record.logits = record.logits.cpu()
                frames = record.logits.shape[-1]
                if record.image is not None and frames:
                    # The pinned model resizes baseline images to a fixed height,
                    # then pads both ends. Kraken trims logits to the actual line
                    # length, even when the batch contains wider lines.
                    height = self._recognizer.net.input[2]
                    width = int(record.image.width * height / record.image.height)
                    scale = (width + 2 * self._recognition_config.padding) / frames
            recognized.append(_RecognizedLine(record, scale))
        return recognized

    def _force_alignment(
        self,
        image: Image.Image,
        segmentation: Any,
        recognized: list[_RecognizedLine],
    ) -> Any:
        """Align supplied text, optionally feeding Kraken the first pass's scores."""
        if not self._reuse_recognition:
            return self._forced.predict(image, segmentation, self._force_config)

        # Kraken 7.3's forced alignment task obtains the scores through net.predict.
        # Supply the selected records instead, preserving its CTC decoding and
        # coordinate handling without changing the model outside this call.
        net = self._recognizer.net
        original_predict = net.predict

        def cached_predict(im: Image.Image, segmentation: Any):
            for result, _ in zip(recognized, segmentation.lines, strict=True):
                if result.net_scale is not None:
                    net.net_scale = result.net_scale
                with self._torch.device("cpu"):
                    yield result.record

        net.predict = cached_predict
        try:
            return self._forced.predict(image, segmentation, self._force_config)
        finally:
            net.predict = original_predict

    def align_block(
        self, image: Image.Image, text: str, *, page_height: int
    ) -> BlockAlignment:
        """Locate original words in one unpadded paragraph, in crop pixels."""
        from ocr_toolkit.alignment.matching import assign_lines, word_boxes

        words = text.split()
        if not words:
            return {}
        if page_height <= 0 or page_height < image.height:
            raise ValueError("Page height must be positive and cover the crop")
        segmentation = self._segment_crop(image, page_height)
        if segmentation is None or not segmentation.lines:
            return {}
        recognized = self._recognize_lines(image, segmentation)
        assignments = assign_lines(
            words, [line.record.prediction for line in recognized]
        )
        lines, positions, selected = [], [], []
        for line, result, indices in zip(
            segmentation.lines, recognized, assignments, strict=True
        ):
            if indices:
                target = " ".join(words[i] for i in indices)
                lines.append(replace(line, text=unicodedata.normalize("NFD", target)))
                positions.append(indices)
                selected.append(result)
        if not lines:
            return {}

        aligned = self._force_alignment(
            image, replace(segmentation, lines=lines), selected
        )
        boxes = {}
        for indices, record in zip(positions, aligned.lines, strict=True):
            boxes.update(word_boxes(words, indices, record))
        return boxes

    def align_page(
        self, image: Image.Image, blocks: list[tuple[int, LayoutBlock]]
    ) -> PageAlignment:
        """Align prefiltered blocks independently, returning original page pixels."""
        page = {}
        for index, block in blocks:
            if not has_alignable_text(block):
                continue
            left, top, right, bottom = map(round, block["bbox"])
            if left >= right or top >= bottom:
                continue
            with image.crop((left, top, right, bottom)) as crop:
                try:
                    boxes = self.align_block(
                        crop, block["text"], page_height=image.height
                    )
                except self._out_of_memory_error as error:
                    raise KrakenOutOfMemoryError(str(error)) from error
            page[index] = {
                i: (x0 + left, y0 + top, x1 + left, y1 + top)
                for i, (x0, y0, x1, y1) in boxes.items()
            }
        return page
