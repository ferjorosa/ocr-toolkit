"""Reusable Kraken segmentation and recognition models for word alignment."""

from __future__ import annotations

import hashlib
from importlib import import_module
from pathlib import Path
from typing import Literal

from PIL import Image

_REPO = "small-models-for-glam/kraken-ppocrv6-medium"
_REVISION = "f7fd70f3fd22b615f41bada4674ac2462f938339"
_SHA256 = "15313b51ace64cbfa81f8f6ef25ad64f04e5a6fb7f7823e67b107527bc081ac9"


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
    ) -> None:
        """Select a device and load the pinned weights from the Hugging Face cache."""
        if device not in ("cpu", "cuda"):
            raise ValueError(f"Expected 'cpu' or 'cuda', got {device!r}")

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
        # Kraken delegates placement to Lightning during prediction. Explicitly
        # select CPU as well, since the default accelerator is auto-detected.
        devices = [0] if device == "cuda" else 1
        self._segmentation_config = configs.SegmentationInferenceConfig(
            accelerator=device, device=devices
        )
        self._recognition_config = configs.RecognitionInferenceConfig(
            accelerator=device, device=devices, num_line_workers=0, batch_size=8
        )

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
        self._segmenter = tasks.SegmentationTaskModel.load_model()
        self._recognizer = tasks.RecognitionTaskModel.load_model(path)

    def recognize(self, image: Image.Image) -> list[str]:
        """Return raw Kraken readings in detected line order, borrowing the image."""
        segmentation = self._segmenter.predict(image, self._segmentation_config)
        records = self._recognizer.predict(
            image, segmentation, self._recognition_config
        )
        return [record.prediction for record in records]
