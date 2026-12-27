"""Exercise the optional backend without downloading models or requiring a GPU."""

import hashlib
from types import SimpleNamespace
from typing import Literal, cast
from unittest.mock import Mock

import pytest
from PIL import Image

from ocr_toolkit.alignment import KrakenAligner, kraken


@pytest.fixture
def backend(tmp_path, monkeypatch):
    weights = tmp_path / "medium.safetensors"
    weights.write_bytes(b"recognizer")
    monkeypatch.setattr(kraken, "_SHA256", hashlib.sha256(b"recognizer").hexdigest())
    torch, hub, tasks = Mock(), Mock(), Mock()
    hub.hf_hub_download.return_value = str(weights)
    configs = SimpleNamespace(
        SegmentationInferenceConfig=SimpleNamespace,
        RecognitionInferenceConfig=SimpleNamespace,
    )
    modules = {
        "torch": torch,
        "huggingface_hub": hub,
        "kraken.configs": configs,
        "kraken.tasks": tasks,
    }
    monkeypatch.setattr(kraken, "import_module", modules.__getitem__)
    return torch, hub, tasks, weights


@pytest.mark.parametrize(("device", "devices"), [("cpu", 1), ("cuda", [0])])
def test_load_once_and_reuse_across_images(backend, device, devices):
    torch, hub, tasks, weights = backend
    torch.cuda.is_available.return_value = True
    segmenter = tasks.SegmentationTaskModel.load_model.return_value
    recognizer = tasks.RecognitionTaskModel.load_model.return_value
    recognizer.predict.return_value = [
        SimpleNamespace(prediction="línea 1"),
        SimpleNamespace(prediction="línea 2"),
    ]
    aligner = KrakenAligner(device=device, cache_dir=weights.parent)
    with Image.new("RGB", (100, 80)) as image:
        for _ in range(2):
            assert aligner.recognize(image) == ["línea 1", "línea 2"]
        assert image.getpixel((0, 0)) == (0, 0, 0)
    hub.hf_hub_download.assert_called_once_with(
        repo_id=kraken._REPO,
        filename=weights.name,
        revision=kraken._REVISION,
        cache_dir=weights.parent,
        token=False,
    )
    tasks.SegmentationTaskModel.load_model.assert_called_once_with()
    tasks.RecognitionTaskModel.load_model.assert_called_once_with(weights)
    assert segmenter.predict.call_count == recognizer.predict.call_count == 2
    assert recognizer.predict.call_args.args[1] is segmenter.predict.return_value
    for model in (segmenter, recognizer):
        config = model.predict.call_args.args[-1]
        assert config.accelerator == device
        assert config.device == devices


def test_reject_corrupt_weights_before_loading(backend):
    _, _, tasks, weights = backend
    weights.write_bytes(b"bad download")
    with pytest.raises(ValueError, match="checksum mismatch"):
        KrakenAligner()
    tasks.RecognitionTaskModel.load_model.assert_not_called()


def test_unavailable_cuda_fails_before_download(backend):
    torch, hub, _, _ = backend
    torch.cuda.is_available.return_value = False
    with pytest.raises(RuntimeError, match="CUDA"):
        KrakenAligner(device="cuda")
    hub.hf_hub_download.assert_not_called()


def test_invalid_device_raises_before_loading(monkeypatch):
    imports = Mock()
    monkeypatch.setattr(kraken, "import_module", imports)
    with pytest.raises(ValueError, match="Expected .*cpu"):
        KrakenAligner(device=cast(Literal["cpu", "cuda"], "auto"))
    imports.assert_not_called()


def test_missing_extra_gives_installation_instructions(monkeypatch):
    missing = ModuleNotFoundError(name="kraken")
    monkeypatch.setattr(kraken, "import_module", Mock(side_effect=missing))
    with pytest.raises(ImportError, match="uv sync --extra kraken"):
        KrakenAligner()


def test_unrelated_dependency_error_is_preserved(monkeypatch):
    missing = ModuleNotFoundError(name="some_internal_module")
    monkeypatch.setattr(kraken, "import_module", Mock(side_effect=missing))
    with pytest.raises(ModuleNotFoundError) as error:
        KrakenAligner()
    assert error.value is missing
