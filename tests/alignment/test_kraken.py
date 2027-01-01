"""Exercise the optional backend without downloading models or requiring a GPU."""

import hashlib
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import Mock

import pytest
from PIL import Image

from ocr_toolkit.alignment import KrakenAligner, kraken
from ocr_toolkit.models.result import LayoutBlock


class _CudaOOM(RuntimeError):
    pass


@pytest.fixture
def backend(tmp_path, monkeypatch):
    weights = tmp_path / "medium.safetensors"
    weights.write_bytes(b"recognizer")
    monkeypatch.setattr(kraken, "_SHA256", hashlib.sha256(b"recognizer").hexdigest())
    torch, hub, tasks = Mock(), Mock(), Mock()
    torch.cuda.OutOfMemoryError = _CudaOOM
    torch.device.return_value = nullcontext()
    hub.hf_hub_download.return_value = str(weights)
    configs = SimpleNamespace(
        SegmentationInferenceConfig=SimpleNamespace,
        RecognitionInferenceConfig=partial(SimpleNamespace, padding=16),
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
    segmenter.seg_models = [SimpleNamespace(input=(1, 1, 1800, 0))]
    segmenter.predict.return_value = Segmentation([Line()])
    recognizer = tasks.RecognitionTaskModel.load_model.return_value
    recognizer.predict.return_value = [Record("linea")]
    forced = tasks.ForcedAlignmentTaskModel.return_value
    forced.predict.return_value = SimpleNamespace(lines=[Record("línea")])
    aligner = KrakenAligner(device=device, cache_dir=weights.parent)
    with Image.new("RGB", (100, 80)) as image:
        for _ in range(2):
            assert aligner.align_block(image, "línea", page_height=80) == {
                0: (0, 1, 5, 9)
            }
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
    tasks.ForcedAlignmentTaskModel.assert_called_once_with([recognizer.net])
    assert recognizer.predict.call_args.args[1] is segmenter.predict.return_value
    for model in (segmenter, recognizer, forced):
        assert model.predict.call_count == 2
        config = model.predict.call_args.args[-1]
        assert config.accelerator == device
        assert config.device == devices
    config = recognizer.predict.call_args.args[-1]
    assert not config.return_logits and not config.return_line_image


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


def test_configure_worker_resources_before_loading(backend):
    torch, hub, tasks, _ = backend
    torch.cuda.is_available.return_value = True
    torch.cuda.get_device_properties.return_value.total_memory = 32 * 2**30
    KrakenAligner(device="cuda", num_threads=1, cuda_memory_limit_mib=2048)
    torch.set_num_threads.assert_called_once_with(1)
    torch.set_num_interop_threads.assert_called_once_with(1)
    torch.cuda.set_per_process_memory_fraction.assert_called_once_with(0.0625, device=0)
    tasks.SegmentationTaskModel.load_model.assert_called_once_with()
    hub.hf_hub_download.assert_called_once()


def test_cuda_memory_limit_rejects_larger_than_device(backend):
    torch, hub, _, _ = backend
    torch.cuda.is_available.return_value = True
    torch.cuda.get_device_properties.return_value.total_memory = 2**30
    with pytest.raises(ValueError, match="exceeds CUDA device memory"):
        KrakenAligner(device="cuda", cuda_memory_limit_mib=2048)
    hub.hf_hub_download.assert_not_called()
    torch.cuda.set_per_process_memory_fraction.assert_not_called()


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


@dataclass
class Line:
    """Minimal immutable-by-convention input baseline."""

    text: str | None = None


@dataclass
class Segmentation:
    """Detections before or after assigning the source words."""

    lines: list[Line]


@dataclass
class Record:
    """Use the slice offsets as coordinates to test character-to-word mapping."""

    prediction: str
    logits: Any | None = None
    image: Image.Image | None = None

    def __getitem__(self, span):
        """Return text, polygon and confidence as Kraken does."""
        return self.prediction[span], [(span.start, 1), (span.stop, 9)], 1.0


def test_recognize_lines_retains_cpu_logits_and_individual_scales(backend):
    _, _, tasks, _ = backend
    aligner = KrakenAligner(reuse_recognition=True)
    recognizer = tasks.RecognitionTaskModel.load_model.return_value
    recognizer.net.input = (1, 3, 96, 0)
    first_scores, second_scores = Mock(), Mock()
    first_scores.cpu.return_value = SimpleNamespace(shape=(20, 85))
    second_scores.cpu.return_value = SimpleNamespace(shape=(20, 52))
    with (
        Image.new("RGB", (203, 35)) as first,
        Image.new("RGB", (98, 31)) as second,
        Image.new("RGB", (300, 100)) as paragraph,
    ):
        records = [
            Record("first", first_scores, first),
            Record(""),
            Record("second", second_scores, second),
        ]
        recognizer.predict.return_value = iter(records)
        recognized = aligner._recognize_lines(
            paragraph, Segmentation([Line(), Line(), Line()])
        )
        assert [line.record for line in recognized] == records
        assert recognized[0].record.image is first
        assert recognized[2].record.image is second
        assert recognized[0].net_scale == (556 + 32) / 85
        assert recognized[1].net_scale is None
        assert recognized[2].net_scale == (303 + 32) / 52
        assert recognized[0].record.logits is first_scores.cpu.return_value
        assert recognized[2].record.logits is second_scores.cpu.return_value
    first_scores.cpu.assert_called_once_with()
    second_scores.cpu.assert_called_once_with()
    config = recognizer.predict.call_args.args[-1]
    assert config.return_logits and config.return_line_image


def test_reuse_feeds_only_selected_records_to_forced_alignment(backend):
    torch, _, tasks, _ = backend
    torch.cuda.is_available.return_value = True
    recognizer = tasks.RecognitionTaskModel.load_model.return_value
    network_predict = Mock(side_effect=AssertionError("Redundant recognition"))
    recognizer.net = SimpleNamespace(predict=network_predict, input=(1, 3, 96, 0))
    segmenter = tasks.SegmentationTaskModel.load_model.return_value
    segmenter.seg_models = [SimpleNamespace(input=(1, 1, 1800, 0))]
    segmenter.predict.return_value = Segmentation([Line(), Line(), Line()])
    aligner = KrakenAligner(device="cuda", reuse_recognition=True)
    original_predict = recognizer.net.predict
    seen = []

    def force(im, segmentation, config):
        aligned = []
        for line, record in zip(
            segmentation.lines,
            recognizer.net.predict(im=im, segmentation=segmentation),
            strict=True,
        ):
            seen.append((record, recognizer.net.net_scale, line.text))
            aligned.append(Record(line.text))
        return SimpleNamespace(lines=aligned)

    forced = tasks.ForcedAlignmentTaskModel.return_value
    forced.predict.side_effect = force
    with (
        Image.new("RGB", (203, 35)) as first,
        Image.new("RGB", (98, 31)) as second,
        Image.new("RGB", (300, 100)) as paragraph,
    ):
        scores1, scores2 = Mock(), Mock()
        scores1.cpu.return_value = SimpleNamespace(shape=(20, 85))
        scores2.cpu.return_value = SimpleNamespace(shape=(20, 52))
        records = [
            Record("first", scores1, first),
            Record(""),
            Record("last", scores2, second),
        ]
        recognizer.predict.return_value = iter(records)
        assert aligner.align_block(paragraph, "first last", page_height=100) == {
            0: (0, 1, 5, 9),
            1: (0, 1, 4, 9),
        }

    assert seen == [
        (records[0], (556 + 32) / 85, "first"),
        (records[2], (303 + 32) / 52, "last"),
    ]
    assert recognizer.net.predict is original_predict
    network_predict.assert_not_called()
    recognizer.predict.assert_called_once()
    forced.predict.assert_called_once()


def test_reuse_restores_recognizer_on_alignment_failure(backend):
    _, _, tasks, _ = backend
    aligner = KrakenAligner(reuse_recognition=True)
    net = tasks.RecognitionTaskModel.load_model.return_value.net
    original_predict = net.predict
    tasks.ForcedAlignmentTaskModel.return_value.predict.side_effect = _CudaOOM("OOM")
    with Image.new("RGB", (20, 20)) as image:
        with pytest.raises(_CudaOOM):
            aligner._force_alignment(image, Segmentation([]), [])
    assert net.predict is original_predict


def test_align_block_forces_original_words_and_retains_positions(backend):
    _, _, tasks, _ = backend
    aligner = KrakenAligner()
    segmenter = tasks.SegmentationTaskModel.load_model.return_value
    net = SimpleNamespace(input=(1, 1, 1800, 0))
    segmenter.seg_models = [net]
    original = Segmentation([Line(), Line(), Line()])

    def segment(image, config):
        assert net.input == (1, 1, 180, 0)
        return original

    segmenter.predict.side_effect = segment
    recognizer = tasks.RecognitionTaskModel.load_model.return_value
    recognizer.predict.return_value = [Record("cafe mal"), Record(""), Record("mal")]
    force = tasks.ForcedAlignmentTaskModel.return_value
    force.predict.return_value = SimpleNamespace(lines=[Record(""), Record("mar")])
    with Image.new("RGB", (200, 80)) as crop:
        boxes = aligner.align_block(crop, "Café mar  mar", page_height=800)
        assert crop.getpixel((0, 0)) == (0, 0, 0)
    assert boxes == {2: (0, 1, 3, 9)}
    assert net.input == (1, 1, 1800, 0)
    assert all(line.text is None for line in original.lines)
    forced = force.predict.call_args.args[1]
    assert [line.text for line in forced.lines] == ["Cafe\u0301 mar", "mar"]


def test_empty_crop_predictions_skip_forced_alignment(backend):
    _, _, tasks, _ = backend
    aligner = KrakenAligner()
    segmenter = tasks.SegmentationTaskModel.load_model.return_value
    segmenter.seg_models = [SimpleNamespace(input=(1, 1, 1800, 0))]
    segmenter.predict.return_value = Segmentation([])
    with Image.new("RGB", (100, 50)) as crop:
        assert aligner.align_block(crop, " ", page_height=100) == {}
        segmenter.predict.assert_not_called()
        assert aligner.align_block(crop, "word", page_height=100) == {}
    tasks.ForcedAlignmentTaskModel.return_value.predict.assert_not_called()


def test_narrow_crop_that_would_resize_to_zero_uses_fallback(backend):
    _, _, tasks, _ = backend
    aligner = KrakenAligner()
    segmenter = tasks.SegmentationTaskModel.load_model.return_value
    segmenter.seg_models = [SimpleNamespace(input=(1, 1, 1800, 0))]
    with Image.new("RGB", (1, 70)) as crop:
        assert aligner.align_block(crop, "note", page_height=2000) == {}
        with pytest.raises(ValueError, match="Page height"):
            aligner.align_block(crop, "note", page_height=0)
    segmenter.predict.assert_not_called()


def test_page_uses_independent_tight_crops_and_original_ids(backend, monkeypatch):
    aligner = KrakenAligner()
    seen = []

    def align(crop, text, *, page_height):
        seen.append((crop.size, crop.getpixel((0, 0)), text, page_height))
        return {0: (1, 2, 4, 5)}

    monkeypatch.setattr(aligner, "align_block", align)
    with Image.new("L", (100, 80)) as page:
        page.putpixel((7, 9), 15)
        blocks: list[tuple[int, LayoutBlock]] = [
            (2, {"category": "Text", "bbox": [7, 9, 25, 30], "text": "a"}),
            (3, {"category": "Picture", "bbox": [1, 1, 9, 9], "text": "ignored"}),
            (4, {"category": "Text", "bbox": [1, 1, 9, 9], "text": "  "}),
            (6, {"category": "Text", "bbox": [0, 0, 100, 80], "text": "a"}),
        ]
        assert aligner.align_page(page, blocks) == {
            2: {0: (8, 11, 11, 14)},
            6: {0: (1, 2, 4, 5)},
        }
        assert page.getpixel((7, 9)) == 15
    assert seen == [((18, 21), 15, "a", 80), ((100, 80), 0, "a", 80)]


def test_page_oom_is_recoverable_without_reinitializing_kraken(backend, monkeypatch):
    aligner = KrakenAligner()
    align = Mock(side_effect=[_CudaOOM("allocation failed"), {0: (1, 2, 4, 5)}])
    monkeypatch.setattr(aligner, "align_block", align)
    blocks: list[tuple[int, LayoutBlock]] = [
        (1, {"category": "Text", "bbox": [0, 0, 30, 20], "text": "a"})
    ]
    with Image.new("RGB", (100, 80)) as page:
        with pytest.raises(kraken.KrakenOutOfMemoryError, match="allocation failed"):
            aligner.align_page(page, blocks)
        assert aligner.align_page(page, blocks) == {1: {0: (1, 2, 4, 5)}}

        align.side_effect = RuntimeError("unexpected failure")
        with pytest.raises(RuntimeError, match="unexpected failure") as error:
            aligner.align_page(page, blocks)
        assert type(error.value) is RuntimeError
