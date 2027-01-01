# ocr-toolkit

OCR for document images via vLLM, with structured JSON, ALTO XML v3.0, and plain-text output.

## Documentation

- [Word-level OCR and ALTO export](docs/word-level/README.md) explains the alignment workflow, data representation, fallback rules and extension points.
- [Recognition reuse](docs/word-level/recognition-reuse.md) explains the optimization and documents performance, visual comparisons and error recovery.

## Supported models

| Model | Model identifier | Inference backend | Output formats |
| --- | --- | --- | --- |
| `dots.mocr` | `rednote-hilab/dots.mocr` | vLLM | JSON, ALTO XML v3.0, plain text |

## Quick start

Requires Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
git clone https://github.com/ferjorosa/ocr-toolkit.git
cd ocr-toolkit
uv sync --locked
```

Start a vLLM server serving `dots.mocr` (OpenAI-compatible API):

```sh
vllm serve rednote-hilab/dots.mocr --trust-remote-code
```

Run batch OCR on a directory of images, then export offline to ALTO XML or plain text:

```sh
uv run ocr --input ./images --output ./output --model dots.mocr
uv run alto --input ./output --output ./alto
uv run txt --input ./output --output ./txt
```

## Batch OCR (`ocr`)

Recursively discovers JPEG, PNG, and TIFF images. Omit `--output` to write results alongside the input images.

```sh
uv run ocr \
  --input ./images \
  --output ./output \
  --model dots.mocr \
  --server-url http://localhost:8000/v1 \
  --served-model-name my-dots-mocr \
  --infer-concurrency 8
```

- Reads the server API key from `API_KEY` (defaults to `"0"` for local vLLM servers).
- `--infer-concurrency` controls how many pages are processed concurrently.
- Run `uv run ocr --help` for generation (`--temperature`, `--top-p`, `--max-completion-tokens`), `--repetition-detection`, timeout, and retry flags.

### Output layout & JSON format

Directory structure and source image extensions are preserved in output filenames:

```text
images/volume/page.jpg
images/volume/page.png

output/
├── volume/
│   ├── page.jpg.json
│   ├── page.jpg.manifest.json
│   ├── page.png.json
│   └── page.png.manifest.json
├── run_<id>.json
└── .ocr-toolkit.lock
```

Each page JSON follows the versioned `ParseResult` schema, with bounding boxes in the original image's pixel coordinates:

```json
{
  "schema_version": 1,
  "cells": [
    {
      "bbox": [48, 32, 712, 96],
      "category": "Title",
      "text": "Chapter 1"
    }
  ],
  "raw_response": "...",
  "filtered": false,
  "finish_reason": "stop",
  "page_width": 800,
  "page_height": 1200,
  "total_prompt_tokens": 1024,
  "total_completion_tokens": 180,
  "model_id": "dots.mocr",
  "error": null
}
```

- Each `.manifest.json` records source and configuration fingerprints, status, timing, and the SHA-256 hash of the page JSON.
- Unparseable model responses are saved with `"filtered": true`, `"cells": null`, `"error"`, and the `"raw_response"` for inspection. Input decoding and request errors produce error manifests.
- Completed runs print a JSON summary to stdout, save it as `run_<id>.json`, and send logs to stderr. `.ocr-toolkit.lock` prevents concurrent runs from writing to the same output root.

### Resuming and pixel limits

By default (`--resume successful`), completed pages are skipped when source content, processing settings, and saved result hashes still match. Failed and truncated pages are retried; changing `--infer-concurrency` preserves resume eligibility.

- `--resume bounds`: also retries pages with bounding boxes extending outside the image.
- `--resume any`: skips verified saved responses including parse failures and truncations (input and request errors are still retried).
- `--resume none`: reprocesses every image.

Images exceeding the model's pixel budget are skipped by default and reconsidered on subsequent runs:

- `--on-oversize downscale` processes oversized pages using the model's resizing logic without invalidating cached in-budget pages. Switching back to `skip` removes previous results for oversized pages.
- `--max-pixels` overrides the model's default pixel budget.

### Exit codes

- `0`: completed with zero failed pages (including empty or fully skipped batches)
- `1`: one or more page failures or an execution error
- `2`: invalid CLI arguments
- `130`: interrupted

## Offline exporters (`alto` and `txt`)

Both exporters operate offline on a single page JSON or a directory tree, preserve directory layout and image extensions (e.g., `volume/page.jpg.json` → `volume/page.jpg.xml` / `.txt`), and default `--output` to the input directory.

Both skip failed or truncated OCR results, verify result SHA-256 hashes when a `.manifest.json` is present, and leave source files and any pre-existing outputs intact if a page is skipped or dropped.

### Resuming an interrupted export

By default, both commands regenerate eligible outputs. To continue an interrupted run, repeat the same command with `--resume`.

```sh
uv run --extra kraken alto --input ./output --images ./images --output ./alto --device cuda --resume
uv run txt --input ./output --output ./txt --resume
```

The exporter trusts each non-empty output file and counts it as `resumed` before reading the page JSON, checking its manifest or loading a scan. Missing and zero-byte outputs are processed normally. The `skipped` counter remains separate. In Python, pass `resume=True` to `export_alto()` or `export_text()` from `ocr_toolkit.exporters`.

**Use a fresh output directory after changing inputs or settings.** For example, adding `--images` with `--resume` would reuse existing paragraph-level XML files. Even without `--resume`, a page that is now skipped or dropped keeps its old output, which a later run could mistake for a completed export.

### Export metrics

Both commands print a JSON summary. The Python functions return the same fields.

- `resumed` counts existing outputs reused during this run. It is zero when `--resume` is off.
- `elapsed_seconds` measures the full export batch, including file discovery, resume checks, any Kraken model loading and output writes.
- `pages_per_second` divides newly exported pages by `elapsed_seconds`. Resumed, skipped, dropped and failed pages contribute no pages to the count. A run that writes no pages reports `0.0`.

### ALTO XML v3.0 (`alto`)

```sh
uv run alto --input ./output --output ./alto --on-invalid-box drop-box
```

- `--on-invalid-box drop-document` (default): skips a page's XML if any box is malformed, has zero area, or extends past the image bounds.
- `--on-invalid-box drop-box`: drops only the invalid boxes (and their text) and exports the rest of the page.
- `--workers N` processes up to N independent pages concurrently (default: 1).

By default, the exporter produces block-level ALTO v3.0 XML, maps model-specific layout categories (e.g., `Picture` → `Illustration`, `Table` → `ComposedBlock` with preserved text), and records the model identifier in `<processingSoftware>`.

#### Word boxes with Kraken

Pass `--images` to align the saved transcription against the original scans. Install the optional dependencies with `uv sync --locked --extra kraken`. The first page with text to align triggers model loading. See [model caching](#optional-kraken-alignment) for offline use.

The saved OCR JSON remains the source for the transcription and paragraph coordinates. Kraken calculates word coordinates during export and returns them as an in-memory `PageAlignment`. The ALTO serializer combines those coordinates with the original text to produce the word-level XML. No intermediate word-level JSON file is created.

```sh
# One JSON file and its scan on CPU
uv run --extra kraken alto --input ./output/page.jpg.json --images ./images/page.jpg --output ./alto

# Matching directory trees on the first visible NVIDIA GPU
uv run --extra kraken alto --input ./output --images ./images --output ./alto --device cuda
```

For a directory, `volume/page.jpg.json` pairs with `volume/page.jpg` under the image root. When a manifest supplies a source filename, the exporter uses its basename in the matching subdirectory. A plain `page.json` needs a unique supported scan with the same stem. Missing, ambiguous, unreadable or differently sized scans count as failed pages. Existing XML is left untouched for those pages.

The exporter applies `--on-invalid-box` first, then processes each retained text block independently with no padding or overlap deduplication. Kraken detects and reads lines to determine where the original words belong. It then aligns the original text to those lines. The output keeps one `String` per source word in order, including repeated words. A word without a usable box gets the paragraph coordinates and `TAGREFS="paragraph-fallback"`. A word box is an estimate, even when the transcription is correct.

#### Reuse recognition scores

The exporter first recognizes detected lines to match the saved transcription to the correct lines. By default, Kraken runs recognition again on the assigned lines to obtain character scores for forced alignment.

With `--reuse-recognition`, the exporter retains the first pass's scores on CPU, along with the line images and coordinate scales, and supplies those records to Kraken's existing forced-alignment task. This eliminates the second recognition inference. Only the current paragraph's records are retained.

The option is disabled by default. Batched recognition and individual line recognition can produce slightly different scores, which may change the resulting word coordinates. The original transcription and paragraph fallback rules stay the same. Use a fresh output directory when switching between modes.

#### Parallel ALTO exports

Each worker loads its own Kraken models on demand and reuses them across pages. Parallel Kraken workers use one PyTorch CPU thread each. The exporter schedules at most one outstanding page per worker and checks existing outputs before scheduling when `--resume` is enabled. A fully resumed batch starts no workers.

For example, on a 32 GiB NVIDIA GPU, start with eight workers and an optional 2,750 MiB PyTorch allocator limit per process.

```sh
uv run --extra kraken alto --input ./output --images ./images --output ./alto \
    --device cuda --workers 8 --cuda-memory-limit-mib 2750 --resume
```

`--cuda-memory-limit-mib` requires `--images` and `--device cuda`. It limits PyTorch's caching allocator in each worker process (1 MiB = 1,048,576 bytes). CUDA contexts and other GPU allocations consume additional memory. The default has no explicit per-process limit. Adjust the worker count and allocator limit for your hardware and page sizes.

CUDA out-of-memory errors during page alignment and excessively large images rejected by Pillow count as failed pages. Other pages continue processing. Model initialization errors stop the export. To retry failed pages, use `--resume` with the same alignment settings and adjust the number of workers or the memory limit if needed.

Add `--reuse-recognition` to the command to enable recognition reuse. In Python, the equivalent arguments to `export_alto()` are `workers=8`, `cuda_memory_limit_mib=2750` and optionally `reuse_recognition=True`.

### Plain text (`txt`)

```sh
uv run txt --input ./output --output ./txt
uv run txt --input ./output --output ./txt --exclude-headers-footers --dehyphenate
```

Renders nonempty text blocks in OCR order, separated by blank lines. Bounding boxes do not affect text export.

- `--exclude-headers-footers`: omits `Page-header` and `Page-footer` blocks.
- `--dehyphenate`: joins explicit hyphenated line breaks within blocks (note: may also join hyphenated compounds wrapped across lines).

## Python API

### Single page & export

```python
import asyncio
from pathlib import Path

from PIL import Image

from ocr_toolkit import ParseResult, create_parser, get_model
from ocr_toolkit.exporters import to_alto_xml, to_plain_text
from ocr_toolkit.inference import VLLMClient


async def main() -> None:
    model = get_model("dots.mocr")
    async with VLLMClient(
        base_url="http://localhost:8000/v1",
        model=model.default_model,
    ) as client:
        async with create_parser(model.name, client) as parser:
            with Image.open("page.png") as image:
                result = await parser.parse(image)

    Path("page.json").write_text(result.to_json(), encoding="utf-8")
    restored = ParseResult.from_json(Path("page.json").read_text(encoding="utf-8"))
    xml = to_alto_xml(restored, source_image_filename="page.png")
    text = to_plain_text(restored)


asyncio.run(main())
```

- `parse` borrows the PIL image for the duration of the call; `parse_owned` takes ownership and releases pixels immediately after encoding to reduce memory under high concurrency.
- Supplied `VLLMClient` instances remain caller-owned.
- `to_alto_xml` returns `None` when the bounding-box policy drops the document.

### Word-level ALTO with paragraph fallback

Pass existing word coordinates to `to_alto_xml` through the Python API. The exporter reads every word from the original OCR text, so an alignment supplies only positions and boxes.

```python
from ocr_toolkit import ParseResult
from ocr_toolkit.exporters import to_alto_xml

result = ParseResult(
    cells=[{"category": "Text", "bbox": [10, 20, 280, 140], "text": "En el año 1654"}],
    raw_response="",
    filtered=False,
    finish_reason="stop",
    page_width=300,
    page_height=200,
)
xml = to_alto_xml(
    result,
    source_image_filename="scan.jpg",
    alignment={
        1: {
            0: (10, 30, 45, 55),    # En
            3: (200, 30, 265, 55),  # 1654
        }
    },
)
```

Word-level export produces exactly one `String` per whitespace-delimited word, even if the entire paragraph is unmatched. In this example, `En` and `1654` use their own coordinates. The words `el` and `año` each get a separate `String` with the same paragraph box and `TAGREFS="paragraph-fallback"`. The tag refers to an `OtherTag` declared in the document and describes coordinate precision only. Each block retains its existing logical `TextLine`.

- Alignment keys are one-based block numbers in `ParseResult.cells` before bounds filtering. The exporter retains the numbers of surviving blocks.
- Within each block, use zero-based indices into the original `text.split()` list. Include only the words you located. Invalid indices raise `ValueError`.
- Boxes use `(left, top, right, bottom)` in original page pixels. Missing, invalid or out-of-block boxes use paragraph geometry. The existing invalid-block policy runs first.
- Word-level export normalizes whitespace to one `SP` between words. The source JSON remains unchanged.
- Omit `alignment` for the original paragraph-only output. Pass `{}` to give every word paragraph coordinates.

### Optional Kraken alignment

For saved pages, `export_alto(Path("output"), Path("alto"), images=Path("images"), device="cuda")` runs the same batch export as the CLI. For in-memory pages, reuse one aligner per worker across images. The default device is CPU. CUDA requires a compatible PyTorch installation and driver.

Recognition reuse is also available for in-memory alignment through `KrakenAligner(device="cuda", reuse_recognition=True)`.

```python
from pathlib import Path

from PIL import Image

from ocr_toolkit import ParseResult
from ocr_toolkit.alignment import KrakenAligner
from ocr_toolkit.exporters import to_alto_xml
from ocr_toolkit.geometry import filter_blocks

aligner = KrakenAligner(device="cuda")
result = ParseResult.from_json(Path("page.jpg.json").read_text(encoding="utf-8"))
blocks = filter_blocks(result, on_invalid_box="drop-document")
if blocks is not None:
    with Image.open("page.jpg") as image:
        alignment = aligner.align_page(image, blocks)
    xml = to_alto_xml(result, source_image_filename="page.jpg", alignment=alignment)
```

Kraken bundles the BLLA line segmenter. On first use, the aligner downloads a pinned revision of [PP-OCRv6 Medium](https://huggingface.co/small-models-for-glam/kraken-ppocrv6-medium) and verifies its SHA-256 checksum. It uses the Hugging Face cache by default. Pass `cache_dir=Path("models")` to choose another location. Once cached, set `HF_HUB_OFFLINE=1` to run offline.

`align_block(crop, text, page_height=...)` returns word boxes relative to a single crop. The original page height keeps line detection at the page's scale.

### Programmatic batches

Use `Pipeline` and `PipelineConfig` from `ocr_toolkit.pipeline`. `Pipeline` borrows its parser and can be reused across sequential runs:

```python
from pathlib import Path

from ocr_toolkit import create_parser, get_model
from ocr_toolkit.inference import VLLMClient
from ocr_toolkit.pipeline import Pipeline, PipelineConfig


async def run_batch() -> None:
    model = get_model("dots.mocr")
    config = PipelineConfig(infer_concurrency=8)
    async with VLLMClient(model=model.default_model) as client:
        async with create_parser(model.name, client) as parser:
            pipeline = Pipeline(parser, Path("./output"), config=config)
            summary = await pipeline.arun(Path("./images"))
```

From synchronous code, call `pipeline.run(Path("./images"))` and manage client/parser cleanup around it.

## Development

```sh
uv sync --locked
uv run pre-commit install
```

Run checks locally (the same checks run in CI on pull requests):

```sh
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

Apply formatting and lint auto-fixes with `uv run ruff check --fix . && uv run ruff format .`.
