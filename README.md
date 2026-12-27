# ocr-toolkit

OCR for document images via vLLM, with structured JSON, ALTO XML v3.0, and plain-text output.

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

### ALTO XML v3.0 (`alto`)

```sh
uv run alto --input ./output --output ./alto --on-invalid-box drop-box
```

- `--on-invalid-box drop-document` (default): skips a page's XML if any box is malformed, has zero area, or extends past the image bounds.
- `--on-invalid-box drop-box`: drops only the invalid boxes (and their text) and exports the rest of the page.

Produces block-level ALTO v3.0 XML, maps model-specific layout categories (e.g., `Picture` → `Illustration`, `Table` → `ComposedBlock` with preserved text), and records the model identifier in `<processingSoftware>`.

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

Pass existing word coordinates to `to_alto_xml` through the Python API. The CLI continues to export paragraph geometry. The exporter reads every word from the original OCR text, so an alignment supplies only positions and boxes.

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

### Optional Kraken recognition

Install the `kraken` extra to include Kraken and PyTorch.

```sh
uv sync --locked --extra kraken
```

Create one aligner per worker and reuse it across images. The default device is CPU. For the first visible NVIDIA GPU, use `device="cuda"` with a CUDA-enabled PyTorch installation and a compatible driver.

```python
from PIL import Image

from ocr_toolkit.alignment import KrakenAligner

aligner = KrakenAligner(device="cuda")
with Image.open("page.jpg") as image:
    lines = aligner.recognize(image)
```

Kraken bundles the BLLA line segmenter. On first use, the aligner downloads a pinned revision of [PP-OCRv6 Medium](https://huggingface.co/small-models-for-glam/kraken-ppocrv6-medium) and verifies its SHA-256 checksum. It uses the Hugging Face cache by default. Pass `cache_dir=Path("models")` to choose another location. Once cached, set `HF_HUB_OFFLINE=1` to run offline.

`recognize` returns raw Kraken text in detected line order. It does not yet align dots.mocr words or change the `alto` command.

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
