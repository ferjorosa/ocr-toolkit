# ocr-toolkit

OCR for document images, with structured JSON, ALTO XML, and plain-text output.

## Output formats

- **JSON** contains recognized text, layout categories, and bounding boxes in the original image's pixel coordinates.
- **ALTO XML v3.0** represents page layout and recognized text for document processing and archival workflows.
- **Plain text** contains the recognized text in OCR block order, with a blank line between blocks.

## Supported models

| Model | Model identifier | Inference backend | Output formats |
| --- | --- | --- | --- |
| dots.mocr | `rednote-hilab/dots.mocr` | vLLM | JSON, ALTO XML v3.0, plain text |

## Model integrations

Each model integration handles image preparation, prompting, and response parsing through a shared parser interface. Its `configuration()` method describes output-affecting settings for resume checks, and `pixel_budget` exposes its optional image limit. Parsers return a common page result containing text blocks, layout categories, bounding boxes, and page dimensions.

JSON output uses this common result. ALTO export uses model-specific category mappings when available and records the model identifier in the XML. Batch processing and output conversion share the page result across models.

## Batch OCR

Start a vLLM server serving dots.mocr, then process a directory of page images. Python 3.12 or newer is required.

```sh
uv sync --locked
uv run ocr --input ./images --output ./output --model dots.mocr
```

The command recursively discovers JPEG, PNG, and TIFF page images. Configure the endpoint, served model alias, and concurrency for your deployment.

```sh
uv run ocr --input ./images --output ./output --model dots.mocr --server-url http://localhost:8000/v1 --served-model-name my-dots-mocr --infer-concurrency 8
```

The client reads the server API key from `API_KEY`. Use `uv run ocr --help` for generation, timeout, and retry settings. `--infer-concurrency` limits the number of active page workers. The deprecated `--queue-depth` option is accepted for compatibility with existing scripts.

### Output layout

Source directory structure and image extensions are preserved in output names.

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

Page JSON uses the shared `ParseResult` format. Each manifest records source and configuration fingerprints, processing status, timing, and result integrity. Input decoding and request failures produce error manifests. Model responses that fail parsing are saved as diagnostic page JSON with the raw response.

Completed runs print a JSON summary to stdout and save it as `run_<id>.json`. Logs go to stderr. The summary includes successful, failed, and skipped pages, token usage, and elapsed time. Skipped pages include resumed pages and images exceeding the pixel budget. The output-directory lock prevents simultaneous runs from writing to the same output root.

### Resuming and pixel limits

The default `--resume successful` skips completed pages when source content, processing settings, and saved results still match. Failed and truncated pages are retried. Changes to concurrency preserve resume eligibility.

- `--resume bounds` also retries pages containing boxes outside the image bounds.
- `--resume any` skips verified saved responses, including parsing failures and truncation. Input and request failures remain eligible for retry.
- `--resume none` reprocesses every image.

Images exceeding the model's pixel budget are skipped by default and reconsidered on subsequent runs. Set `--on-oversize downscale` to process them using the model's resizing logic. Changing this policy preserves resume eligibility for in-budget pages. Switching back to `skip` removes any previous result for an oversized page. `--max-pixels` overrides the model's preprocessing budget.

### Exit codes

- `0` indicates a completed run with zero failed pages, including empty or fully skipped batches.
- `1` indicates page failures or an execution error.
- `2` indicates invalid command arguments.
- `130` indicates interruption.

For programmatic batches, import `Pipeline` and `PipelineConfig` from `ocr_toolkit.pipeline`. `Pipeline` borrows its parser and leaves parser and client lifecycle management to the caller. Use `async with create_parser(...) as parser:` around `await Pipeline(parser, output_dir, config=config).arun(input_dir)` within an existing event loop, or call `Pipeline(...).run(input_dir)` from synchronous code and close the parser afterward. A `Pipeline` instance can be reused across sequential runs.

## ALTO export

Export a saved page JSON file or a directory of saved results. The command can run offline and preserves the directory structure. For example, `volume/page.jpg.json` becomes `volume/page.jpg.xml`.

```sh
uv run alto --input ./output --output ./alto --on-invalid-box drop-box
```

- `drop-document` (default) skips the page's XML if any box is malformed, has zero area, or extends past the image boundaries.
- `drop-box` omits each invalid box and its text, and exports the rest of the page.

The command reports counts of exported, dropped, skipped, and failed pages. It skips failed and truncated OCR results and verifies the result hash when a Toolkit page manifest is present. Source JSON and images stay intact. If a page is skipped or dropped on a rerun, any existing XML for it remains in place. Use a fresh output directory to apply a stricter policy to the entire export.

Use `ocr_toolkit.exporters.to_alto_xml(result, source_image_filename="page.jpg")` to export a single `ParseResult` in Python. It returns `None` if the bounding-box policy drops the document. The XML uses block-level geometry and preserves the recognized text inside table blocks.

## Plain-text export

Export one saved page JSON or a directory of saved results to UTF-8. Output mirrors the input tree and keeps image extensions, so `volume/page.jpg.json` becomes `volume/page.jpg.txt`. Omit `--output` to write the TXT files alongside the JSON.

```sh
uv run txt --input ./output --output ./txt
uv run txt --input ./output --output ./txt --exclude-headers-footers --dehyphenate
```

By default, the exporter includes headers, footers, and line-break hyphens. `--exclude-headers-footers` omits blocks tagged as page headers or footers. `--dehyphenate` joins explicit hyphenated line breaks within a block and may also join genuine compounds that wrap across lines.

The command reports counts of exported, empty, skipped, and failed pages. It skips failed or truncated OCR results and verifies the result hash when a Toolkit page manifest is present. Bounding boxes do not affect text export. Pages with no exportable text leave any existing TXT file in place.

Use `ocr_toolkit.exporters.to_plain_text(result)` to render a `ParseResult` in Python.

## Python usage

Select a model integration and configure the inference server independently. The client model name can match a custom vLLM served-model alias.

```python
import asyncio
from pathlib import Path

from PIL import Image

from ocr_toolkit import ParseResult, create_parser, get_model
from ocr_toolkit.inference import VLLMClient


async def main():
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
    print(restored.cells)


asyncio.run(main())
```

Page JSON includes a schema version, model identifier, page dimensions, layout blocks, the raw response, and token usage. Inspect `filtered`, `error`, and `finish_reason` to identify parsing failures or truncated responses. The loader also accepts unversioned page JSON and additional page metadata.

`parse` borrows the image for the duration of the call. `parse_owned` transfers image ownership to the parser, allowing it to release pixels after encoding. Parsers close their own encoding pools. Supplied pools and clients remain caller-owned unless client ownership is explicitly transferred with `owns_client=True`.

## Development setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, then clone the repository and install the development dependencies. The project requires Python 3.12 or newer. uv can download a compatible interpreter when needed.

```sh
git clone https://github.com/ferjorosa/ocr-toolkit.git
cd ocr-toolkit
uv sync --locked
uv run pre-commit install
```

uv manages the virtual environment and dependencies through `pyproject.toml` and `uv.lock`.

## Code quality

Run these checks from the repository root.

```sh
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

Apply lint fixes and formatting with these commands.

```sh
uv run ruff check --fix .
uv run ruff format .
```

The pre-commit hooks run Ruff with automatic fixes, Ruff formatting, and ty on commits that include Python files. To run the hooks against all tracked files, use the following command.

```sh
uv run pre-commit run --all-files
```

Ruff rules live in `ruff.toml`, type checking is configured in `ty.toml`, and the hooks are defined in `.pre-commit-config.yaml`. Ruff uses the same version in the development environment and the hooks. Tests use pytest and pytest-asyncio.
