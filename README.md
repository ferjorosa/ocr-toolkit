# ocr-toolkit

OCR for document images, with structured JSON results and ALTO XML output.

## Output formats

- **JSON** contains recognized text, layout categories, and bounding boxes in the original image's pixel coordinates.
- **ALTO XML v3.0** represents page layout and recognized text for document processing and archival workflows.

## Supported models

| Model | Model identifier | Inference backend | Output formats |
| --- | --- | --- | --- |
| dots.mocr | `rednote-hilab/dots.mocr` | vLLM | JSON, ALTO XML v3.0 |

## Model integrations

Each model integration handles image preparation, prompting, and response parsing through a shared parser interface. Parsers return a common page result containing text blocks, layout categories, bounding boxes, and page dimensions.

JSON output uses this common result. ALTO conversion uses a model-specific profile to map layout categories to ALTO block types and record model provenance. Additional models integrate through a parser and an ALTO profile, with batch processing and output conversion shared across models.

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
