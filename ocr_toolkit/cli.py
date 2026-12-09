"""Command-line batch OCR and ALTO export."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
from pathlib import Path
from typing import cast

from ocr_toolkit.alto import InvalidBoxPolicy
from ocr_toolkit.alto.batch import export_alto
from ocr_toolkit.inference import VLLMClient
from ocr_toolkit.models.registry import create_parser, get_model, supported_models
from ocr_toolkit.pipeline import Pipeline, PipelineConfig, RunSummary
from ocr_toolkit.pipeline.config import OversizeMode, ResumeMode

logger = logging.getLogger(__name__)


def _arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr-toolkit", description="OCR and ALTO export for page images."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ocr = commands.add_parser("ocr", help="Generate OCR JSON for an image directory.")
    ocr.add_argument(
        "--input", type=Path, required=True, help="JPEG/PNG/TIFF directory."
    )
    ocr.add_argument(
        "--output", type=Path, help="Output root; defaults to the input root."
    )
    ocr.add_argument("--model", choices=supported_models(), default="dots.mocr")
    ocr.add_argument("--served-model-name", help="Model name or alias on the server.")
    ocr.add_argument("--server-url", default="http://localhost:8000/v1")
    ocr.add_argument("--infer-concurrency", type=int, default=1)
    ocr.add_argument("--queue-depth", type=int, default=32)
    ocr.add_argument("--temperature", type=float, default=0.1)
    ocr.add_argument("--top-p", type=float, default=1.0)
    ocr.add_argument("--max-completion-tokens", type=int, default=8192)
    ocr.add_argument("--timeout", type=float, default=300.0)
    ocr.add_argument("--max-retries", type=int, default=1)
    ocr.add_argument("--repetition-detection", action="store_true")
    ocr.add_argument(
        "--max-pixels", type=int, help="Defaults to the model's pixel budget."
    )
    ocr.add_argument("--on-oversize", choices=("skip", "downscale"), default="skip")
    ocr.add_argument(
        "--resume",
        choices=("successful", "bounds", "any", "none"),
        default="successful",
    )
    ocr.add_argument("--verbose", action="store_true")
    alto = commands.add_parser("alto", help="Export OCR page JSON as ALTO XML.")
    alto.add_argument(
        "--input", type=Path, required=True, help="Page JSON file or directory."
    )
    alto.add_argument(
        "--output", type=Path, help="Output directory. Defaults to the input directory."
    )
    alto.add_argument(
        "--on-invalid-box",
        choices=("drop-document", "drop-box"),
        default="drop-document",
        help="Drop the page's XML or only the invalid box (default: %(default)s).",
    )
    alto.add_argument("--verbose", action="store_true")
    return parser


async def _run(args: argparse.Namespace, config: PipelineConfig) -> RunSummary:
    model = get_model(args.model)
    async with VLLMClient(
        base_url=args.server_url,
        model=args.served_model_name or model.default_model,
        timeout=args.timeout,
        max_retries=args.max_retries,
        repetition_detection=args.repetition_detection,
    ) as client:
        options = {}
        if args.max_pixels is not None:
            options["max_pixels"] = args.max_pixels
        async with create_parser(model.name, client, **options) as parser:
            return await Pipeline(
                parser,
                args.output or args.input,
                config=config,
            ).arun(args.input)


def main(argv: list[str] | None = None) -> int:
    """Run the selected command, returning 1 for failures and 2 for bad arguments."""
    parser = _arguments()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )
    if args.command == "alto":
        return _run_alto(args, parser)
    return _run_ocr(args, parser)


def _run_alto(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        summary = export_alto(
            args.input,
            args.output,
            on_invalid_box=cast(InvalidBoxPolicy, args.on_invalid_box),
        )
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        logger.warning("ALTO export interrupted")
        return 130
    except OSError as error:
        logger.error("ALTO export stopped: %s", error, exc_info=args.verbose)
        return 1
    print(json.dumps(summary))
    return int(summary["failed"] > 0)


def _run_ocr(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        if not args.input.is_dir():
            raise ValueError(f"Input is not a directory: {args.input}")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if args.max_retries < 0:
            raise ValueError("max_retries must be nonnegative")
        if args.max_pixels is not None and args.max_pixels < 1:
            raise ValueError("max_pixels must be positive")
        config = PipelineConfig(
            infer_concurrency=args.infer_concurrency,
            queue_depth=args.queue_depth,
            temperature=args.temperature,
            top_p=args.top_p,
            max_completion_tokens=args.max_completion_tokens,
            resume=cast(ResumeMode, args.resume),
            on_oversize=cast(OversizeMode, args.on_oversize),
        )
    except ValueError as error:
        parser.error(str(error))
    try:
        summary = asyncio.run(_run(args, config))
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        logger.warning("OCR interrupted")
        return 130
    except Exception as error:
        logger.error("OCR stopped: %s", error, exc_info=args.verbose)
        return 1
    print(json.dumps(summary.to_dict()))
    return int(summary.failed > 0)
