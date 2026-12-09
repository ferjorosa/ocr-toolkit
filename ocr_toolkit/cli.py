"""Commands for batch OCR and export of saved results."""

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
from ocr_toolkit.text import export_text

logger = logging.getLogger(__name__)


def ocr_main(argv: list[str] | None = None) -> int:
    """Run image OCR from the command line."""
    parser = argparse.ArgumentParser(
        prog="ocr", description="Generate OCR JSON for an image directory."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="JPEG/PNG/TIFF directory."
    )
    parser.add_argument(
        "--output", type=Path, help="Output root; defaults to the input root."
    )
    parser.add_argument("--model", choices=supported_models(), default="dots.mocr")
    parser.add_argument(
        "--served-model-name", help="Model name or alias on the server."
    )
    parser.add_argument("--server-url", default="http://localhost:8000/v1")
    parser.add_argument("--infer-concurrency", type=int, default=1)
    parser.add_argument(
        "--queue-depth",
        type=int,
        default=32,
        help="Deprecated. Accepted for compatibility with existing scripts.",
    )
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-completion-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--repetition-detection", action="store_true")
    parser.add_argument(
        "--max-pixels", type=int, help="Defaults to the model's pixel budget."
    )
    parser.add_argument("--on-oversize", choices=("skip", "downscale"), default="skip")
    parser.add_argument(
        "--resume",
        choices=("successful", "bounds", "any", "none"),
        default="successful",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    return _run_ocr(args, parser)


def alto_main(argv: list[str] | None = None) -> int:
    """Export saved OCR results from the command line."""
    parser = argparse.ArgumentParser(
        prog="alto", description="Export OCR page JSON as ALTO XML."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Page JSON file or directory."
    )
    parser.add_argument(
        "--output", type=Path, help="Output directory. Defaults to the input directory."
    )
    parser.add_argument(
        "--on-invalid-box",
        choices=("drop-document", "drop-box"),
        default="drop-document",
        help="Drop the page's XML or only the invalid box (default: %(default)s).",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    return _run_alto(args, parser)


def txt_main(argv: list[str] | None = None) -> int:
    """Export plain text from saved OCR results on the command line."""
    parser = argparse.ArgumentParser(
        prog="txt", description="Export OCR page JSON as plain text."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Page JSON file or directory."
    )
    parser.add_argument(
        "--output", type=Path, help="Output directory. Defaults to the input directory."
    )
    parser.add_argument(
        "--exclude-headers-footers",
        action="store_true",
        help="Omit page headers and footers.",
    )
    parser.add_argument(
        "--dehyphenate",
        action="store_true",
        help="Join words split by a hyphen and line break.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        summary = export_text(
            args.input,
            args.output,
            exclude_headers_footers=args.exclude_headers_footers,
            dehyphenate=args.dehyphenate,
        )
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        logger.warning("TXT export interrupted")
        return 130
    except OSError as error:
        logger.error("TXT export stopped: %s", error, exc_info=args.verbose)
        return 1
    print(json.dumps(summary))
    return int(summary["failed"] > 0)


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )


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
        parser = create_parser(model.name, client, **options)
        try:
            pipeline = Pipeline(parser, args.output or args.input, config=config)
        except BaseException:
            await parser.aclose()
            raise
        return await pipeline.arun(args.input)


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
