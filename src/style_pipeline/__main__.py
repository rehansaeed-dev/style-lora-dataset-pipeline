"""Command line for the public style-dataset workflow."""

from __future__ import annotations

import argparse

from style_pipeline import __version__
from style_pipeline.annotate import configure as configure_annotate
from style_pipeline.annotate import run as run_annotate
from style_pipeline.check_style import configure as configure_check
from style_pipeline.check_style import run as run_check
from style_pipeline.infer import configure as configure_infer
from style_pipeline.infer import run as run_infer
from style_pipeline.legnext_batch import configure as configure_legnext
from style_pipeline.legnext_batch import run as run_legnext
from style_pipeline.library import configure as configure_library
from style_pipeline.library import run as run_library
from style_pipeline.midjourney import configure as configure_midjourney
from style_pipeline.midjourney import run as run_midjourney
from style_pipeline.prompts import configure as configure_prompts
from style_pipeline.prompts import run as run_prompts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="style-pipeline",
        description="Build style prompts, collect images, write captions, and evaluate a style LoRA.",
    )
    parser.add_argument("--version", action="version", version=f"style-lora-dataset-pipeline {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    prompts = commands.add_parser("prompts", help="Fill a template from a reference library.")
    configure_prompts(prompts)
    prompts.set_defaults(func=run_prompts)

    library = commands.add_parser("library", help="Build a reference library from a CSV or spreadsheet.")
    configure_library(library)
    library.set_defaults(func=run_library)

    check = commands.add_parser("check", help="Check a style folder without printing its text.")
    configure_check(check)
    check.set_defaults(func=run_check)

    legnext = commands.add_parser("legnext", help="Recommended. Generate images through the Legnext API.")
    configure_legnext(legnext)
    legnext.set_defaults(func=run_legnext)

    midjourney = commands.add_parser(
        "midjourney",
        help="Experimental and unsupported. Automates a Discord user account.",
    )
    configure_midjourney(midjourney)
    midjourney.set_defaults(func=run_midjourney)

    annotate = commands.add_parser("annotate", help="Write metadata.jsonl for a trainImages folder.")
    configure_annotate(annotate)
    annotate.set_defaults(func=run_annotate)

    infer = commands.add_parser("infer", help="Run trained SDXL style LoRAs.")
    configure_infer(infer)
    infer.set_defaults(func=run_infer)

    args = parser.parse_args(argv)
    return args.func(args)


def cli() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    cli()
