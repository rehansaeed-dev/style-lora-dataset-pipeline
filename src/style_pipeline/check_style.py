"""Report whether a private style folder has the files this pipeline expects.

The report prints counts and slot names. It does not print template text,
library entries, prompts, or image files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from style_pipeline.io_utils import find_named, list_images, placeholders, read_text
from style_pipeline.library import load_library

RAW_DIR_NAMES = ("rawImages", "raw_mages", "images")


def inspect_style(style_dir: Path) -> dict:
    problems: list[str] = []
    if not style_dir.is_dir():
        return {"problems": [f"Missing directory {style_dir}"], "slots": [], "counts": {}}

    template_path = find_named(style_dir, "StyleTemplate.txt")
    library_path = find_named(style_dir, "referenceLibrary.json")
    prompts_path = find_named(style_dir, "prompts.txt")
    slots: list[dict[str, int | str]] = []

    template_slots: list[str] = []
    if template_path is None:
        problems.append("StyleTemplate.txt is missing")
    else:
        template_slots = placeholders(read_text(template_path))
        if not template_slots:
            problems.append("StyleTemplate.txt has no [placeholders]")

    library: dict[str, list[str]] = {}
    if library_path is None:
        problems.append("referenceLibrary.json is missing")
    else:
        try:
            library = load_library(library_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            problems.append(f"referenceLibrary.json could not be read: {exc}")

    for slot in template_slots:
        if slot not in library:
            problems.append(f"Library has no slot for [{slot}]")
    for slot, values in library.items():
        slots.append({"name": slot, "options": len(values)})

    prompt_count = 0
    if prompts_path is None:
        problems.append("prompts.txt is missing")
    else:
        prompt_count = sum(1 for line in read_text(prompts_path).splitlines() if line.strip())

    raw_counts = {
        name: len(list_images(style_dir / name))
        for name in RAW_DIR_NAMES
        if (style_dir / name).is_dir()
    }
    train_dir = style_dir / "trainImages"
    train_count = len(list_images(train_dir)) if train_dir.is_dir() else 0

    metadata_path = find_named(style_dir, "metadata.jsonl")
    metadata_count = 0
    if metadata_path is not None:
        metadata_count = sum(1 for line in read_text(metadata_path).splitlines() if line.strip())

    return {
        "problems": problems,
        "slots": slots,
        "counts": {
            "prompts": prompt_count,
            "raw": raw_counts,
            "train": train_count,
            "metadata": metadata_count,
        },
    }


def format_report(style_dir: Path, report: dict) -> str:
    counts = report["counts"]
    lines = [f"Style folder: {style_dir}"]
    if report["slots"]:
        slot_text = ", ".join(f"{slot['name']} ({slot['options']})" for slot in report["slots"])
        lines.append(f"Library slots: {slot_text}")
    raw = counts.get("raw") or {}
    if raw:
        raw_text = ", ".join(f"{name}={count}" for name, count in raw.items())
    else:
        raw_text = "none"
    lines.append(f"Prompts: {counts.get('prompts', 0)}")
    lines.append(f"Raw images: {raw_text}")
    lines.append(f"Train images: {counts.get('train', 0)}")
    lines.append(f"Metadata rows: {counts.get('metadata', 0)}")
    if report["problems"]:
        lines.append("Problems:")
        lines.extend(f"- {problem}" for problem in report["problems"])
    else:
        lines.append("Required text files are present.")
    return "\n".join(lines)


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--style-dir", required=True, type=Path)


def run(args: argparse.Namespace) -> int:
    report = inspect_style(args.style_dir)
    print(format_report(args.style_dir, report))
    return 1 if report["problems"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a style folder without printing its contents.")
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
