"""Report whether a private style folder has the files this pipeline expects.

The report prints counts and slot names. It does not print template text,
library entries, prompts, or image files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from style_pipeline.io_utils import (
    find_named,
    list_images,
    load_numbered_prompts,
    placeholders,
    prompt_number,
    read_text,
)
from style_pipeline.library import duplicate_library_ids, load_library
from style_pipeline.manifest import read_jsonl
from style_pipeline.storage import is_valid_image

RAW_DIR_NAMES = ("rawImages", "raw_mages", "images")


def _image_problems(images: list[Path], label: str) -> list[str]:
    problems = []
    for path in images:
        if not is_valid_image(path):
            problems.append(f"{label}/{path.name} is not a readable image")
            continue
        width, height = _image_size(path)
        if width <= 0 or height <= 0:
            problems.append(f"{label}/{path.name} has invalid dimensions")
    return problems


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def _metadata_problems(
    style_dir: Path,
    train_dir: Path,
    train_images: list[Path],
    prompt_ids: set[int],
) -> tuple[int, list[str]]:
    problems: list[str] = []
    root_metadata = find_named(style_dir, "metadata.jsonl")
    train_metadata = train_dir / "metadata.jsonl"
    if root_metadata is not None and root_metadata.resolve() != train_metadata.resolve():
        problems.append("metadata.jsonl must sit inside trainImages beside the images")
    if not train_images:
        count = 0
        if train_metadata.is_file():
            try:
                count = len(read_jsonl(train_metadata))
            except ValueError as exc:
                problems.append(str(exc))
        return count, problems
    if not train_metadata.is_file():
        problems.append("trainImages has no metadata.jsonl")
        return 0, problems
    try:
        rows = read_jsonl(train_metadata)
    except ValueError as exc:
        return 0, problems + [str(exc)]

    seen: set[str] = set()
    named: set[str] = set()
    for index, row in enumerate(rows, start=1):
        file_name = row.get("file_name")
        invalid_name = (
            not isinstance(file_name, str)
            or not file_name
            or "/" in file_name
            or "\\" in file_name
        )
        if invalid_name:
            problems.append(f"metadata row {index} has an invalid file_name")
            continue
        if file_name in seen:
            problems.append(f"metadata repeats {file_name}")
        seen.add(file_name)
        named.add(file_name)
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            problems.append(f"metadata row {index} has an empty caption")
        number = prompt_number(file_name)
        if prompt_ids and (number is None or number not in prompt_ids):
            problems.append(f"{file_name} has no matching prompt id")
    image_names = {path.name for path in train_images}
    for name in sorted(image_names - named):
        problems.append(f"{name} has no metadata row")
    for name in sorted(named - image_names):
        problems.append(f"metadata names missing image {name}")
    return len(rows), problems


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
        except (OSError, ValueError, json.JSONDecodeError):
            problems.append("referenceLibrary.json could not be read")

    if library:
        for slot in template_slots:
            if slot not in library:
                problems.append(f"Library has no slot for [{slot}]")
        for slot, values in library.items():
            slots.append({"name": slot, "options": len(values)})

    prompt_ids: set[int] = set()
    prompt_count = 0
    if prompts_path is None:
        problems.append("prompts.txt is missing")
    else:
        try:
            loaded_prompts = load_numbered_prompts(prompts_path)
        except ValueError as exc:
            problems.append(str(exc))
            loaded_prompts = []
        prompt_count = len(loaded_prompts)
        prompt_ids = {number for number, _text in loaded_prompts}

    if library:
        try:
            problems.extend(duplicate_library_ids(library_path))
        except (OSError, json.JSONDecodeError):
            problems.append("referenceLibrary.json is not valid JSON")

    raw_counts = {}
    for name in RAW_DIR_NAMES:
        folder = style_dir / name
        if not folder.is_dir():
            continue
        images = list_images(folder)
        raw_counts[name] = len(images)
        problems.extend(_image_problems(images, name))

    train_dir = style_dir / "trainImages"
    train_images = list_images(train_dir) if train_dir.is_dir() else []
    train_count = len(train_images)
    problems.extend(_image_problems(train_images, "trainImages"))
    metadata_count, metadata_problems = _metadata_problems(style_dir, train_dir, train_images, prompt_ids)
    problems.extend(metadata_problems)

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
        lines.append("No problems found.")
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
