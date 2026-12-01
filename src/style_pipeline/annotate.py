"""Write a diffusers caption file for a curated image folder.

Images are named prompt{N}_img{M}.png. The matching line in prompts.txt is
"N. caption text". Three caption styles are supported:

- captions: the prompt that created the image
- trigger_token_only: the LoRA trigger token
- trigger_token_caption: the trigger token, then the prompt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from style_pipeline.io_utils import find_named, list_images, load_numbered_prompts, prompt_number


def build_metadata(
    images_dir: Path,
    prompts_file: Path | None,
    mode: str,
    trigger_token: str | None,
) -> list[dict[str, str]]:
    images = list_images(images_dir)
    if not images:
        raise FileNotFoundError(f"No images in {images_dir}")

    prompts: dict[int, str] = {}
    if mode != "trigger_token_only":
        if prompts_file is None or not prompts_file.is_file():
            raise FileNotFoundError("captions modes need prompts.txt")
        prompts = dict(load_numbered_prompts(prompts_file))

    if mode != "captions":
        token = (trigger_token or "").strip()
        if not token:
            raise ValueError("trigger_token is required for this mode")
    else:
        token = ""

    records: list[dict[str, str]] = []
    for image in images:
        number = prompt_number(image.name)
        caption = prompts.get(number) if number is not None else None
        if mode == "captions":
            if caption is None:
                print(f"Skip {image.name}: no matching prompt")
                continue
            text = caption
        elif mode == "trigger_token_only":
            text = token
        elif mode == "trigger_token_caption":
            if caption is None:
                print(f"Skip {image.name}: no matching prompt")
                continue
            text = f"{token}, {caption}"
        else:
            raise ValueError(f"Unknown mode: {mode}")
        records.append({"file_name": image.name, "text": text})
    return records


def write_metadata(path: Path, records: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--style-dir", type=Path, help="Style folder that contains trainImages/")
    parser.add_argument("--images", type=Path, help="Image folder. Defaults to STYLE/trainImages")
    parser.add_argument("--prompts", type=Path, help="Numbered prompts.txt")
    parser.add_argument(
        "--mode",
        choices=["captions", "trigger_token_only", "trigger_token_caption"],
        default="trigger_token_only",
    )
    parser.add_argument("--trigger", default=None, help="LoRA trigger token")
    parser.add_argument("--out", type=Path, help="Defaults to metadata.jsonl inside the style or image folder")


def run(args: argparse.Namespace) -> int:
    images_dir, prompts_file, out_path = _paths(args)
    records = build_metadata(images_dir, prompts_file, args.mode, args.trigger)
    if not records:
        raise SystemExit("No caption rows were written")
    write_metadata(out_path, records)
    print(f"Wrote {len(records)} rows to {out_path} ({args.mode})")
    return 0


def _paths(args: argparse.Namespace) -> tuple[Path, Path | None, Path]:
    style_dir = args.style_dir
    if args.images is not None:
        images_dir = args.images
    elif style_dir is not None:
        images_dir = style_dir / "trainImages"
    else:
        raise SystemExit("Pass --style-dir or --images")

    if args.prompts is not None:
        prompts_file = args.prompts
    elif style_dir is not None:
        prompts_file = find_named(style_dir, "prompts.txt")
    else:
        prompts_file = None

    if args.out is not None:
        out_path = args.out
    elif style_dir is not None:
        out_path = style_dir / "metadata.jsonl"
    else:
        out_path = images_dir.parent / "metadata.jsonl"
    return images_dir, prompts_file, out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build metadata.jsonl for LoRA training images.")
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
