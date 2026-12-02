"""Write a Diffusers ImageFolder caption file.

metadata.jsonl is written inside the image directory. Each row is
{"file_name": "prompt12_img1.png", "text": "..."} and file_name is relative
to that same directory. Point a Diffusers imagefolder dataset at trainImages/.

Images are named prompt{N}_img{M}.png. The matching line in prompts.txt is
"N. caption text". Three caption styles are supported:

- captions: the prompt that created the image
- trigger_token_only: the LoRA trigger token
- trigger_token_caption: the trigger token, then the prompt

An image with no matching prompt id is an error unless --allow-missing is set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from style_pipeline.io_utils import find_named, list_images, load_numbered_prompts, prompt_number
from style_pipeline.manifest import write_jsonl


class DatasetError(ValueError):
    """The image folder does not match prompts.txt."""


def build_metadata(
    images_dir: Path,
    prompts_file: Path | None,
    mode: str,
    trigger_token: str | None,
    *,
    allow_missing: bool = False,
) -> list[dict[str, str]]:
    images = list_images(images_dir)
    if not images:
        raise FileNotFoundError(f"No images in {images_dir}")
    if prompts_file is None or not prompts_file.is_file():
        raise FileNotFoundError("prompts.txt is required so every image can be matched")
    prompts = dict(load_numbered_prompts(prompts_file))

    if mode != "captions":
        token = (trigger_token or "").strip()
        if not token:
            raise ValueError("trigger_token is required for this mode")
    else:
        token = ""

    records: list[dict[str, str]] = []
    unmatched = 0
    for image in images:
        number = prompt_number(image.name)
        caption = prompts.get(number) if number is not None else None
        if caption is None:
            unmatched += 1
            if allow_missing:
                print(f"Skip {image.name}: no matching prompt")
                continue
            raise DatasetError(f"{image.name} has no matching prompt id")
        if mode == "captions":
            text = caption
        elif mode == "trigger_token_only":
            text = token
        elif mode == "trigger_token_caption":
            text = f"{token}, {caption}"
        else:
            raise ValueError(f"Unknown mode: {mode}")
        records.append({"file_name": image.name, "text": text})
    if unmatched and not records:
        raise DatasetError("No images matched a prompt id")
    return records


def write_metadata(path: Path, records: list[dict[str, str]]) -> None:
    """Write the caption file atomically, replacing any previous file."""
    write_jsonl(path, records)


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
    parser.add_argument("--allow-missing", action="store_true", help="Skip images that have no prompt id")
    parser.add_argument(
        "--out",
        type=Path,
        help="Defaults to metadata.jsonl inside the image directory",
    )


def run(args: argparse.Namespace) -> int:
    images_dir, prompts_file, out_path = _paths(args)
    try:
        records = build_metadata(
            images_dir,
            prompts_file,
            args.mode,
            args.trigger,
            allow_missing=args.allow_missing,
        )
    except (DatasetError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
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
    else:
        out_path = images_dir / "metadata.jsonl"
    return images_dir, prompts_file, out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build metadata.jsonl for LoRA training images.")
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
