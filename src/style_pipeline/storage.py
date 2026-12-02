"""Atomic image writes and resume rules.

A prompt is complete only when every expected output is a readable image.
The first successful generation may record a shorter output set. A later repair
keeps that set: a short response cannot drop an index that was already required.
A record never makes a corrupt or missing file complete.
"""

from __future__ import annotations

import os
from pathlib import Path

from style_pipeline.manifest import read_jsonl

DEFAULT_IMAGE_COUNT = 4


def image_name(prompt_number: int, index: int) -> str:
    return f"prompt{prompt_number}_img{index}.png"


def image_path(output_dir: Path, prompt_number: int, index: int) -> Path:
    return output_dir / image_name(prompt_number, index)


def is_valid_image(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        from PIL import Image
    except ImportError:
        return False
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
        return width > 0 and height > 0
    except Exception:
        return False


def publish_bytes(destination: Path, data: bytes) -> bool:
    """Write data to a temporary file, validate it, then rename it into place."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        partial.write_bytes(data)
        if not is_valid_image(partial):
            partial.unlink(missing_ok=True)
            return False
        os.replace(partial, destination)
        return True
    except Exception:
        partial.unlink(missing_ok=True)
        return False
    finally:
        if partial.exists():
            partial.unlink(missing_ok=True)


def completion_contract(manifest_path: Path | None, prompt_number: int) -> list[int] | None:
    """Latest complete output_indices. A later failed attempt does not erase it."""
    if manifest_path is None or not manifest_path.is_file():
        return None
    contract: list[int] | None = None
    for record in read_jsonl(manifest_path):
        if record.get("kind") != "generation" or record.get("status") != "complete":
            continue
        prompt_id = record.get("prompt_id")
        if isinstance(prompt_id, str) and prompt_id.isdigit():
            prompt_id = int(prompt_id)
        if prompt_id != prompt_number:
            continue
        listed = record.get("output_indices")
        if isinstance(listed, list) and listed:
            contract = [int(index) for index in listed]
    return contract


def expected_indices(prompt_number: int, manifest_path: Path | None, default_count: int) -> list[int]:
    contract = completion_contract(manifest_path, prompt_number)
    if contract:
        return contract
    return list(range(default_count))


def missing_indices(
    output_dir: Path,
    prompt_number: int,
    *,
    manifest_path: Path | None = None,
    default_count: int = DEFAULT_IMAGE_COUNT,
) -> list[int]:
    indices = expected_indices(prompt_number, manifest_path, default_count)
    return [index for index in indices if not is_valid_image(image_path(output_dir, prompt_number, index))]


def prompt_is_complete(
    output_dir: Path,
    prompt_number: int,
    *,
    manifest_path: Path | None = None,
    default_count: int = DEFAULT_IMAGE_COUNT,
) -> bool:
    return not missing_indices(
        output_dir,
        prompt_number,
        manifest_path=manifest_path,
        default_count=default_count,
    )


def pending_prompts(
    prompts: list[tuple[int, str]],
    output_dir: Path,
    limit: int | None,
    overwrite: bool,
    *,
    manifest_path: Path | None = None,
    default_count: int = DEFAULT_IMAGE_COUNT,
) -> list[tuple[int, str]]:
    """Return prompts that still need at least one valid image."""
    pending = []
    for number, text in prompts:
        if not overwrite and prompt_is_complete(
            output_dir,
            number,
            manifest_path=manifest_path,
            default_count=default_count,
        ):
            continue
        pending.append((number, text))
    if limit is not None:
        return pending[:limit]
    return pending
