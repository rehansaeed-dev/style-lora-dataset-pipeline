"""Shared file helpers. Style text and images stay outside this package."""

from __future__ import annotations

import os
import re
from pathlib import Path

NUMBERED_PROMPT = re.compile(r"(\d+)\.\s+(.+)")
PLACEHOLDER = re.compile(r"\[([^\[\]]+)\]")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PROMPT_IMAGE = re.compile(r"prompt(\d+)_img(\d+)", re.IGNORECASE)


def find_named(directory: Path, filename: str) -> Path | None:
    """Return the file whose name matches, ignoring case."""
    if not directory.is_dir():
        return None
    for path in directory.iterdir():
        if path.is_file() and path.name.lower() == filename.lower():
            return path
    return None


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def placeholders(template: str) -> list[str]:
    """Placeholder names in first-seen order."""
    found = PLACEHOLDER.findall(template)
    ordered: list[str] = []
    for name in found:
        if name not in ordered:
            ordered.append(name)
    return ordered


def collapse_template(text: str) -> str:
    """Join a wrapped template into one prompt line."""
    return " ".join(text.strip().split())


def load_numbered_prompts(path: Path) -> list[tuple[int, str]]:
    prompts: list[tuple[int, str]] = []
    seen: set[int] = set()
    for line_number, raw in enumerate(read_text(path).splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        match = NUMBERED_PROMPT.fullmatch(line)
        if not match:
            raise ValueError(f"{path.name} line {line_number} must look like '1. prompt text'")
        number = int(match.group(1))
        if number in seen:
            raise ValueError(f"{path.name} repeats prompt id {number}")
        seen.add(number)
        prompts.append((number, match.group(2).strip()))
    if not prompts:
        raise ValueError(f"No prompts in {path}")
    return prompts


def write_numbered_prompts(path: Path, prompts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"{index}. {prompt}" for index, prompt in enumerate(prompts, start=1))
    path.write_text(body + "\n", encoding="utf-8")


def list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    files = [path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()]

    def sort_key(path: Path) -> tuple:
        match = PROMPT_IMAGE.search(path.name)
        if not match:
            return (10**9, 10**9, path.name)
        return (int(match.group(1)), int(match.group(2)), path.name)

    return sorted(files, key=sort_key)


def prompt_number(filename: str) -> int | None:
    match = PROMPT_IMAGE.search(filename)
    if not match:
        return None
    return int(match.group(1))


def pending_prompts(
    prompts: list[tuple[int, str]],
    output_dir: Path,
    limit: int | None,
    overwrite: bool,
    *,
    manifest_path: Path | None = None,
    default_count: int = 4,
) -> list[tuple[int, str]]:
    """Skip a prompt only when every expected output is a valid image."""
    from style_pipeline.storage import pending_prompts as select_pending

    return select_pending(
        prompts,
        output_dir,
        limit,
        overwrite,
        manifest_path=manifest_path,
        default_count=default_count,
    )


def load_env_file(path: Path | None) -> None:
    """Load a local .env without searching parent folders."""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise SystemExit("Install python-dotenv: pip install -r requirements.txt") from exc
    if path is None:
        local = Path.cwd() / ".env"
        if local.is_file():
            load_dotenv(local, override=False)
        return
    if not path.is_file():
        raise SystemExit(f"Env file not found: {path}")
    load_dotenv(path, override=False)


def required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"Set {name} in the environment or in .env")
    return value
