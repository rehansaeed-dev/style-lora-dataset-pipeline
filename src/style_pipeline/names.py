"""Filename pieces that cannot escape the output directory."""

from __future__ import annotations

import re

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename_part(value: str, field: str) -> str:
    text = str(value).strip()
    if (
        not text
        or text in {".", ".."}
        or "/" in text
        or "\\" in text
        or ".." in text
    ):
        raise ValueError(f"{field} is not a safe filename component")
    cleaned = _SAFE.sub("_", text).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"{field} is not a safe filename component")
    return cleaned
