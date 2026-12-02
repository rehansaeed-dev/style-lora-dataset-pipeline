"""Append-only JSONL run manifests.

Records describe a run. They store hashes and public settings, never credentials
or environment values.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

SECRET_ENV_SUFFIXES = ("TOKEN", "KEY", "SECRET", "PASSWORD", "SESSION")
FORBIDDEN_FIELDS = ("token", "authorization", "api_key", "password", "secret", "env")


def new_run_id() -> str:
    return uuid.uuid4().hex


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as package_version

    versions = {}
    names = (
        "style-lora-dataset-pipeline",
        "Pillow",
        "requests",
        "torch",
        "diffusers",
        "transformers",
    )
    for name in names:
        try:
            versions[name] = package_version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def assert_manifest_safe(record: dict) -> None:
    for field in record:
        lowered = field.lower()
        if any(forbidden in lowered for forbidden in FORBIDDEN_FIELDS):
            raise ValueError(f"Manifest field {field} is not allowed")
    encoded = json.dumps(record, ensure_ascii=False)
    for name, value in os.environ.items():
        upper = name.upper()
        if not value or len(value) < 8:
            continue
        if not any(upper.endswith(suffix) or f"_{suffix}" in upper for suffix in SECRET_ENV_SUFFIXES):
            continue
        if value in encoded:
            raise ValueError("Refusing to write a manifest that contains a credential")


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Replace a JSONL file atomically."""
    for record in records:
        assert_manifest_safe(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
    partial = path.with_name(path.name + ".part")
    partial.write_text(body, encoding="utf-8")
    os.replace(partial, path)


def append_jsonl(path: Path, record: dict) -> None:
    """Replace the manifest with previous lines plus one record, via a temp file."""
    assert_manifest_safe(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    partial = path.with_name(path.name + ".part")
    partial.write_text(existing + line, encoding="utf-8")
    os.replace(partial, path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    records = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} line {line_number} is not valid JSON") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path.name} line {line_number} must be an object")
        records.append(item)
    return records
