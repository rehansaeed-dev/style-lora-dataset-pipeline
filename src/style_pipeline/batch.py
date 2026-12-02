"""Resume-aware image batch used by the supported API backend."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from style_pipeline.manifest import append_jsonl, new_run_id, package_versions, sha256_file, sha256_text
from style_pipeline.storage import (
    DEFAULT_IMAGE_COUNT,
    completion_contract,
    image_path,
    is_valid_image,
    missing_indices,
    pending_prompts,
    publish_bytes,
)

FetchImages = Callable[[int, str], list[bytes] | tuple]


def run_image_batch(
    prompts: list[tuple[int, str]],
    output_dir: Path,
    fetch_images: FetchImages,
    *,
    backend: str,
    model: str,
    revision: str,
    expected_count: int = DEFAULT_IMAGE_COUNT,
    limit: int | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    pause: float = 0,
    manifest_path: Path | None = None,
    run_id: str | None = None,
    attempts: int = 3,
    accept_short_response: bool = False,
) -> int:
    manifest = manifest_path or (output_dir / "manifest.jsonl")
    pending = pending_prompts(
        prompts,
        output_dir,
        limit,
        overwrite,
        manifest_path=manifest,
        default_count=expected_count,
    )
    if dry_run:
        for number, text in pending:
            preview = text if len(text) <= 70 else text[:67] + "..."
            needed = missing_indices(
                output_dir, number, manifest_path=manifest, default_count=expected_count
            )
            slots = needed or list(range(expected_count))
            print(f"{number}. {preview}")
            print("  missing: " + ", ".join(str(index) for index in slots))
        print(f"{len(pending)} prompt(s) would be sent")
        return 0
    if not pending:
        print("Nothing to generate.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or new_run_id()
    versions = package_versions()
    failures = 0
    for index, (number, text) in enumerate(pending, start=1):
        print(f"[{index}/{len(pending)}] prompt {number}")
        contract = None if overwrite else completion_contract(manifest, number)
        if overwrite:
            needed = set(range(expected_count))
        else:
            needed = set(
                missing_indices(
                    output_dir, number, manifest_path=manifest, default_count=expected_count
                )
            )
        status, used_attempts, saved, details = _fetch_with_retries(
            fetch_images,
            output_dir,
            number,
            text,
            needed,
            set(range(expected_count)),
            attempts,
            contract=contract,
            overwrite=overwrite,
            accept_short_response=accept_short_response,
        )
        if status != "complete":
            failures += 1
        _write_generation_record(
            manifest,
            run_id=run_id,
            backend=backend,
            model=model,
            revision=revision,
            prompt_number=number,
            prompt_text=text,
            versions=versions,
            attempts=used_attempts,
            status=status,
            output_dir=output_dir,
            saved_indices=saved,
            details=details,
        )
        if index != len(pending) and pause:
            time.sleep(pause)
    print(f"Finished with {failures} failure(s)")
    return 1 if failures else 0


def _fetch_with_retries(
    fetch_images: FetchImages,
    output_dir: Path,
    number: int,
    text: str,
    needed: set[int],
    span: set[int],
    attempts: int,
    *,
    contract: list[int] | None,
    overwrite: bool,
    accept_short_response: bool,
) -> tuple[str, int, list[int], dict]:
    saved: list[int] = []
    details: dict = {}
    used_attempts = 0
    for attempt in range(1, attempts + 1):
        used_attempts = attempt
        try:
            blobs, details = _unpack_fetch(fetch_images(number, text))
        except Exception as exc:
            print(f"Prompt {number} attempt {attempt} failed: {type(exc).__name__}")
            continue
        saved = _store_missing(output_dir, number, blobs, needed, overwrite=overwrite)
        if contract is not None:
            required = set(contract)
        elif accept_short_response and blobs:
            required = set(range(len(blobs)))
        else:
            required = set(needed)
        if required and not _invalid(output_dir, number, required):
            recorded = required if contract is not None or (accept_short_response and blobs) else span
            return "complete", used_attempts, _valid_indices(output_dir, number, recorded), details
    if contract is not None:
        return "failed", used_attempts, list(contract), details
    if needed and not _invalid(output_dir, number, needed):
        return "complete", used_attempts, _valid_indices(output_dir, number, span), details
    return "failed", used_attempts, saved, details


_FETCH_DETAILS = ("seed", "width", "height", "steps", "guidance", "lora_weight")


def _unpack_fetch(payload: list[bytes] | tuple) -> tuple[list[bytes], dict]:
    if isinstance(payload, tuple):
        blobs, info = payload
        if not isinstance(info, dict):
            raise TypeError("fetch details must be a dict")
        return list(blobs), {key: info[key] for key in _FETCH_DETAILS if key in info}
    return list(payload), {}


def _valid_indices(output_dir: Path, number: int, indices: set[int]) -> list[int]:
    return [index for index in sorted(indices) if is_valid_image(image_path(output_dir, number, index))]


def _invalid(output_dir: Path, number: int, indices: set[int]) -> list[int]:
    return [index for index in sorted(indices) if not is_valid_image(image_path(output_dir, number, index))]


def _store_missing(
    output_dir: Path,
    number: int,
    blobs: list[bytes],
    needed: set[int],
    *,
    overwrite: bool,
) -> list[int]:
    saved: list[int] = []
    for index, blob in enumerate(blobs):
        destination = image_path(output_dir, number, index)
        if index not in needed:
            if is_valid_image(destination):
                saved.append(index)
            continue
        if is_valid_image(destination) and not overwrite:
            saved.append(index)
            continue
        if publish_bytes(destination, blob):
            saved.append(index)
            print(f"Saved {destination.name}")
        else:
            print(f"Rejected invalid image for prompt {number} index {index}")
    return saved


def _write_generation_record(
    manifest: Path,
    *,
    run_id: str,
    backend: str,
    model: str,
    revision: str,
    prompt_number: int,
    prompt_text: str,
    versions: dict[str, str],
    attempts: int,
    status: str,
    output_dir: Path,
    saved_indices: list[int],
    details: dict,
) -> None:
    outputs = []
    for index in saved_indices:
        path = image_path(output_dir, prompt_number, index)
        if not is_valid_image(path):
            continue
        outputs.append(
            {
                "index": index,
                "path": path.name,
                "sha256": sha256_file(path),
            }
        )
    declared = list(saved_indices)
    if status == "complete":
        declared = [item["index"] for item in outputs]
    append_jsonl(
        manifest,
        {
            "kind": "generation",
            "run_id": run_id,
            "backend": backend,
            "model": model,
            "revision": revision,
            "prompt_id": prompt_number,
            "prompt_sha256": sha256_text(prompt_text),
            "seed": details.get("seed"),
            "width": details.get("width"),
            "height": details.get("height"),
            "steps": details.get("steps"),
            "guidance": details.get("guidance"),
            "lora_weight": details.get("lora_weight"),
            "checkpoint_sha256": None,
            "output_indices": declared,
            "outputs": outputs,
            "retries": max(attempts - 1, 0),
            "attempts": attempts,
            "status": status,
            "package_versions": versions,
        },
    )
