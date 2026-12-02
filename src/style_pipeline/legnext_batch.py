"""Supported image backend: the Legnext API.

Files are named prompt{N}_img0.png onward. A prompt is resumed until every
returned image is a valid file. Credentials stay in the environment.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from style_pipeline.batch import run_image_batch
from style_pipeline.io_utils import load_env_file, load_numbered_prompts


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pause", type=float, default=5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", type=Path, default=None)


def run(args: argparse.Namespace) -> int:
    prompts = load_numbered_prompts(args.prompts)
    if args.dry_run:
        return run_image_batch(
            prompts,
            args.out,
            _unavailable,
            backend="legnext",
            model="midjourney",
            revision="api",
            limit=args.limit,
            overwrite=args.overwrite,
            dry_run=True,
            manifest_path=args.manifest,
            accept_short_response=True,
        )

    load_env_file(args.env_file)
    api_key = os.getenv("LEGNEXT_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set LEGNEXT_API_KEY in the environment or in .env")
    try:
        from legnext import Client
    except ImportError as exc:
        raise SystemExit('Install the Legnext client: pip install -e ".[legnext]"') from exc

    requests = _requests()
    client = Client(api_key=api_key)

    def fetch(_number: int, text: str) -> list[bytes]:
        job = client.midjourney.diffusion(text=text)
        result = client.tasks.wait_for_completion(job.job_id)
        blobs = []
        for url in result.output.image_urls:
            response = requests.get(str(url), timeout=30)
            response.raise_for_status()
            blobs.append(response.content)
        if not blobs:
            raise RuntimeError("The API returned no images")
        return blobs

    return run_image_batch(
        prompts,
        args.out,
        fetch,
        backend="legnext",
        model="midjourney",
        revision="api",
        limit=args.limit,
        overwrite=args.overwrite,
        pause=args.pause,
        manifest_path=args.manifest,
        accept_short_response=True,
    )


def _unavailable(_number: int, _text: str) -> list[bytes]:
    raise RuntimeError("dry-run does not fetch images")


def _requests():
    try:
        import requests
    except ImportError as exc:
        raise SystemExit("Install requests: pip install -r requirements.txt") from exc
    return requests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a prompt file through Legnext.")
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
