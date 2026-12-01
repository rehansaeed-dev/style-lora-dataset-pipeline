"""Send numbered prompts through the Legnext Midjourney API.

Output names match the Discord client: prompt{N}_img0.png, prompt{N}_img1.png, ...
A prompt is skipped when prompt{N}_img0.png is already in the output folder.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from style_pipeline.io_utils import load_env_file, load_numbered_prompts, pending_prompts


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pause", type=float, default=5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def run(args: argparse.Namespace) -> int:
    prompts = load_numbered_prompts(args.prompts)
    pending = pending_prompts(prompts, args.out, args.limit, args.overwrite)
    if args.dry_run:
        for number, text in pending:
            preview = text if len(text) <= 70 else text[:67] + "..."
            print(f"{number}. {preview}")
        print(f"{len(pending)} prompt(s) would be sent")
        return 0
    if not pending:
        print("Nothing to generate.")
        return 0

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
    args.out.mkdir(parents=True, exist_ok=True)
    failures = 0
    for index, (number, text) in enumerate(pending, start=1):
        print(f"[{index}/{len(pending)}] prompt {number}")
        try:
            job = client.midjourney.diffusion(text=text)
            result = client.tasks.wait_for_completion(job.job_id)
            urls = list(result.output.image_urls)
            if not urls:
                failures += 1
                print(f"Prompt {number} returned no images")
            for image_index, url in enumerate(urls):
                destination = args.out / f"prompt{number}_img{image_index}.png"
                if not _download(requests, str(url), destination):
                    failures += 1
        except Exception as exc:
            failures += 1
            print(f"Prompt {number} failed: {exc}")
        if index != len(pending):
            time.sleep(args.pause)
    print(f"Finished with {failures} failure(s)")
    return 1 if failures else 0


def _download(requests, url: str, destination: Path) -> bool:
    for attempt in range(3):
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            with destination.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=8192):
                    handle.write(chunk)
            print(f"Saved {destination.name}")
            return True
        except Exception as exc:
            if attempt == 2:
                print(f"Failed to download {destination.name}: {exc}")
    return False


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
