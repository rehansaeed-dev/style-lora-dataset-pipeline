"""Send numbered prompts through Midjourney on Discord and split each 2x2 grid.

The dataset path saves prompt{N}_img0.png through prompt{N}_img3.png and does
not upscale. Credentials come from the environment, never from source code.

Discord's terms do not allow automating a user account. Use this client only
where you are allowed to, or use the Legnext backend instead.
"""

from __future__ import annotations

import argparse
import io
import random
import re
import time
from pathlib import Path

from style_pipeline.io_utils import load_env_file, load_numbered_prompts, pending_prompts, required_env

API_URL = "https://discord.com/api/v9"
APPLICATION_ID = "936929561302675456"
DATA_ID = "938956540159881230"
DATA_VERSION = "1237876415471554623"


class MidjourneyClient:
    """Small Discord client for Midjourney's /imagine command."""

    def __init__(self, channel_id: str, user_token: str, session_id: str):
        requests = _requests()
        self.channel_id = channel_id
        self.session_id = session_id
        self.client = requests.Session()
        self.client.headers.update({"Authorization": user_token})

        response = self.client.get(f"{API_URL}/channels/{self.channel_id}", timeout=30)
        if response.status_code != 200:
            raise RuntimeError(f"Discord channel lookup failed ({response.status_code}). Check the channel id and token.")
        payload = response.json()
        if "guild_id" not in payload:
            raise RuntimeError("Discord did not return a guild for that channel.")
        self.guild_id = payload["guild_id"]

        me = self.client.get(f"{API_URL}/users/@me", timeout=30)
        if me.status_code != 200:
            raise RuntimeError(f"Discord user lookup failed ({me.status_code}).")
        self.user_id = me.json()["id"]

    def generate(self, prompt: str, options: dict | None = None) -> dict | None:
        prompt = _with_options(prompt.strip(), options or {})
        message = self.imagine(prompt)
        if message is None:
            return None
        attachments = message["raw_message"].get("attachments") or []
        grid_url = attachments[0]["url"] if attachments else None
        return {"message_id": message["id"], "prompt": prompt, "grid_image_url": grid_url, "message": message}

    def imagine(self, prompt: str, attempts: int = 60, pause_seconds: float = 10) -> dict | None:
        response = self.client.post(f"{API_URL}/interactions", json=self._imagine_body(prompt), timeout=30)
        print(f"Imagine request status: {response.status_code}")
        if response.status_code != 204:
            print(f"Imagine was not accepted ({response.status_code}).")
            return None

        time.sleep(5)
        for attempt in range(1, attempts + 1):
            message = self._find_finished_message(prompt)
            if message is not None:
                return message
            print(f"Waiting for the grid ({attempt}/{attempts})")
            time.sleep(pause_seconds)
        print("The grid did not finish in time.")
        return None

    def save_grid(self, grid_url: str, output_dir: Path, prompt_number: int) -> list[Path]:
        """Download a Midjourney 2x2 grid and crop it into four images."""
        image_module = _pillow()
        response = self.client.get(grid_url, timeout=60)
        response.raise_for_status()
        grid = image_module.open(io.BytesIO(response.content))
        output_dir.mkdir(parents=True, exist_ok=True)

        grid_path = output_dir / f"prompt{prompt_number}_grid.png"
        grid.save(grid_path, format="PNG")

        gap = 2
        width, height = grid.size
        tile_width = (width - 3 * gap) // 2
        tile_height = (height - 3 * gap) // 2
        saved: list[Path] = []
        index = 0
        for row in range(2):
            for column in range(2):
                left = column * (tile_width + gap) + gap
                upper = row * (tile_height + gap) + gap
                tile = grid.crop((left, upper, left + tile_width, upper + tile_height))
                path = output_dir / f"prompt{prompt_number}_img{index}.png"
                tile.save(path, format="PNG")
                saved.append(path)
                index += 1
        return saved

    def upscale(self, message: dict, index: int, attempts: int = 20) -> str | None:
        if not 0 <= index <= 3:
            raise ValueError("Upscale index must be from 0 to 3")
        components = message["raw_message"].get("components") or []
        if not components:
            raise RuntimeError("This message has no upscale buttons")
        custom_id = components[0]["components"][index]["custom_id"]
        body = {
            "type": 3,
            "guild_id": self.guild_id,
            "channel_id": self.channel_id,
            "message_flags": 0,
            "message_id": message["id"],
            "application_id": APPLICATION_ID,
            "session_id": self.session_id,
            "data": {"component_type": 2, "custom_id": custom_id},
        }
        self.client.post(f"{API_URL}/interactions", json=body, timeout=30)
        prompt = _prompt_for_match(message["prompt"])
        for _ in range(attempts):
            url = self._find_upscale(prompt)
            if url:
                return url
            time.sleep(3)
        return None

    def _imagine_body(self, prompt: str) -> dict:
        return {
            "type": 2,
            "application_id": APPLICATION_ID,
            "guild_id": self.guild_id,
            "channel_id": self.channel_id,
            "session_id": self.session_id,
            "data": {
                "version": DATA_VERSION,
                "id": DATA_ID,
                "name": "imagine",
                "type": 1,
                "options": [{"type": 3, "name": "prompt", "value": prompt}],
                "application_command": {
                    "id": DATA_ID,
                    "application_id": APPLICATION_ID,
                    "version": DATA_VERSION,
                    "default_member_permissions": None,
                    "type": 1,
                    "nsfw": False,
                    "name": "imagine",
                    "description": "Create images with Midjourney",
                    "dm_permission": True,
                    "options": [
                        {
                            "type": 3,
                            "name": "prompt",
                            "description": "The prompt to imagine",
                            "required": True,
                        }
                    ],
                },
                "attachments": [],
            },
        }

    def _find_finished_message(self, prompt: str) -> dict | None:
        response = self.client.get(f"{API_URL}/channels/{self.channel_id}/messages", timeout=30)
        if response.status_code != 200:
            return None
        messages = response.json()
        if not isinstance(messages, list):
            return None
        for item in messages:
            if _message_is_finished(item, prompt, self.user_id):
                return {"id": item["id"], "prompt": prompt, "raw_message": item}
        return None

    def _find_upscale(self, prompt: str) -> str | None:
        response = self.client.get(f"{API_URL}/channels/{self.channel_id}/messages", timeout=30)
        if response.status_code != 200:
            return None
        messages = response.json()
        if not isinstance(messages, list):
            return None
        needle = f"**{prompt}** - Image"
        for item in messages:
            content = re.sub(r"https?://\S+", "<URL>", item.get("content", ""))
            if content.startswith(needle):
                attachments = item.get("attachments") or []
                if attachments and attachments[0].get("url"):
                    return attachments[0]["url"]
        return None


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompts", required=True, type=Path, help="Numbered prompts.txt")
    parser.add_argument("--out", required=True, type=Path, help="Folder for promptN_img0..3.png")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--aspect", default="1:1")
    parser.add_argument("--version", default="6.1", dest="model_version")
    parser.add_argument("--limit", type=int, default=None, help="Stop after this many pending prompts")
    parser.add_argument("--pause", type=float, default=5, help="Seconds to wait between prompts")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the jobs without calling Discord")


def run(args: argparse.Namespace) -> int:
    prompts = load_numbered_prompts(args.prompts)
    pending = pending_prompts(prompts, args.out, args.limit, args.overwrite)
    if args.dry_run:
        for number, text in pending:
            preview = text if len(text) <= 70 else text[:67] + "..."
            print(f"{number}. {preview}")
            print(f"  -> {args.out / f'prompt{number}_img0.png'} .. img3")
        print(f"{len(pending)} prompt(s) would be sent")
        return 0
    if not pending:
        print("Nothing to generate.")
        return 0

    load_env_file(args.env_file)
    client = MidjourneyClient(
        required_env("DISCORD_CHANNEL_ID"),
        required_env("DISCORD_USER_TOKEN"),
        required_env("DISCORD_SESSION_ID"),
    )
    options = {"ar": args.aspect, "v": args.model_version}
    failures = 0
    for index, (number, text) in enumerate(pending, start=1):
        print(f"[{index}/{len(pending)}] prompt {number}")
        try:
            result = client.generate(text, options)
            if result is None or not result.get("grid_image_url"):
                failures += 1
                print(f"Prompt {number} did not return a grid")
            else:
                saved = client.save_grid(result["grid_image_url"], args.out, number)
                print(f"Saved {len(saved)} images for prompt {number}")
        except Exception as exc:
            failures += 1
            print(f"Prompt {number} failed: {exc}")
        if index != len(pending):
            time.sleep(args.pause)
    print(f"Finished with {failures} failure(s)")
    return 1 if failures else 0


def _with_options(prompt: str, options: dict) -> str:
    resolved = dict(options)
    resolved.setdefault("v", "6.1")
    resolved.setdefault("ar", "1:1")
    if resolved.get("seed") in (None, ""):
        resolved["seed"] = random.randint(0, 4294967295)
    seed = resolved.pop("seed")
    parts = [prompt]
    for key, value in resolved.items():
        if key in {"relax", "fast", "turbo"}:
            parts.append(f"--{key}")
        else:
            parts.append(f"--{key} {value}")
    parts.append(f"--seed {seed}")
    return " ".join(parts)


def _prompt_for_match(prompt: str) -> str:
    prompt = re.sub(r"\s--seed\s\d+", "", prompt)
    prompt = re.sub(r"\s--(?:relax|turbo)\b", "", prompt)
    return re.sub(r"https?://\S+", "<URL>", prompt).strip()


def _message_is_finished(item: dict, prompt: str, user_id: str) -> bool:
    content = item.get("content", "")
    if "%" in content:
        return False
    speed = "fast"
    if "--relax" in prompt:
        speed = "relaxed"
    elif "--turbo" in prompt:
        speed = "turbo"
    if not (content.endswith("(fast)") or content.endswith(f"({speed})")):
        return False
    comparable_prompt = prompt
    comparable_content = content
    if "http" in prompt or "http" in content:
        comparable_prompt = re.sub(r"https?://\S+", "<URL>", prompt)
        comparable_content = re.sub(r"https?://\S+", "<URL>", content)
    return comparable_content.startswith(f"**{comparable_prompt}** - <@{user_id}>")


def _requests():
    try:
        import requests
    except ImportError as exc:
        raise SystemExit("Install requests: pip install -r requirements.txt") from exc
    return requests


def _pillow():
    try:
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("Install Pillow: pip install -r requirements.txt") from exc
    return Image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a prompt file through Midjourney and split each grid.")
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
