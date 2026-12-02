"""Run SDXL with one or more style LoRAs.

The registry CSV is the table used at evaluation time. Required columns are
styleName and checkpointPath. Optional columns used here:

default_weight, default_inference_steps, default_guidance_scale,
default_trigger_word, default_negative_prompt

Prompt JSONL rows look like {"prompt_id": "001", "text": "..."}.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from datetime import datetime
from pathlib import Path

from style_pipeline.manifest import append_jsonl, new_run_id, package_versions, sha256_file, sha256_text
from style_pipeline.names import safe_filename_part
from style_pipeline.storage import publish_bytes

APP_DEFAULT_STEPS = 30
APP_DEFAULT_GUIDANCE = 9.5
APP_DEFAULT_WEIGHT = 1.0
APP_DEFAULT_WIDTH = 1024
APP_DEFAULT_HEIGHT = 1024


def load_registry(path: Path, style_names: list[str]) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        styles: dict[str, dict] = {}
        for raw in reader:
            if None in raw:
                raise ValueError(f"{path} has a row with more columns than the header")
            row = {key.strip(): (value or "").strip() for key, value in raw.items() if key}
            name = row.get("styleName", "")
            checkpoint = row.get("checkpointPath", "")
            if not name or not checkpoint:
                continue
            checkpoint_path = Path(checkpoint)
            if not checkpoint_path.is_absolute():
                checkpoint_path = (path.parent / checkpoint_path).resolve()
            row["checkpointPath"] = str(checkpoint_path)
            styles[name] = row

    if not styles:
        raise ValueError(f"No styles with a checkpointPath in {path}")
    if len(style_names) == 1 and style_names[0].lower() == "all":
        return styles
    missing = [name for name in style_names if name not in styles]
    if missing:
        known = ", ".join(styles)
        raise ValueError(f"Styles not in the registry: {', '.join(missing)}. Known: {known}")
    return {name: styles[name] for name in style_names}


def load_prompt_file(path: Path) -> list[dict]:
    prompts = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} line {line_number} is not valid JSON") from exc
        if not isinstance(item, dict) or "text" not in item or "prompt_id" not in item:
            raise ValueError(f"{path.name} line {line_number} needs prompt_id and text")
        prompts.append(item)
    if not prompts:
        raise ValueError(f"No prompts in {path}")
    return prompts


def parse_optional_float(value: str | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    if text.lower() in {"", "unknown"}:
        return None
    return float(text)


def resolve_float(cli_value: float | None, registry_value: str | None, default: float) -> float:
    """CLI override, then the registry cell, then the application default."""
    if cli_value is not None:
        return float(cli_value)
    parsed = parse_optional_float(registry_value)
    if parsed is not None:
        return parsed
    return default


def apply_trigger(prompt: str, trigger: str | None) -> str:
    token = (trigger or "").strip()
    if not token or token.lower() in {"none", "unknown"}:
        return prompt
    if token.lower() in prompt.lower():
        return prompt
    return f"{prompt}, {token}"


def resolve_negative(cli_value: str | None, registry_value: str | None) -> str:
    if cli_value is not None:
        return cli_value
    return registry_value or ""


def resolve_job(style_name: str, row: dict, item: dict, args: argparse.Namespace, seed: int) -> dict:
    prompt = apply_trigger(item["text"], row.get("default_trigger_word"))
    return {
        "style_name": style_name,
        "safe_style": safe_filename_part(style_name, "styleName"),
        "prompt_id": str(item["prompt_id"]),
        "safe_prompt_id": safe_filename_part(item["prompt_id"], "prompt_id"),
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "negative_prompt": resolve_negative(args.negative, row.get("default_negative_prompt")),
        "steps": resolve_float(args.steps, row.get("default_inference_steps"), APP_DEFAULT_STEPS),
        "guidance": resolve_float(args.guidance, row.get("default_guidance_scale"), APP_DEFAULT_GUIDANCE),
        "weight": resolve_float(getattr(args, "weight", None), row.get("default_weight"), APP_DEFAULT_WEIGHT),
        "width": args.width if args.width is not None else APP_DEFAULT_WIDTH,
        "height": args.height if args.height is not None else APP_DEFAULT_HEIGHT,
        "seed": seed,
        "checkpoint": row.get("checkpointPath", ""),
        "images": args.images_per_prompt,
    }


class LoRARunner:
    def __init__(
        self,
        base_model: str,
        cache_dir: Path,
        device: str,
        styles: dict[str, dict],
        revision: str | None = None,
    ):
        import torch
        from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline

        self.styles = styles
        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        if device == "cuda" and self.device == "cpu":
            print("CUDA was requested but is not available. Using CPU.")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        cache_dir.mkdir(parents=True, exist_ok=True)

        vae = AutoencoderKL.from_pretrained(
            "madebyollin/sdxl-vae-fp16-fix",
            cache_dir=cache_dir,
            torch_dtype=dtype,
        )
        model_kwargs = {
            "cache_dir": cache_dir,
            "torch_dtype": dtype,
            "vae": vae,
        }
        if self.device == "cuda":
            model_kwargs["variant"] = "fp16"
        if revision:
            model_kwargs["revision"] = revision
        self.pipeline = StableDiffusionXLPipeline.from_pretrained(base_model, **model_kwargs).to(self.device)
        self.pipeline.scheduler = EulerDiscreteScheduler.from_config(
            self.pipeline.scheduler.config,
            timestep_spacing="trailing",
        )
        for name, config in styles.items():
            self.pipeline.load_lora_weights(config["checkpointPath"], adapter_name=name)
            print(f"Loaded {name}")

    def generate(self, job: dict):
        import torch

        generator = torch.Generator(device=self.device).manual_seed(job["seed"])
        self.pipeline.set_adapters([job["style_name"]], adapter_weights=[job["weight"]])
        print(
            f"{job['style_name']} weight={job['weight']} steps={job['steps']} "
            f"guidance={job['guidance']} seed={job['seed']}"
        )
        return self.pipeline(
            prompt=job["prompt"],
            negative_prompt=job["negative_prompt"],
            width=job["width"],
            height=job["height"],
            num_images_per_prompt=job["images"],
            guidance_scale=job["guidance"],
            generator=generator,
            num_inference_steps=int(job["steps"]),
        )


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--registry", required=True, type=Path, help="CSV of style name and checkpoint path")
    parser.add_argument("--prompts", required=True, type=Path, help="JSONL with prompt_id and text")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--styles", nargs="+", default=["all"])
    parser.add_argument("--base-model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "huggingface")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=APP_DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=APP_DEFAULT_HEIGHT)
    parser.add_argument("--steps", type=int, default=None, help="Overrides the registry and the default of 30")
    parser.add_argument("--guidance", type=float, default=None, help="Overrides the registry and the default of 9.5")
    parser.add_argument("--weight", type=float, default=None, help="Overrides default_weight")
    parser.add_argument("--negative", default=None, help="Overrides default_negative_prompt")
    parser.add_argument("--images-per-prompt", type=int, default=1)
    parser.add_argument("--seed", type=int, default=-1, help="Negative seed picks a new seed per image")
    parser.add_argument("--revision", default=None, help="Model revision recorded in the manifest")
    parser.add_argument("--manifest", type=Path, default=None, help="Defaults to OUT/manifest.jsonl")


def plan_jobs(styles: dict[str, dict], prompts: list[dict], args: argparse.Namespace) -> list[dict]:
    jobs = []
    for style_name, row in styles.items():
        for item in prompts:
            seed = args.seed if args.seed is not None and args.seed >= 0 else random.randint(0, 2_147_483_647)
            jobs.append(resolve_job(style_name, row, item, args, seed))
    return jobs


def output_name(job: dict, stamp: str, index: int) -> str:
    suffix = f"_im{index}" if job["images"] > 1 else ""
    return f"{job['safe_style']}_{job['safe_prompt_id']}_{stamp}{suffix}.png"


def run(args: argparse.Namespace, runner_factory=None) -> int:
    styles = load_registry(args.registry, args.styles)
    prompts = load_prompt_file(args.prompts)
    args.out.mkdir(parents=True, exist_ok=True)
    factory = runner_factory or LoRARunner
    runner = factory(
        args.base_model,
        args.cache_dir,
        args.device,
        styles,
        revision=getattr(args, "revision", None),
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = args.manifest or (args.out / "manifest.jsonl")
    run_id = new_run_id()
    versions = package_versions()
    for job in plan_jobs(styles, prompts, args):
        result = runner.generate(job)
        checkpoint = Path(job["checkpoint"]) if job["checkpoint"] else None
        for index, image in enumerate(result.images):
            destination = args.out / output_name(job, stamp, index)
            payload = io.BytesIO()
            image.save(payload, format="PNG")
            published = publish_bytes(destination, payload.getvalue())
            append_jsonl(
                manifest,
                {
                    "kind": "inference",
                    "run_id": run_id,
                    "backend": "diffusers-sdxl",
                    "model": args.base_model,
                    "revision": args.revision or "unspecified",
                    "prompt_id": job["prompt_id"],
                    "prompt_sha256": job["prompt_sha256"],
                    "seed": job["seed"],
                    "width": job["width"],
                    "height": job["height"],
                    "steps": job["steps"],
                    "guidance": job["guidance"],
                    "lora_weight": job["weight"],
                    "checkpoint_sha256": sha256_file(checkpoint) if checkpoint else None,
                    "package_versions": versions,
                    "output_path": destination.name,
                    "output_sha256": sha256_file(destination) if published else None,
                    "retries": 0,
                    "status": "complete" if published else "failed",
                },
            )
            if not published:
                print(f"Rejected invalid image {destination.name}")
                return 1
            print(destination.name)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate images with trained style LoRAs on SDXL.")
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
