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
import json
import random
from datetime import datetime
from pathlib import Path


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
        item = json.loads(line)
        if "text" not in item or "prompt_id" not in item:
            raise ValueError(f"{path}:{line_number} needs prompt_id and text")
        prompts.append(item)
    if not prompts:
        raise ValueError(f"No prompts in {path}")
    return prompts


class LoRARunner:
    def __init__(self, base_model: str, cache_dir: Path, device: str, styles: dict[str, dict]):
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
        self.pipeline = StableDiffusionXLPipeline.from_pretrained(base_model, **model_kwargs).to(self.device)
        self.pipeline.scheduler = EulerDiscreteScheduler.from_config(
            self.pipeline.scheduler.config,
            timestep_spacing="trailing",
        )
        for name, config in styles.items():
            self.pipeline.load_lora_weights(config["checkpointPath"], adapter_name=name)
            print(f"Loaded {name}")

    def generate(
        self,
        prompt: str,
        style_name: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_images: int,
        steps: int,
        guidance: float,
        seed: int,
    ):
        import torch

        config = self.styles[style_name]
        weight = _float_or(config.get("default_weight"), 1.0)
        trigger = config.get("default_trigger_word", "")
        if trigger and trigger.lower() not in {"none", "unknown"} and trigger not in prompt:
            prompt = f"{prompt}, {trigger}"
        if not negative_prompt:
            negative_prompt = config.get("default_negative_prompt", "")

        resolved_seed = seed if seed >= 0 else random.randint(0, 2_147_483_647)
        generator = torch.Generator(device=self.device).manual_seed(resolved_seed)
        self.pipeline.set_adapters([style_name], adapter_weights=[weight])
        print(
            f"{style_name} weight={weight} steps={steps} guidance={guidance} "
            f"seed={resolved_seed} trigger={trigger or '(none)'}"
        )
        return self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_images_per_prompt=num_images,
            guidance_scale=guidance,
            generator=generator,
            num_inference_steps=steps,
        )


def _float_or(value: str | None, fallback: float) -> float:
    try:
        if value is None or str(value).strip().lower() in {"", "unknown"}:
            return fallback
        return float(value)
    except (TypeError, ValueError):
        return fallback


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--registry", required=True, type=Path, help="CSV of style name and checkpoint path")
    parser.add_argument("--prompts", required=True, type=Path, help="JSONL with prompt_id and text")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--styles", nargs="+", default=["all"])
    parser.add_argument("--base-model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "huggingface")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=9.5)
    parser.add_argument("--negative", default="")
    parser.add_argument("--images-per-prompt", type=int, default=1)
    parser.add_argument("--seed", type=int, default=-1, help="Negative seed picks a new seed per image")


def run(args: argparse.Namespace) -> int:
    styles = load_registry(args.registry, args.styles)
    prompts = load_prompt_file(args.prompts)
    args.out.mkdir(parents=True, exist_ok=True)
    runner = LoRARunner(args.base_model, args.cache_dir, args.device, styles)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for style_name in styles:
        for item in prompts:
            result = runner.generate(
                prompt=item["text"],
                style_name=style_name,
                negative_prompt=args.negative,
                width=args.width,
                height=args.height,
                num_images=args.images_per_prompt,
                steps=args.steps,
                guidance=args.guidance,
                seed=args.seed,
            )
            for index, image in enumerate(result.images):
                suffix = f"_im{index}" if args.images_per_prompt > 1 else ""
                destination = args.out / f"{style_name}_{item['prompt_id']}_{stamp}{suffix}.png"
                image.save(destination)
                print(destination.name)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate images with trained style LoRAs on SDXL.")
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
