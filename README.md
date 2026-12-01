# Style LoRA dataset pipeline

Engineering workflow for training style LoRAs on SDXL. A private style definition goes in as a template and a reference library. The pipeline writes the prompt set, collects the images, builds the training captions, and runs the finished adapter.

Style templates, reference libraries, images, and weights stay outside this repository. Paths are arguments. `examples/` is a stand-in studio still, so the commands run without a real style. A style folder holds a one-line template with `[placeholders]`, a reference library of allowed fill-ins, the generated prompts, the images, and the caption file.

```
template + reference library
        |
        v
style-pipeline prompts              prompts.txt
        |
        +-- style-pipeline midjourney    raw images, promptN_img0..3.png
        +-- style-pipeline legnext       same filenames, API backend
        |
        v
curate a subset into trainImages/
        |
        v
style-pipeline annotate             metadata.jsonl
        |
        v
SDXL LoRA training          outside this package
        |
        v
style-pipeline infer                images from the trained weights
```

Training itself is not in this package. The private checkpoints match a diffusers SDXL LoRA run. This package writes the caption file that run consumes, and it loads the finished `.safetensors` weights afterward.

## Layout

```
src/style_pipeline/
  library.py         sheet -> referenceLibrary.json
  prompts.py         template + library -> prompts.txt
  midjourney.py      Discord /imagine, then split the 2x2 grid
  legnext_batch.py   same job through the Legnext API
  annotate.py        trainImages + prompts -> metadata.jsonl
  infer.py           SDXL + style LoRA
  check_style.py     folder check that does not print style text
examples/
  demo_style/        stand-in template and library
  library.example.csv
  lora_registry.example.csv
  prompts_test.example.jsonl
```

`style-pipeline check` prints slot names and file counts. It does not print the template, the library text, the prompts, or the images.

## Install

Python 3.10 or newer. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Prompt building and caption files use the standard library. The install above also adds the image backends.

Optional extras:

```bash
pip install -e ".[sheet]"      # .xlsx libraries
pip install -e ".[legnext]"    # Legnext backend
pip install -e ".[infer]"      # local SDXL LoRA inference
```

Copy `.env.example` to `.env` when you reach a backend that needs a key. `.env` is gitignored. The loader reads only the current directory, or the file you pass with `--env-file`. It does not walk parent folders.

## Demo

This writes nine prompts from the stand-in style. Nothing private is read.

```bash
style-pipeline prompts --style-dir examples/demo_style --num-prompts 9 --seed 1
style-pipeline check --style-dir examples/demo_style
```

With three slots or fewer, the default strategy is coverage: each library option is used as evenly as possible. With four or more slots, the default is diversity: each new combination is chosen to differ from the ones already kept. `--strategy coverage` or `--strategy diversity` forces either one. The same seed reproduces the same file.

To build a library from a spreadsheet, use one column per placeholder and one option per cell:

```bash
style-pipeline library --from-sheet examples/library.example.csv --out examples/demo_style/referenceLibrary.json
```

## Generate images

Both backends read `prompts.txt` lines of the form `12. prompt text` and write:

```
rawImages/prompt12_img0.png
rawImages/prompt12_img1.png
rawImages/prompt12_img2.png
rawImages/prompt12_img3.png
```

A prompt is skipped when `promptN_img0.png` is already there, so a stopped batch can be resumed. `--limit` caps how many pending prompts are sent.

Discord client. The grid is cropped with a 2 pixel gutter, which matches the Midjourney 2x2 sheet used for this dataset. Default settings are aspect `1:1` and model version `6.1`. Upscale is available on the client and is not part of the dataset path.

```bash
style-pipeline midjourney --prompts path/to/prompts.txt --out path/to/rawImages --dry-run
style-pipeline midjourney --prompts path/to/prompts.txt --out path/to/rawImages
```

`DISCORD_CHANNEL_ID`, `DISCORD_USER_TOKEN`, and `DISCORD_SESSION_ID` come from the environment. Do not put a user token in source code.

Automating a Discord user account is against the Discord Terms of Service. Keep the token local, and use this client only where you are allowed to. The Legnext command is the API-based path and writes the same filenames:

```bash
style-pipeline legnext --prompts path/to/prompts.txt --out path/to/rawImages
```

It reads `LEGNEXT_API_KEY`.

## Captions

Copy the images you want to train on into `trainImages/`. The filename must stay `promptN_imgM.png` so the caption can be joined back to prompt N.

```bash
style-pipeline annotate --style-dir path/to/style --mode trigger_token_only --trigger yourTrigger_v1.0
style-pipeline annotate --style-dir path/to/style --mode captions
style-pipeline annotate --style-dir path/to/style --mode trigger_token_caption --trigger yourTrigger_v1.0
```

`metadata.jsonl` is one JSON object per line:

```json
{"file_name": "prompt12_img1.png", "text": "yourTrigger_v1.0"}
```

`trigger_token_only` is the caption used for the trained styles. `captions` stores the generation prompt. `trigger_token_caption` stores the token and the prompt together. Point a diffusers image-folder dataset at `trainImages` and this file.

## Inference

The registry CSV needs `styleName` and `checkpointPath`. Relative checkpoint paths are resolved from the CSV's folder. Weights are loaded onto SDXL (`stabilityai/stable-diffusion-xl-base-1.0`) with the fixed fp16 VAE, an Euler scheduler using trailing timesteps, and the adapter weight from the CSV.

Evaluation defaults are 1024x1024, 30 steps, and guidance 9.5. If the prompt does not already contain `default_trigger_word`, it is appended. An empty `--negative` falls back to `default_negative_prompt`.

```bash
style-pipeline infer \
  --registry examples/lora_registry.example.csv \
  --prompts examples/prompts_test.example.jsonl \
  --out outputs \
  --styles studioStillv1
```

Prompt rows are JSONL:

```json
{"prompt_id": "001", "text": "a ceramic bowl on a linen cloth"}
```

`--styles all` runs every row in the registry. `--seed -1` draws a new seed per image and prints it.

## Tests

```bash
python -m unittest discover -s tests -v
```

## What belongs on GitHub

This directory is the piece to publish. Keep the private dataset, style templates, reference libraries, prompt files, images, sample renders, and `.safetensors` weights on Hugging Face or on disk, and pass them in by path.
