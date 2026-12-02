# Style LoRA dataset pipeline

Reproducible dataset workflow for evaluating a style LoRA on SDXL. Version 0.1.0. The command-line API is still changing.

The package builds a prompt set from a template and a reference library, collects images through a resumable backend, writes a Diffusers ImageFolder caption file, and can run a finished SDXL LoRA. **LoRA training is not in this package.** Train elsewhere, then point `style-pipeline infer` at the `.safetensors` file.

Style templates, reference libraries, images, and weights stay outside this repository. `examples/demo_style` is a synthetic stand-in (a mug, a notebook, and an apple). It is the only example this repo ships.

## Problem

A style dataset is only useful if the same inputs produce the same prompt file, a stopped image batch can continue without treating a broken file as finished, and a later evaluation can say which seed, checkpoint, and settings made each image. This repository is that control plane. It does not train the adapter and it does not ship a private style.

## Architecture

```
template + reference library
        |
        v
style-pipeline prompts          prompts.txt
        |
        v
style-pipeline legnext          raw images, promptN_img0..png
        |                       (Discord client is experimental)
        v
human curation into trainImages/
        |
        v
style-pipeline annotate         trainImages/metadata.jsonl
        |
        v
SDXL LoRA training              external
        |
        v
style-pipeline infer            images + manifest.jsonl
```

`style-pipeline check` reads a folder and reports structural problems. It prints counts and slot names. It does not print template text, library entries, prompts, or captions.

## Artifact lifecycle

| Artifact | Where it lives | Produced by |
| --- | --- | --- |
| `StyleTemplate.txt`, `referenceLibrary.json` | a private style folder, passed by path | you |
| `prompts.txt` | that folder, or `--out` | `prompts` |
| `promptN_imgM.png` | the output directory | `legnext` (or the experimental Discord client) |
| `manifest.jsonl` | beside those images, or `--manifest` | generation and inference |
| `trainImages/metadata.jsonl` | beside the training images | `annotate` |
| `.safetensors` | outside this repo | an external trainer |
| evaluation images | `--out` | `infer` |

Generation writes each download to `name.part`, opens it with Pillow, and renames it onto the final name only after it decodes. A crash leaves the partial file, not a truncated final image. A prompt is complete only when every index in its expected set decodes. The expected set is `0..3` unless the latest complete generation record lists a shorter `output_indices`. That shorter set can be established only by the first successful generation. A repair keeps it, even when a later response is shorter. A listed file that is missing or corrupt keeps the prompt incomplete, and a later failed record does not erase the contract. Resume fills those indexes and leaves valid files in place.

## Reproducibility

- Prompt generation uses `random.Random(seed)`. The diversity strategy sorts its candidate pool before shuffling, so the file does not depend on `PYTHONHASHSEED` or set order. The same seed and the same template and library produce the same prompt bytes in a new process.
- When the requested count is larger than the number of unique combinations, later lines are extra draws. The unique count cannot exceed the size of the library.
- Inference settings resolve in this order: explicit CLI flag, then the registry cell, then the application default. Defaults are 30 steps, guidance 9.5, LoRA weight 1.0, and 1024×1024. `--steps` and `--guidance` are optional. Leaving them unset does not wipe a registry value.
- Trigger-token detection is case-insensitive. A token already present is not appended twice.
- `styleName` and `prompt_id` are checked before they become filenames. Empty values, slashes, and `..` are rejected.
- Each generation and inference attempt appends one JSONL record by writing a sibling `.part` file and replacing the manifest. Records store a prompt hash, not the prompt text. They store the checkpoint hash when the file is present, not a copy of the weights.
- Seeds chosen by the experimental Discord client are recorded. The Legnext client in this package does not send a seed, so that field is null. `--seed -1` on `infer` draws a seed per image and records the value that was used.
- `--revision` is recorded and, when set, passed to the SDXL loader. The default record says `unspecified` rather than pretending the model was pinned.

Package versions written into a manifest are the installed copies of this package, Pillow, requests, and, when present, torch, diffusers, and transformers. Credential-like environment values are not copied. A record is refused if it contains a long environment value whose name looks like a token, key, secret, password, or session.

## What is tested here, and what is external

| Piece | In this repo | Needs credentials, network, or a GPU |
| --- | --- | --- |
| Prompt generation and seed replay | tested | no |
| Resume, corrupt files, failed downloads, retries | tested with local bytes | no |
| Registry precedence, trigger matching, filename checks | tested | no |
| Inference manifest write | tested with a fake runner | no |
| Dataset checker and caption matching | tested | no |
| Legnext API calls | implemented, not called in tests | API key and network |
| Discord user-account client | experimental, dry-run tested only | user token; not recommended |
| SDXL inference | implemented | GPU or CPU, a model download, and a weight file |
| LoRA training | not included | an external trainer |

## Validation rules

`style-pipeline annotate` refuses an image whose name is not `promptN_imgM` or whose prompt id is missing from `prompts.txt`. `--allow-missing` skips those images instead. The default output is `trainImages/metadata.jsonl`, next to the images, which is the Diffusers ImageFolder layout. `file_name` is the basename.

`style-pipeline check` fails the process when it finds any of these:

- an unreadable image, or an image whose width or height is not positive
- a duplicate library id
- a prompt line that is not `N. text`, or a repeated prompt id
- JSONL that is not one object per line
- a metadata row with an empty caption, a repeated file name, a path separator, or no matching image
- an image with no metadata row
- `metadata.jsonl` stored outside `trainImages/`
- missing template, library, or prompts file

The checker does not echo the rejected line, the caption, or the library text.

## Example manifest

`examples/manifest.example.jsonl` shows the field names. The prompt hash is the SHA-256 of the public sentence `a ceramic bowl on a linen cloth`. Angle-bracket values are placeholders: a real run stores the hex digest of the file it wrote. The prompt string is not a field.

```json
{"kind":"generation","run_id":"example-run","backend":"legnext","model":"midjourney","revision":"api","prompt_id":1,"prompt_sha256":"beb03cca17f30d3338bee2cc43a1b02d64409601e06e26ad1db27cdb6d0be714","seed":null,"width":null,"height":null,"steps":null,"guidance":null,"lora_weight":null,"checkpoint_sha256":null,"output_indices":[0],"outputs":[{"index":0,"path":"prompt1_img0.png","sha256":"<sha256 of that file>"}],"retries":0,"attempts":1,"status":"complete"}
```

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Optional extras:

```bash
pip install -e ".[sheet]"      # .xlsx libraries
pip install -e ".[legnext]"    # Legnext client
pip install -e ".[infer]"      # local SDXL LoRA inference
```

Copy `.env.example` to `.env` only on a machine that will call a backend. `.env` is gitignored. The loader reads the current directory, or the file passed with `--env-file`. It does not walk parent folders.

## Demo

```bash
style-pipeline prompts --style-dir examples/demo_style --num-prompts 9 --seed 1
style-pipeline check --style-dir examples/demo_style
```

Three slots or fewer use coverage: each library option is used as evenly as possible. Four or more slots use diversity. `--strategy coverage` or `--strategy diversity` forces one of them.

```bash
style-pipeline library --from-sheet examples/library.example.csv --out examples/demo_style/referenceLibrary.json
```

No documentation image is shipped. A synthetic, redistributable image may be added later under `docs/assets/demo/` only.

## Generate images

The supported command is Legnext. It reads `LEGNEXT_API_KEY` and writes `promptN_imgM.png`. The API may return fewer than four images. The first successful manifest may list that shorter set, and resume then expects those indexes for as long as they still decode. A later short response cannot drop an index from that set.

```bash
style-pipeline legnext --prompts path/to/prompts.txt --out path/to/rawImages --dry-run
style-pipeline legnext --prompts path/to/prompts.txt --out path/to/rawImages
```

`style-pipeline midjourney` is experimental and unsupported. It automates a Discord user account, which is against the Discord Terms of Service, and it prints that warning before doing anything. Use it only where you already have permission to drive that account. Dry-run does not read credentials.

```bash
style-pipeline midjourney --prompts path/to/prompts.txt --out path/to/rawImages --dry-run
```

`--limit` caps how many incomplete prompts are sent. `--overwrite` replaces valid files as well.

## Captions

Keep the filename `promptN_imgM.png` so the caption can be joined back to prompt N.

```bash
style-pipeline annotate --style-dir path/to/style --mode trigger_token_only --trigger yourTrigger_v1.0
style-pipeline annotate --style-dir path/to/style --mode captions
style-pipeline annotate --style-dir path/to/style --mode trigger_token_caption --trigger yourTrigger_v1.0
```

`trigger_token_only` writes the token. `captions` writes the generation prompt. `trigger_token_caption` writes the token and the prompt. Point a Diffusers `imagefolder` dataset at `trainImages/`.

## Inference

The registry CSV needs `styleName` and `checkpointPath`. Relative checkpoint paths are resolved from the CSV's folder. Optional columns are `default_weight`, `default_inference_steps`, `default_guidance_scale`, `default_trigger_word`, and `default_negative_prompt`.

The loader uses SDXL (`stabilityai/stable-diffusion-xl-base-1.0`), the fixed fp16 VAE, and an Euler scheduler with trailing timesteps. This path downloads the base model on first use. Tests do not download it.

```bash
style-pipeline infer \
  --registry examples/lora_registry.example.csv \
  --prompts examples/prompts_test.example.jsonl \
  --out outputs \
  --styles studioStillv1 \
  --seed 5
```

`--styles all` runs every registry row that has a checkpoint. `--steps 20` overrides both the registry and the default.

## Tests and CI

```bash
ruff check src tests
python -m unittest discover -s tests -v
```

`.github/workflows/ci.yml` runs those commands on Python 3.10, 3.11, and 3.12. No test needs a credential, a network call, a model download, or a GPU. The determinism test starts a second Python process with a different `PYTHONHASHSEED`. This change is local until it is pushed, so GitHub has not run the new workflow yet.

## Security and privacy

- Do not commit `.env`, tokens, images, weights, or private prompt files. `.gitignore` excludes them. `docs/assets/demo/` is the only image path that may be tracked, and only for synthetic assets.
- Manifests store hashes and public settings. They do not store prompt text, authorization headers, or environment values.
- The checker and the prompt parser report a filename and a line number, not the contents of the line.
- The Discord client reads a user token from the environment at call time. Dry-run does not.

## Limitations

- Training, caption scoring, and dataset deduplication beyond the checker are out of scope.
- Legnext and Discord are not executed by the tests. Their request code can still break when the vendor changes.
- A generation manifest does not record a seed for Legnext, because this client does not send one.
- Inference reproducibility still depends on the base-model revision, the GPU stack, and the external weight file. Pass `--revision` with a commit id when you need a pin. This package does not lock the diffusers or torch versions beyond the minimum in `pyproject.toml`.
- This project is released under the MIT license. Copyright Rehan Saeed. See `LICENSE`.

## Layout

```
src/style_pipeline/
  prompts.py         template + library -> prompts.txt
  library.py         sheet -> referenceLibrary.json
  batch.py           resume, atomic writes, generation manifest
  legnext_batch.py   supported image API
  midjourney.py      experimental Discord client
  annotate.py        trainImages/metadata.jsonl
  check_style.py     privacy-safe folder check
  infer.py           SDXL LoRA evaluation
examples/demo_style/ synthetic template, library, and prompts
```
