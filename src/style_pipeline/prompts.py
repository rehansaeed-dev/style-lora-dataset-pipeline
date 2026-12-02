"""Fill a style template from a reference library.

Two selection strategies are used:

- coverage: each option inside a slot is used as evenly as possible.
  This is the default when the template has three slots or fewer.
- diversity: pick combinations that differ from the ones already chosen.
  This is the default when the template has more than three slots.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from style_pipeline.io_utils import collapse_template, find_named, placeholders, write_numbered_prompts
from style_pipeline.library import load_library


def generate_prompts(
    template: str,
    library: dict[str, list[str]],
    num_prompts: int,
    strategy: str = "auto",
    seed: int | None = None,
) -> tuple[list[str], str, list[dict[str, str]]]:
    if num_prompts < 1:
        raise ValueError("num_prompts must be at least 1")

    template = collapse_template(template)
    slots = placeholders(template)
    if not slots:
        raise ValueError("Template has no [placeholders]")

    missing = [slot for slot in slots if slot not in library]
    if missing:
        raise ValueError("Template slots missing from the library: " + ", ".join(missing))

    chosen = strategy
    if strategy == "auto":
        chosen = "coverage" if len(slots) <= 3 else "diversity"
    if chosen not in {"coverage", "diversity"}:
        raise ValueError("strategy must be auto, coverage, or diversity")

    rng = random.Random(seed)
    options = {slot: library[slot] for slot in slots}
    if chosen == "coverage":
        combinations = _coverage(options, slots, num_prompts, rng)
    else:
        combinations = _diversity(options, slots, num_prompts, rng)

    prompts = [_fill(template, combination) for combination in combinations]
    return prompts, chosen, combinations


def describe(
    prompts: list[str],
    combinations: list[dict[str, str]],
    template: str,
    library: dict[str, list[str]],
) -> str:
    slots = placeholders(collapse_template(template))
    lines = [f"Prompts: {len(prompts)}", f"Unique: {len(set(prompts))}"]
    for slot in slots:
        used = Counter(combination[slot] for combination in combinations)
        covered = sum(1 for option in library[slot] if used[option])
        lines.append(f"{slot}: {covered}/{len(library[slot])} options used")
    return "\n".join(lines)


def _fill(template: str, values: dict[str, str]) -> str:
    prompt = template
    for key, value in values.items():
        prompt = prompt.replace(f"[{key}]", value)
    return prompt


def _coverage(
    options: dict[str, list[str]],
    slots: list[str],
    num_prompts: int,
    rng: random.Random,
) -> list[dict[str, str]]:
    balanced: dict[str, list[str]] = {}
    for slot in slots:
        values = options[slot]
        base, extra = divmod(num_prompts, len(values))
        pool: list[str] = []
        for index, value in enumerate(values):
            pool.extend([value] * (base + (1 if index < extra else 0)))
        rng.shuffle(pool)
        balanced[slot] = pool

    combinations = [{slot: balanced[slot][index] for slot in slots} for index in range(num_prompts)]
    rng.shuffle(combinations)
    return combinations


def _diversity(
    options: dict[str, list[str]],
    slots: list[str],
    num_prompts: int,
    rng: random.Random,
) -> list[dict[str, str]]:
    pool_size = max(num_prompts * 3, 1000)
    seen: set[tuple[tuple[str, str], ...]] = set()
    for _ in range(pool_size):
        combination = tuple(sorted((slot, rng.choice(options[slot])) for slot in slots))
        seen.add(combination)

    # Sort before shuffling. Iterating a set follows PYTHONHASHSEED.
    pool = [dict(combination) for combination in sorted(seen)]
    rng.shuffle(pool)
    if not pool:
        return [_random_combination(options, slots, rng) for _ in range(num_prompts)]

    selected = [pool.pop(0)]
    while len(selected) < num_prompts and pool:
        best_index = 0
        best_distance = -1
        for index, candidate in enumerate(pool):
            distance = min(_hamming(candidate, previous, slots) for previous in selected)
            if distance > best_distance:
                best_distance = distance
                best_index = index
        selected.append(pool.pop(best_index))

    while len(selected) < num_prompts:
        selected.append(_random_combination(options, slots, rng))
    return selected


def _random_combination(
    options: dict[str, list[str]],
    slots: list[str],
    rng: random.Random,
) -> dict[str, str]:
    return {slot: rng.choice(options[slot]) for slot in slots}


def _hamming(left: dict[str, str], right: dict[str, str], slots: list[str]) -> int:
    return sum(left[slot] != right[slot] for slot in slots)


def resolve_style_inputs(style_dir: Path) -> tuple[Path, Path, Path]:
    template = find_named(style_dir, "StyleTemplate.txt")
    library = find_named(style_dir, "referenceLibrary.json")
    if template is None:
        raise FileNotFoundError(f"No StyleTemplate.txt in {style_dir}")
    if library is None:
        raise FileNotFoundError(f"No referenceLibrary.json in {style_dir}")
    return template, library, style_dir / "prompts.txt"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--style-dir", type=Path, help="Folder with StyleTemplate.txt and referenceLibrary.json")
    parser.add_argument("--template", type=Path, help="Template file. Overrides --style-dir.")
    parser.add_argument("--library", type=Path, help="Library JSON. Overrides --style-dir.")
    parser.add_argument("--out", type=Path, help="Destination. Defaults to prompts.txt inside --style-dir.")
    parser.add_argument("--num-prompts", type=int, default=200)
    parser.add_argument("--strategy", choices=["auto", "coverage", "diversity"], default="auto")
    parser.add_argument("--seed", type=int, default=None)


def run(args: argparse.Namespace) -> int:
    template_path, library_path, out_path = _paths(args)
    template = template_path.read_text(encoding="utf-8")
    library = load_library(library_path)
    prompts, strategy, combinations = generate_prompts(
        template,
        library,
        num_prompts=args.num_prompts,
        strategy=args.strategy,
        seed=args.seed,
    )
    write_numbered_prompts(out_path, prompts)
    print(f"Strategy: {strategy}")
    print(describe(prompts, combinations, template, library))
    print(f"Wrote {out_path}")
    return 0


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.template and args.library:
        if args.out is None:
            raise SystemExit("Pass --out when --template and --library are set.")
        return args.template, args.library, args.out
    if args.style_dir is None:
        raise SystemExit("Pass --style-dir, or both --template and --library.")
    template, library, default_out = resolve_style_inputs(args.style_dir)
    return template, library, args.out or default_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build numbered prompts from a template and a library.")
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
