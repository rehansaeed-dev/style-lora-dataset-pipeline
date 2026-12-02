"""Load and build a reference library.

A library maps each template placeholder to a list of fill-in strings.
Entries are either plain strings or objects with a "text" field and an id.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def duplicate_library_ids(path: Path) -> list[str]:
    """Return duplicate entry ids. The messages do not include option text."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    seen: dict[str, str] = {}
    problems: list[str] = []
    for slot, entries in data.items():
        if not isinstance(entries, list):
            problems.append(f"Library slot {slot} is not a list")
            continue
        for entry in entries:
            if not isinstance(entry, dict) or not str(entry.get("id", "")).strip():
                continue
            ident = str(entry["id"]).strip()
            if ident in seen:
                problems.append(f"duplicate library id {ident}")
            else:
                seen[ident] = str(slot)
    return problems


def load_library(path: Path) -> dict[str, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path} must be a JSON object of slots")

    options: dict[str, list[str]] = {}
    for key, entries in data.items():
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Slot {key!r} must be a non-empty list")
        texts: list[str] = []
        for entry in entries:
            texts.append(_entry_text(key, entry))
        options[str(key)] = texts
    return options


def _entry_text(key: str, entry: object) -> str:
    if isinstance(entry, str) and entry.strip():
        return entry.strip()
    if isinstance(entry, dict):
        text = str(entry.get("text", "")).strip()
        if text:
            return text
    raise ValueError(f"Slot {key!r} has an entry without text")


def library_from_table(headers: list[str], columns: dict[str, list[str]]) -> dict:
    """Build the id/text library used by the prompt generator."""
    if not headers:
        raise ValueError("The sheet has no columns")
    library: dict[str, list[dict[str, str]]] = {}
    for header in headers:
        values = [value.strip() for value in columns.get(header, []) if value and value.strip()]
        if not values:
            raise ValueError(f"Column {header!r} has no options")
        slug = _slot_slug(header)
        library[header] = [
            {"id": f"{slug}_{index:03d}", "text": text}
            for index, text in enumerate(values, start=1)
        ]
    return library


def write_library(path: Path, library: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(library, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_table(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _read_csv(path)
    if suffix in {".xlsx", ".xlsm"}:
        return _read_xlsx(path)
    raise ValueError(f"Unsupported sheet type: {path.suffix}. Use .csv or .xlsx")


def _read_csv(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no header row")
        headers = [name.strip() for name in reader.fieldnames if name and name.strip()]
        columns = {header: [] for header in headers}
        for row in reader:
            for header in headers:
                columns[header].append((row.get(header) or "").strip())
    return headers, columns


def _read_xlsx(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit('Reading .xlsx needs pandas and openpyxl: pip install -e ".[sheet]"') from exc

    frame = pd.read_excel(path)
    headers = [str(column).strip() for column in frame.columns]
    columns: dict[str, list[str]] = {}
    for header in headers:
        values = []
        for value in frame[header].tolist():
            if value is None or (isinstance(value, float) and str(value) == "nan"):
                values.append("")
            else:
                values.append(str(value).strip())
        columns[header] = values
    return headers, columns


def _slot_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "slot"


def build_from_sheet(sheet: Path, out: Path) -> dict:
    headers, columns = read_table(sheet)
    library = library_from_table(headers, columns)
    write_library(out, library)
    return library


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--from-sheet", required=True, type=Path, help="CSV or xlsx. One column per placeholder.")
    parser.add_argument("--out", required=True, type=Path, help="Where to write referenceLibrary.json")


def run(args: argparse.Namespace) -> int:
    library = build_from_sheet(args.from_sheet, args.out)
    counts = ", ".join(f"{key}={len(values)}" for key, values in library.items())
    print(f"Wrote {args.out} ({counts})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turn a column-per-slot sheet into a reference library.")
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
