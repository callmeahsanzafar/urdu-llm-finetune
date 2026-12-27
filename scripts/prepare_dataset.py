#!/usr/bin/env python3
"""Prepare and validate an Urdu instruction dataset (stdlib only).

Reads a JSONL file where each line has: instruction, input, output, category.
Validates every record, removes exact duplicates, shuffles deterministically,
splits into train/validation files, and prints statistics.

Usage:
    python3 scripts/prepare_dataset.py
    python3 scripts/prepare_dataset.py --input data/my_data.jsonl --val-ratio 0.1
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIRED_FIELDS = ("instruction", "output")
URDU_RANGE = re.compile(r"[\u0600-\u06FF]")


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    errors: list[str] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {lineno}: invalid JSON ({exc.msg})")
                continue
            for field in REQUIRED_FIELDS:
                if not str(record.get(field, "")).strip():
                    errors.append(f"line {lineno}: missing/empty '{field}'")
            record.setdefault("input", "")
            record.setdefault("category", "uncategorised")
            records.append(record)
    if errors:
        print("Dataset validation FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        raise SystemExit(1)
    if not records:
        print(f"No records found in {path}", file=sys.stderr)
        raise SystemExit(1)
    return records


def dedupe(records: list[dict]) -> tuple[list[dict], int]:
    seen: set[tuple[str, str]] = set()
    unique: list[dict] = []
    for rec in records:
        key = (rec["instruction"].strip(), rec["output"].strip())
        if key in seen:
            continue
        seen.add(key)
        unique.append(rec)
    return unique, len(records) - len(unique)


def format_chatml(record: dict) -> str:
    """Render one example in ChatML-style format used by Qwen instruct models."""
    user = record["instruction"].strip()
    if str(record.get("input", "")).strip():
        user += "\n\n" + str(record["input"]).strip()
    return (
        "<|im_start|>system\n"
        "آپ ایک مددگار اردو معاون ہیں۔ جواب سادہ اور واضح اردو میں دیں۔<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{record['output'].strip()}<|im_end|>"
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps({**rec, "text": format_chatml(rec)}, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(PROJECT_ROOT / "data" / "sample_urdu_instructions.jsonl"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "prepared"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 <= args.val_ratio < 1.0:
        parser.error("--val-ratio must be in [0, 1)")

    records = load_records(Path(args.input))
    records, removed = dedupe(records)

    rng = random.Random(args.seed)
    rng.shuffle(records)
    n_val = max(1, round(len(records) * args.val_ratio)) if len(records) > 1 else 0
    val, train = records[:n_val], records[n_val:]

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "val.jsonl", val)

    categories = Counter(r["category"] for r in records)
    urdu_chars = sum(len(URDU_RANGE.findall(r["instruction"] + r["output"])) for r in records)
    total_chars = sum(len(r["instruction"]) + len(r["output"]) for r in records)
    avg_len = total_chars / len(records)

    print(f"Input            : {args.input}")
    print(f"Records loaded   : {len(records) + removed}")
    print(f"Duplicates removed: {removed}")
    print(f"Train / Val      : {len(train)} / {len(val)}")
    print(f"Categories       : {dict(sorted(categories.items()))}")
    print(f"Avg chars/example: {avg_len:.0f}")
    print(f"Urdu-script share: {urdu_chars / max(total_chars, 1):.1%} of instruction+output chars")
    print(f"Wrote            : {out_dir / 'train.jsonl'}")
    print(f"Wrote            : {out_dir / 'val.jsonl'}")
    print("\nFirst formatted example (preview):")
    print(format_chatml(train[0])[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
