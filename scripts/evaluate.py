#!/usr/bin/env python3
"""Evaluate model answers against reference answers (stdlib only).

Input: a JSONL predictions file, one record per line:
    {"instruction": "...", "reference": "...", "prediction": "..."}

Metrics reported (all computed here, no external libraries):
  - Token-level F1 (word overlap between prediction and reference)
  - ROUGE-1 recall (share of reference words present in the prediction)
  - Exact-match rate
  - Average prediction length in words
  - Urdu-script share of predictions (checks the model answers in Urdu)

These are surface-overlap metrics. They do NOT measure factual correctness;
pair them with human rating (see README evaluation plan).

Usage:
    python3 scripts/evaluate.py --predictions outputs/predictions.jsonl
    python3 scripts/evaluate.py --self-test   # sanity check of the metric code
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
URDU_RE = re.compile(r"[\u0600-\u06FF]")


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = Counter(tokens(prediction)), Counter(tokens(reference))
    if not pred or not ref:
        return 0.0
    overlap = sum((pred & ref).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def rouge1_recall(prediction: str, reference: str) -> float:
    pred, ref = Counter(tokens(prediction)), Counter(tokens(reference))
    if not ref:
        return 0.0
    return sum((pred & ref).values()) / sum(ref.values())


def urdu_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if URDU_RE.match(c)) / len(letters)


def evaluate(records: list[dict]) -> dict:
    n = len(records)
    return {
        "examples": n,
        "token_f1": sum(token_f1(r["prediction"], r["reference"]) for r in records) / n,
        "rouge1_recall": sum(rouge1_recall(r["prediction"], r["reference"]) for r in records) / n,
        "exact_match": sum(r["prediction"].strip() == r["reference"].strip() for r in records) / n,
        "avg_prediction_words": sum(len(tokens(r["prediction"])) for r in records) / n,
        "urdu_script_share": sum(urdu_share(r["prediction"]) for r in records) / n,
    }


def load_predictions(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            rec = json.loads(line)
            for field in ("reference", "prediction"):
                if field not in rec:
                    print(f"line {lineno}: missing '{field}'", file=sys.stderr)
                    raise SystemExit(1)
            records.append(rec)
    if not records:
        print(f"No records in {path}", file=sys.stderr)
        raise SystemExit(1)
    return records


def self_test() -> int:
    """Verify metric code: reference-as-prediction must score 1.0.
    This checks the evaluator only; it is NOT a model score."""
    dataset = PROJECT_ROOT / "data" / "sample_urdu_instructions.jsonl"
    records = []
    with dataset.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            records.append({"instruction": rec["instruction"],
                            "reference": rec["output"],
                            "prediction": rec["output"]})
    scores = evaluate(records)
    print("SELF-TEST (prediction = reference; verifies metric code only,")
    print("           this is NOT a model quality score):")
    for key, value in scores.items():
        print(f"  {key:22s} {value}")
    assert abs(scores["token_f1"] - 1.0) < 1e-9
    assert abs(scores["exact_match"] - 1.0) < 1e-9
    print("Self-test passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", help="JSONL with reference+prediction fields.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if not args.predictions:
        parser.error("give --predictions FILE or --self-test")

    scores = evaluate(load_predictions(Path(args.predictions)))
    print(f"Evaluated {scores['examples']} examples")
    print(f"  Token F1          : {scores['token_f1']:.4f}")
    print(f"  ROUGE-1 recall    : {scores['rouge1_recall']:.4f}")
    print(f"  Exact match       : {scores['exact_match']:.4f}")
    print(f"  Avg answer words  : {scores['avg_prediction_words']:.1f}")
    print(f"  Urdu-script share : {scores['urdu_script_share']:.1%}")
    print("Reminder: overlap metrics do not prove factual correctness; "
          "add human rating before claiming quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
