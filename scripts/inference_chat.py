#!/usr/bin/env python3
"""Chat with the fine-tuned Urdu model (base model + LoRA adapter).

Modes:
  --demo    Stdlib only. Shows the exact prompt format the model was trained
            on and answers from the sample dataset by keyword lookup, so the
            interface can be tested without a GPU. This is NOT the model.
  (default) Loads base model + adapter with transformers/peft (GPU strongly
            recommended) and runs an interactive chat.

Usage:
    python3 scripts/inference_chat.py --demo
    python3 scripts/inference_chat.py --adapter outputs/urdu-lora-adapter
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = "آپ ایک مددگار اردو معاون ہیں۔ جواب سادہ اور واضح اردو میں دیں۔"


def build_prompt(user_text: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def demo_answer(question: str, dataset_path: Path) -> str:
    """Keyword-overlap lookup over the sample dataset (demo stand-in only)."""
    q_tokens = set(re.findall(r"\w+", question))
    best, best_score = None, 0
    with dataset_path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            score = len(q_tokens & set(re.findall(r"\w+", rec["instruction"])))
            if score > best_score:
                best, best_score = rec, score
    if best is None or best_score == 0:
        return ("(demo) اس سوال کا جواب نمونہ ڈیٹا سیٹ میں نہیں ملا۔ "
                "اصل ماڈل تربیت کے بعد خود جواب دے گا۔")
    return best["output"]


def run_demo(dataset_path: Path) -> int:
    print("DEMO MODE (no model loaded): answers come from keyword lookup in the")
    print("sample dataset. Prompt format shown is the real training format.")
    print("Type a question in Urdu, or 'quit' to exit.\n")
    sample_q = "فور اسٹروک انجن کے چار اسٹروک کے نام اور کام بتائیں۔"
    print("--- Example prompt sent to the model ---")
    print(build_prompt(sample_q))
    print("--- Demo answer ---")
    print(demo_answer(sample_q, dataset_path))
    if not sys.stdin.isatty():
        print("\n(non-interactive stdin: demo example only)")
        return 0
    while True:
        try:
            question = input("\nآپ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"quit", "exit", "ختم"}:
            return 0
        if question:
            print("معاون:", demo_answer(question, dataset_path))


def run_model(base_model: str, adapter: str, max_new_tokens: int) -> int:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print(f"Missing dependency: {exc.name}. Install requirements.txt, "
              "or use --demo for the stdlib interface test.", file=sys.stderr)
        return 2

    adapter_path = Path(adapter)
    if not adapter_path.exists():
        print(f"Adapter not found: {adapter_path}\n"
              "Train first (scripts/train_lora.py on a GPU), or use --demo.",
              file=sys.stderr)
        return 2

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    print("اردو معاون تیار ہے۔ 'quit' لکھ کر بند کریں۔")
    while True:
        try:
            question = input("\nآپ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"quit", "exit", "ختم"}:
            return 0
        if not question:
            continue
        inputs = tokenizer(build_prompt(question), return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                  skip_special_tokens=True)
        print("معاون:", answer.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Stdlib interface demo.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=str(PROJECT_ROOT / "outputs" / "urdu-lora-adapter"))
    parser.add_argument("--dataset",
                        default=str(PROJECT_ROOT / "data" / "sample_urdu_instructions.jsonl"))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.demo:
        return run_demo(Path(args.dataset))
    return run_model(args.base_model, args.adapter, args.max_new_tokens)


if __name__ == "__main__":
    raise SystemExit(main())
