#!/usr/bin/env python3
"""LoRA / QLoRA fine-tuning for a small open model on Urdu instructions.

Two modes:
  --dry-run   Stdlib only. Validates the config + prepared dataset and prints
              the full training plan. No GPU, torch, or downloads needed.
  (default)   Real training. Requires a CUDA GPU and the packages in
              requirements.txt (torch, transformers, peft, trl, datasets,
              accelerate, and bitsandbytes for 4-bit QLoRA).

Example (real training, on a GPU machine):
    python3 scripts/prepare_dataset.py
    python3 scripts/train_lora.py --config config/training_config.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def validate_config(cfg: dict) -> list[str]:
    """Return a list of problems; empty means the config is usable."""
    problems: list[str] = []
    if not cfg.get("base_model"):
        problems.append("base_model is missing")
    lora = cfg.get("lora", {})
    if not isinstance(lora.get("r"), int) or lora["r"] <= 0:
        problems.append("lora.r must be a positive integer")
    if lora.get("alpha", 0) <= 0:
        problems.append("lora.alpha must be positive")
    if not 0.0 <= lora.get("dropout", 0.0) < 1.0:
        problems.append("lora.dropout must be in [0, 1)")
    if not lora.get("target_modules"):
        problems.append("lora.target_modules must be a non-empty list")
    train = cfg.get("training", {})
    if train.get("epochs", 0) <= 0:
        problems.append("training.epochs must be positive")
    if train.get("per_device_batch_size", 0) <= 0:
        problems.append("training.per_device_batch_size must be positive")
    if train.get("gradient_accumulation_steps", 0) <= 0:
        problems.append("training.gradient_accumulation_steps must be positive")
    if not 0 < train.get("learning_rate", 0) < 0.01:
        problems.append("training.learning_rate looks wrong (expected e.g. 0.0002)")
    if cfg.get("max_seq_length", 0) < 128:
        problems.append("max_seq_length should be at least 128")
    return problems


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return -1
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def dry_run(cfg: dict) -> int:
    problems = validate_config(cfg)
    prepared = PROJECT_ROOT / cfg.get("prepared_dir", "data/prepared")
    n_train = count_jsonl(prepared / "train.jsonl")
    n_val = count_jsonl(prepared / "val.jsonl")
    if n_train < 0:
        problems.append(
            f"prepared training file not found: {prepared / 'train.jsonl'} "
            "(run scripts/prepare_dataset.py first)"
        )

    print("=== DRY RUN: config validation (no GPU / no torch needed) ===")
    print(f"Base model        : {cfg.get('base_model')}")
    print(f"Alternatives      : {', '.join(cfg.get('alternative_base_models', []))}")
    print(f"Max sequence len  : {cfg.get('max_seq_length')}")
    print(f"LoRA              : r={cfg['lora']['r']}, alpha={cfg['lora']['alpha']}, "
          f"dropout={cfg['lora']['dropout']}")
    print(f"Target modules    : {', '.join(cfg['lora']['target_modules'])}")
    t = cfg["training"]
    eff_batch = t["per_device_batch_size"] * t["gradient_accumulation_steps"]
    print(f"Training          : epochs={t['epochs']}, lr={t['learning_rate']}, "
          f"batch={t['per_device_batch_size']}x{t['gradient_accumulation_steps']} "
          f"(effective {eff_batch}), bf16={t['bf16']}")
    print(f"4-bit QLoRA       : {cfg.get('quantization', {}).get('load_in_4bit')}")
    print(f"Prepared data     : train={n_train}, val={n_val}  ({prepared})")
    if n_train > 0:
        steps = (n_train // max(eff_batch, 1) or 1) * t["epochs"]
        print(f"Estimated steps   : ~{steps} optimiser steps on this dataset size")
    print(f"Adapter output    : {cfg.get('output_dir')}")

    if problems:
        print("\nCONFIG PROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nConfig is valid. Real training additionally needs: CUDA GPU + "
          "requirements.txt packages + model download from Hugging Face.")
    print("NOTE: the bundled sample dataset is only for pipeline testing. "
          "Use thousands of quality examples for a usable adapter.")
    return 0


def train(cfg: dict) -> int:
    """Real LoRA training. Heavy imports are lazy so --dry-run stays stdlib."""
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        print(f"Missing training dependency: {exc.name}", file=sys.stderr)
        print("Install with: pip install -r requirements.txt  (GPU machine)", file=sys.stderr)
        print("Or validate the setup first: python3 scripts/train_lora.py --dry-run",
              file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("No CUDA GPU detected. LoRA training of a 1.5B+ model on CPU is "
              "impractically slow; use a GPU (e.g. a free Colab/Kaggle T4).",
              file=sys.stderr)
        return 2

    prepared = PROJECT_ROOT / cfg.get("prepared_dir", "data/prepared")
    dataset = load_dataset(
        "json",
        data_files={"train": str(prepared / "train.jsonl"),
                    "validation": str(prepared / "val.jsonl")},
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if cfg.get("quantization", {}).get("load_in_4bit"):
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **model_kwargs)
    model.config.use_cache = False
    if cfg.get("quantization", {}).get("load_in_4bit"):
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    t = cfg["training"]
    sft_cfg = SFTConfig(
        output_dir=str(PROJECT_ROOT / cfg["output_dir"]),
        num_train_epochs=t["epochs"],
        per_device_train_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=t["learning_rate"],
        warmup_ratio=t["warmup_ratio"],
        weight_decay=t["weight_decay"],
        logging_steps=t["logging_steps"],
        save_strategy=t["save_strategy"],
        bf16=t["bf16"],
        gradient_checkpointing=t["gradient_checkpointing"],
        max_length=cfg["max_seq_length"],
        dataset_text_field="text",
        seed=cfg.get("seed", 42),
        report_to=[],
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(PROJECT_ROOT / cfg["output_dir"]))
    tokenizer.save_pretrained(str(PROJECT_ROOT / cfg["output_dir"]))
    print(f"Adapter saved to {PROJECT_ROOT / cfg['output_dir']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "training_config.json"))
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config + data only (stdlib, no GPU).")
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    return dry_run(cfg) if args.dry_run else train(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
