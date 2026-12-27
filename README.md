# Urdu LLM Fine-Tuning with LoRA

A complete, reproducible pipeline for fine-tuning a small open language model
(Qwen2.5-1.5B-Instruct by default; Llama-3.2-3B-Instruct also supported via
config) on Urdu instruction data using LoRA / QLoRA, aimed at technical
education (DAE subjects) and general legal-awareness questions in Urdu.

The pipeline has two paths:

- **Offline demo path (standard library only, no GPU):** dataset preparation
  and validation, training-config dry-run, prompt-format demo chat, and the
  evaluation metrics. This path runs anywhere Python 3.10+ runs.
- **Real training path (GPU required):** PEFT + TRL supervised fine-tuning
  with 4-bit QLoRA loading, then adapter-based inference.

> **Honest limits:** the bundled dataset is a 60-example **sample** for
> pipeline testing. It is far too small to produce a capable model. A usable
> adapter needs thousands of reviewed Urdu instruction examples. No accuracy
> figures are claimed anywhere in this project; quality must be measured
> with the evaluation plan below after real training.

## Problem

Urdu speakers, especially technical-education (DAE) students, have very few
AI assistants that answer well in Urdu script. Large commercial models are
closed, cost money per request, and are not specialised for local curricula.
Fine-tuning a small open model with LoRA makes a local, low-cost Urdu
assistant feasible on modest hardware: only a small adapter (a few tens of
MB) is trained while the base model stays frozen.

## Architecture

```
data/sample_urdu_instructions.jsonl        (instruction / input / output / category)
        |
        v
scripts/prepare_dataset.py   validate -> dedupe -> shuffle -> train/val split
        |                    -> ChatML-formatted "text" field
        v
data/prepared/train.jsonl , data/prepared/val.jsonl
        |
        v
scripts/train_lora.py        base model (4-bit QLoRA) + LoRA adapter (PEFT)
        |                    supervised fine-tuning (TRL SFTTrainer)
        v
outputs/urdu-lora-adapter/   trained adapter + tokenizer
        |
        +--> scripts/inference_chat.py   interactive Urdu chat
        +--> scripts/evaluate.py         overlap metrics on predictions file
config/training_config.json  single source of truth for all hyperparameters
```

Key design choices:

- **LoRA instead of full fine-tuning:** trains ~0.1-1% of parameters, fits on
  a single consumer GPU (e.g. 16 GB T4 with 4-bit loading for a 1.5B model),
  and the adapter can be swapped per domain (DAE, legal awareness, ...).
- **ChatML format** matches Qwen instruct models, so the fine-tuned model
  keeps a clean system/user/assistant structure.
- **Config-driven:** model, LoRA rank, learning rate, epochs and paths all
  live in `config/training_config.json`; `--dry-run` validates the whole
  setup before any GPU time is spent.

## How to Run

### 1. Offline demo (no GPU, nothing to install)

```bash
cd urdu-llm-finetune
python3 scripts/prepare_dataset.py        # validate + split the sample data
python3 scripts/train_lora.py --dry-run   # validate config + training plan
python3 scripts/inference_chat.py --demo  # prompt format + sample lookup demo
python3 scripts/evaluate.py --self-test   # verify the metric code
```

### 2. Real training (GPU machine)

```bash
pip install -r requirements.txt
python3 scripts/prepare_dataset.py --input data/your_full_dataset.jsonl
python3 scripts/train_lora.py --config config/training_config.json
python3 scripts/inference_chat.py --adapter outputs/urdu-lora-adapter
```

Notes: the base model is downloaded from Hugging Face on first use
(`Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0). Llama models require accepting
Meta's licence and a Hugging Face token. Set `"load_in_4bit": false` in the
config for plain LoRA if GPU memory allows.

### 3. Evaluation

Generate answers for a held-out question set, save them as JSONL with
`reference` and `prediction` fields, then:

```bash
python3 scripts/evaluate.py --predictions outputs/predictions.jsonl
```

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Base model | Qwen2.5-1.5B-Instruct (default) / Llama-3.2-3B-Instruct |
| Fine-tuning | PEFT (LoRA), TRL SFTTrainer, Transformers, Accelerate |
| Quantisation | bitsandbytes 4-bit NF4 (QLoRA) |
| Data | JSONL instruction format, ChatML rendering |
| Demo/eval path | Python standard library only |

## Dataset

`data/sample_urdu_instructions.jsonl` — **sample data, 60 hand-written
examples**, labelled as sample. Categories: DAE engines (15), DAE electrical
(10), DAE civil/mechanical (10), legal awareness Pakistan (15), study/general
(10). Each record: `instruction`, `input` (optional context), `output`,
`category`.

For the real project this must be expanded to at least 2,000-10,000 reviewed
examples. Planned sources: DAE textbook Q&A converted to instruction format,
teacher-written questions, and carefully reviewed translations. Legal
examples are general awareness only and include "consult a lawyer" wording;
the model must not be presented as a legal adviser.

## Evaluation Plan

1. **Automatic overlap metrics** (`scripts/evaluate.py`): token F1, ROUGE-1
   recall, exact match, Urdu-script share of answers, on a held-out test set
   never used in training. These measure similarity to references, not truth.
2. **Base vs fine-tuned comparison:** same 100 held-out Urdu questions to the
   base model and the adapter model; report both scores side by side.
3. **Human rating:** 3 raters score fluency, correctness and helpfulness
   (1-5) on 50 answers; report mean and inter-rater agreement.
4. **Error analysis:** categorise failures (wrong facts, Roman Urdu instead
   of Urdu script, repetition, refusal) and feed fixes back into the dataset.
5. **Perplexity** on the validation split during training (logged by the
   trainer) as a sanity signal only.

No results are reported in this repository because training on the sample
data would not produce meaningful numbers.

## Future Scope

- Expand dataset to 5,000+ reviewed examples across all DAE technologies.
- DPO/preference tuning on human-ranked answer pairs.
- Merge adapter and quantise (GGUF) for CPU inference on student laptops.
- Voice interface: Urdu speech-to-text in, text-to-speech out.
- Retrieval grounding (combine with a RAG system over textbooks) to reduce
  factual errors.
- Roman Urdu input support with Urdu-script output.

## Project Structure

```
urdu-llm-finetune/
├── README.md
├── PROPOSAL.md
├── requirements.txt
├── config/training_config.json
├── data/sample_urdu_instructions.jsonl   (sample data)
├── scripts/
│   ├── prepare_dataset.py
│   ├── train_lora.py
│   ├── inference_chat.py
│   └── evaluate.py
└── outputs/                              (adapter saved here after training)
```
