# Final Year Project Proposal

## Title

**Urdu Instruction Fine-Tuning of a Small Open Language Model Using LoRA for
Technical Education Assistance**

| Item | Detail |
|---|---|
| Degree programme | BS Artificial Intelligence |
| Semester | 8th |
| Project type | Applied machine learning / NLP |
| Student name | ______________________ |
| Roll number | ______________________ |
| Supervisor | ______________________ |

## Abstract

Most AI assistants perform poorly in Urdu script and know nothing about
local technical curricula such as DAE (Diploma of Associate Engineering)
subjects. This project fine-tunes a small open language model
(Qwen2.5-1.5B-Instruct) on Urdu instruction data covering DAE engines,
electrical, civil/mechanical topics and general legal awareness, using
Low-Rank Adaptation (LoRA) with 4-bit quantised loading (QLoRA). LoRA trains
only a small adapter while the base model remains frozen, making training
feasible on a single consumer GPU. The deliverable is a complete pipeline:
dataset preparation and validation, config-driven training, interactive
Urdu chat inference, and an evaluation suite combining automatic overlap
metrics with human rating. The expected outcome is an Urdu assistant that
answers curriculum questions in clear Urdu script, plus a measured
comparison against the unfine-tuned base model. A 60-example sample dataset
is included for pipeline development; the full project expands this to
several thousand reviewed examples.

**Keywords:** Urdu NLP, large language models, LoRA, QLoRA, instruction
tuning, PEFT, technical education

## Problem Statement

DAE and other Urdu-medium students cannot easily get concept explanations in
their own language from existing AI tools: answers often come in English or
Roman Urdu, use wrong terminology, or require paid subscriptions and
internet access. Training a language model from scratch is impossible at
undergraduate scale, but parameter-efficient fine-tuning of a small open
model is realistic and has not been systematically applied to Urdu technical
education content.

## Objectives

1. Build a validated Urdu instruction dataset (instruction/input/output) for
   DAE technical subjects and general legal awareness.
2. Implement a reproducible LoRA/QLoRA fine-tuning pipeline for a small open
   model, driven by a single configuration file.
3. Provide an interactive Urdu chat interface using the trained adapter.
4. Evaluate the fine-tuned model against the base model using automatic
   metrics and human rating, with honest error analysis.
5. Document hardware requirements and cost so the approach can be repeated
   by other students and institutes.

## Scope

**In scope:** dataset preparation tooling; LoRA training pipeline; inference
chat; evaluation scripts; one base model family (Qwen, with Llama as a
config alternative); Urdu-script text input/output; DAE + legal-awareness
domains.

**Out of scope:** training a model from scratch; speech input/output;
production deployment/hosting; legal advice (legal content is general
awareness only); languages other than Urdu (English terms inside Urdu
answers are acceptable).

## Methodology

1. **Dataset creation:** collect DAE textbook questions and teacher-written
   Q&A; convert to instruction JSONL; review for correctness and Urdu-script
   quality; deduplicate; split 90/10 train/validation with a fixed seed.
   A 60-example sample set is used to develop and test the pipeline first.
2. **Formatting:** render examples in ChatML format with an Urdu system
   prompt so the model learns consistent assistant behaviour.
3. **Fine-tuning:** load the base model in 4-bit (NF4) and attach LoRA
   adapters (rank 16, alpha 32, all attention + MLP projections). Train with
   supervised fine-tuning for 3 epochs, effective batch size 16, learning
   rate 2e-4 with cosine decay, bf16 precision, gradient checkpointing.
4. **Inference:** load base model + adapter and generate answers with
   sampling (temperature 0.7, top-p 0.9) in an interactive chat script.
5. **Evaluation:** token F1, ROUGE-1 recall, exact match and Urdu-script
   share on held-out questions; base-vs-tuned comparison; human rating of
   fluency/correctness/helpfulness by three raters; categorised error
   analysis.
6. **Iteration:** fix dominant error categories by adding/correcting dataset
   examples and retraining; tune LoRA rank and epochs if time permits.

## Timeline (16 weeks)

| Weeks | Milestone |
|---|---|
| 1-2 | Literature review (LoRA, QLoRA, Urdu NLP); environment setup; pipeline skeleton with sample data |
| 3-5 | Dataset expansion and review (target 2,000+ examples); preparation tooling finalised |
| 6-7 | First training run; inference chat working; fix formatting/data bugs |
| 8-9 | Hyperparameter trials (rank, epochs, learning rate); second training run |
| 10-11 | Evaluation: automatic metrics, base-vs-tuned comparison, human rating |
| 12-13 | Error analysis and targeted dataset fixes; final training run |
| 14 | Documentation, user guide, demo preparation |
| 15-16 | Thesis/report writing and final defence preparation |

## Expected Outcomes

- A working Urdu assistant (base model + LoRA adapter) answering DAE and
  general questions in Urdu script.
- A reusable, documented fine-tuning pipeline that runs its data/config/
  evaluation stages on any machine and training on one consumer GPU.
- A reviewed Urdu instruction dataset for technical education.
- A measured evaluation report comparing base and fine-tuned models,
  including failure categories — reported honestly, whatever the numbers.
- Skills demonstration in LLM fine-tuning, dataset engineering and NLP
  evaluation suitable for industry roles.

## Risks and Mitigation

| Risk | Mitigation |
|---|---|
| GPU access limited | QLoRA on 1.5B model fits free-tier T4 GPUs; pipeline stages before training need no GPU |
| Dataset too small / low quality | Start with sample for pipeline; teacher review; report dataset size limits honestly |
| Model gives wrong technical/legal facts | Human correctness rating; legal answers carry "consult a lawyer" wording; scope stated as study aid, not authority |
| Base model licence restrictions | Default Qwen2.5 (Apache-2.0); Llama only as optional alternative |

## References (indicative)

1. Hu, E. J. et al. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR 2022.
2. Dettmers, T. et al. "QLoRA: Efficient Finetuning of Quantized LLMs." NeurIPS 2023.
3. Qwen Team. "Qwen2.5 Technical Report." 2024.
4. Touvron, H. et al. "Llama 2: Open Foundation and Fine-Tuned Chat Models." 2023.
5. Wei, J. et al. "Finetuned Language Models Are Zero-Shot Learners." ICLR 2022.
