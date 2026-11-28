---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
license: cc-by-nc-4.0
language:
- en
tags:
- lora
- peft
- qwen2.5
- text-classification
- support-tickets
- it-automation
datasets:
- Tobi-Bueck/customer-support-tickets
metrics:
- accuracy
- f1
---

# TickRoute LoRA Adapter (`Qwen/Qwen2.5-0.5B-Instruct`, `r=16`)

## Model Summary

**TickRoute** is a LoRA/PEFT fine-tuned adapter on top of [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) trained to classify English IT and enterprise customer support tickets into structured JSON containing a **category** (`network`, `access_and_accounts`, `software`, `hardware`, `email`, `other`) and a **priority** (`low`, `medium`, `high`, `critical`).

- **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`494.0M` base parameters)
- **Adapter Architecture:** LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`) on `q_proj`, `k_proj`, `v_proj`, `o_proj`
- **Trainable Parameters:** `2,162,688` (`0.4359%` of `496,195,456` total parameters)
- **License:** `CC-BY-NC-4.0` (Non-Commercial; inherited from the training seed dataset `Tobi-Bueck/customer-support-tickets`)

## Training Data & Preprocessing

- **Corpus:** `3,136` English support tickets (`2,203` train / `465` validation / `468` held-out test), curated from `2,589` (`82.6%`) real tickets in [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (`CC-BY-NC-4.0`) plus `547` (`17.4%`) cluster-isolated enterprise IT paraphrase tickets.
- **Leakage Controls:** Normalized exact SHA-256 deduplication, TF-IDF 1–2-gram seed near-duplicate removal (`>= 0.85`), cluster-grouped stratified `70/15/15` splitting, and cross-split TF-IDF 1–3-gram pruning (`>= 0.80` cosine).

## Training Hyperparameters

| Hyperparameter | Value |
|---|---|
| Base Model | `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16` on Apple Silicon MPS) |
| LoRA Rank / Alpha / Dropout | `r=16`, `lora_alpha=32`, `lora_dropout=0.05` |
| Target Modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Learning Rate / Schedule | `2e-4`, cosine decay, `41` warmup steps (`5%`) |
| Batch Size / Epochs | `8` (`per_device=8`, `grad_accum=1`), `3` epochs (`828` steps) |
| Max Sequence Length | `288` tokens (assistant target-token loss masking only) |
| Early Stopping / Checkpoint | `eval_steps=138`, patience `2`, best `eval_loss = 0.09943` at step `828` |
| Random Seed | `42` |

