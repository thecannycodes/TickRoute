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

## Held-Out Test Set Evaluation (`n = 468`)

Parse failures or invalid enum emissions are penalized as classification errors across all metrics.

| Model | Category Acc | Category Macro-F1 | Priority Acc | Priority Macro-F1 | JSON Parse Rate | MPS Latency (1-ticket) | CPU Latency (1-ticket) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base model, prompted (6-shot) | 47.86% | 0.4492 | 33.12% | 0.2504 | 92.09% | 213.3 ms | 679.0 ms |
| LoRA compact (`r=8`, 1.08M params) | 93.38% | 0.9296 | 51.07% | 0.3799 | 100.00% | 155.6 ms | 470.2 ms |
| **LoRA fine-tuned (`r=16`, Best Rank)** | **95.51%** | **0.9475** | **51.50%** | **0.4269** | **99.36%** | **156.2 ms** | **527.3 ms** |

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_id = "thecannycodes/tickroute-qwen2.5-0.5b-lora"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)
model.eval()

messages = [
    {
        "role": "system",
        "content": (
            "You are an IT support ticket routing classifier. "
            "Classify the ticket into one category (network, access_and_accounts, software, hardware, email, other) "
            "and one priority (low, medium, high, critical). "
            'Respond ONLY with a valid JSON object: {"category": "<category>", "priority": "<priority>"}.'
        ),
    },
    {"role": "user", "content": "Ticket:\nVPN keeps dropping every 20 minutes since this morning, I can't reach the file server."},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=48, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limitations & Risks

1. **Priority Ambiguity Without SLA Context:** Priority macro-F1 (`0.4269`) is significantly lower than category macro-F1 (`0.9475`) because enterprise urgency (`low` vs `medium` vs `high`) depends heavily on customer tier, affected user counts, and SLA deadlines absent from raw ticket text.
2. **Rare Schema Leakage (`0.64%`):** On `3` of `468` held-out tickets (`0.64%`), the fine-tuned model emitted valid JSON with semantically reasonable but out-of-schema categories (`"display"` x2, `"calendar"` x1); production deployments should validate against the enum or enforce constrained JSON decoding.
3. **English-Only & Non-Commercial Scope:** Trained solely on English tickets with `CC-BY-NC-4.0` upstream licensing.

## Source Repository

- **GitHub:** [thecannycodes/TickRoute](https://github.com/thecannycodes/TickRoute)
- **Hugging Face Hub:** [thecannycodes/tickroute-qwen2.5-0.5b-lora](https://huggingface.co/thecannycodes/tickroute-qwen2.5-0.5b-lora)
