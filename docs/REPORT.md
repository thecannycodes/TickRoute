# TickRoute Technical Report: LoRA Fine-Tuning of Qwen2.5-0.5B-Instruct for Support Ticket Routing

## 1. Problem Framing & Motivation

Automated enterprise IT service desk triage requires mapping incoming unstructured support requests onto two structured routing dimensions simultaneously: a **functional queue category** (`network`, `access_and_accounts`, `software`, `hardware`, `email`, `other`) and an **operational priority** (`low`, `medium`, `high`, `critical`), returned in a machine-parseable JSON payload.

While prompted small language models (`0.5B` parameters) offer attractive edge/on-premise latency, zero-training few-shot prompting struggles with strict schema adherence and imbalanced domain boundaries. In this work, we evaluate supervised LoRA/PEFT fine-tuning of `Qwen/Qwen2.5-0.5B-Instruct` against a 6-shot prompted baseline under strict schema-penalized evaluation, perform a rank ablation across `r ∈ {4, 8, 16, 32}`, benchmark single-ticket CPU and Apple Silicon GPU (MPS) latency, and audit 20 held-out misclassifications.

---

## 2. Dataset Curation, Quality Audit & Leakage Prevention

Starting from [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (`CC-BY-NC-4.0`), we filtered English tickets (`23,748` unique rows across the v4 and v5 splits) using text-grounded domain and urgency guards so labels reflect ticket content rather than noisy upstream tags alone. Because the public dataset contains only `42` genuine IT email-client tickets and omits explicit `critical` labels, we augmented underrepresented IT workflows (`email`, `access_and_accounts`, `hardware`, concise `network`/`software`/`other`) with `547` cluster-isolated enterprise paraphrases spanning both short portal snippets and multi-paragraph support emails.

| Split | Count | `network` | `access_and_accounts` | `software` | `hardware` | `email` | `other` | Avg Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train (70.3%) | 2,203 | 362 | 262 | 698 | 184 | 191 | 506 | 390.1 |
| Validation (14.8%) | 465 | 74 | 58 | 147 | 40 | 43 | 103 | 399.9 |
| Test (14.9%) | 468 | 78 | 55 | 146 | 41 | 42 | 106 | 388.2 |
| **Total** | **3,136** | **514** | **375** | **991** | **265** | **276** | **715** | **391.3** |

**Quality & Anti-Leakage Controls:**
- **Internal Seed Deduplication:** Removed `97` near-duplicate seed tickets (`TF-IDF 1–2-gram cosine >= 0.85`).
- **Cluster-Grouped Splitting & Cross-Split Pruning:** All paraphrases sharing a `cluster_id` stay strictly within a single split, and post-split TF-IDF 1–3-gram checks pruned `16` validation and `12` test candidates exceeding `0.80` cosine similarity (`0` exact normalized overlaps across any split pair; max test-vs-train cosine = `0.7893`).
- **10% Stratified Manual Audit (`n = 314`):** Manual inspection (`data/processed/audit_sample_10pct.csv`) verified `~90%` clean unambiguous category/priority alignment, with `~10%` inherent multi-domain overlap or upstream seed priority ambiguity.

---

## 3. Experimental Setup & Training Efficiency

- **Prompted Baseline:** Fixed system specification + 6 balanced few-shot examples covering all 6 categories and 4 priorities (`do_sample=False`, `max_new_tokens=48`).
- **LoRA Supervised Fine-Tuning:** Target string `{"category":"...","priority":"..."}` with loss masked (`-100`) on system and user prompt tokens. Starting hyperparameters: `r=16`, `lora_alpha=32` (maintaining constant scaling `alpha/r = 2.0` across ablation ranks), `lora_dropout=0.05`, targets `["q_proj", "k_proj", "v_proj", "o_proj"]`, `lr=2e-4`, cosine schedule with `5%` warmup (`41` steps), batch size `8`, `3` epochs (`828` steps), `max_length=288`, `seed=42`, early stopping patience `2` on validation loss (`eval_steps=138`).
- **Exact Target-Only Logit Projection:** Because `Qwen2.5` uses a `151,936`-token vocabulary while >85% of tokens per sequence are masked prompts, we extract backbone hidden states and apply `lm_head` exclusively at non-`-100` shifted target positions (`SftTargetOnlyTrainer`), preserving bit-equivalent cross-entropy gradients (`< 6e-7` numerical delta) while eliminating unified-memory swapping on 16 GB Apple Silicon MPS (`~937s` total 3-epoch training for `r=16`).

---

