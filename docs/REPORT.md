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

## 4. LoRA Rank Ablation (`r = 4, 8, 16, 32`)

Validation-set ablation results (`n = 465`, test set untouched):

| LoRA Rank | Alpha | Trainable Params | % of Base | Best Val Loss | Cat Acc | Cat Macro-F1 | Pri Acc | Pri Macro-F1 | Combined F1 | Parse Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r = 4` | 8 | 540,672 | 0.109% | 0.10965 | 90.75% | 0.9000 | 54.19% | 0.4062 | 0.6531 | 100.00% |
| `r = 8` | 16 | 1,081,344 | 0.218% | 0.10627 | 91.61% | 0.8998 | 56.34% | 0.5107 | 0.7053 | 100.00% |
| **`r = 16`** | **32** | **2,162,688** | **0.436%** | **0.09943** | **95.27%** | **0.9414** | **56.99%** | **0.5169** | **0.7291** | **100.00%** |
| `r = 32` | 64 | 4,325,376 | 0.868% | 0.09991 | 93.98% | 0.9291 | 53.55% | 0.4239 | 0.6765 | 100.00% |

![LoRA Rank Ablation Curve](../reports/figures/ablation_ranks.png)

Increasing capacity from `r=4` (`0.54M` params) to `r=16` (`2.16M` params) steadily lowers validation loss (`0.10965 -> 0.09943`) and lifts combined macro-F1 from `0.6531` to `0.7291`, driven by stronger minority-class priority and category discrimination. Doubling capacity further to `r=32` (`4.33M` params) slightly degrades both validation loss (`0.09991`) and priority macro-F1 (`0.5169 -> 0.4239`), indicating mild overfitting to noisy priority labels. Consequently, **`r=16`** is selected as the optimal adapter rank.

---

## 5. Held-Out Test Set Evaluation (`n = 468`)

| Model | Category Macro-F1 | Priority Macro-F1 | Parse Rate | 1-Ticket Latency (MPS / CPU) |
|---|---:|---:|---:|---:|
| Base model, prompted | 0.4492 | 0.2504 | 92.09% | 213.3 ms / 679.0 ms |
| LoRA compact (`r=8`) | 0.9296 | 0.3799 | 100.00% | 155.6 ms / 470.2 ms |
| **LoRA fine-tuned (`r=16`, Best Rank)** | **0.9475** | **0.4269** | **99.36%** | **156.2 ms / 527.3 ms** |

![Held-Out Test Comparison](../reports/figures/comparison_test.png)

**Key Quantitative Gains (`r=16` vs. Prompted Baseline):**
1. **+49.8 points Category Macro-F1** (`0.4492 -> 0.9475`; category accuracy `47.86% -> 95.51%`): All 6 categories exceed `0.90` F1 on the test set (`network`: `0.9870`, `other`: `0.9761`, `software`: `0.9637`, `access_and_accounts`: `0.9358`, `email`: `0.9157`, `hardware`: `0.9067`), whereas the prompted baseline collapsed heavily onto `software` (`95.2%` recall, `43.3%` precision) and missed `other` (`0.0488` F1) and `email` (`0.3200` F1).
2. **+17.7 points Priority Macro-F1** (`0.2504 -> 0.4269`; `critical` F1 `0.0000 -> 0.4516`): Fine-tuning unlocks critical-incident detection (`33.3%` recall, `70.0%` precision) and raises overall priority accuracy from `33.12%` to `51.50%`.
3. **JSON Reliability & Speed:** Parse failures drop from `37/468` (`7.91%`, driven by out-of-schema categories like `"security"` and `"billing/procurement"`) to `3/468` (`0.64%`). Moreover, replacing the ~650-token 6-shot system prompt with a compact SFT system prompt cuts single-ticket latency by **26.8% on MPS** (`213.3 ms -> 156.2 ms`) and **22.3% on CPU** (`679.0 ms -> 527.3 ms`), while batched MPS inference averages `57.9 ms/ticket`.

![Category Confusion Matrix](../reports/figures/confusion_category.png)
![Priority Confusion Matrix](../reports/figures/confusion_priority.png)

---

## 6. Error Analysis (`n = 20` Held-Out Misclassifications)

We audited 20 misclassified test tickets from `lora_r16` (`outputs/metrics/error_analysis_20.json`) and grouped failures into three root causes:

![Error Analysis Breakdown](../reports/figures/error_breakdown.png)

1. **Ambiguous Multi-Domain Text & Rare Synonym Leakage (`9 / 20`, 45%):**
   - Tickets combining hardware devices with software failures (`tkt_02674`: *"SQL Server, laptop, and peripherals"*; `tkt_02861`: *"ThinkPad X1 Carbon... running MATLAB R2021a"*; `tkt_03027`: *"Mac Workstation while using Sage Accounting and ClickUp"*) or identity/email overlap (`tkt_02693`: *"SSO username and Git email mismatch"*) legitimately span two labels.
   - All `3` JSON schema violations on test fall here: `tkt_02793` and `tkt_02903` emitted `"display"` for a flickering monitor, and `tkt_03081` emitted `"calendar"` for vanished calendar invites.
2. **Upstream Seed Label Noise (`7 / 20`, 35%):**
   - Several `Tobi-Bueck` seed labels disagree with ticket text: `tkt_02757` (Azure Keras setup guide) and `tkt_02918` (API integration bug) were gold-labeled `other` via upstream queue metadata while the adapter correctly predicted `software`. Similarly, `tkt_02703` and `tkt_02709` describe multi-system Outlook outages marked `low` priority in the upstream CSV, which the model escalated to `high`/`critical`.
3. **Missing External Context (`4 / 20`, 20%):**
   - Terse stubs (`tkt_02895`: *"Challenge with System Efficiency / Seeking assistance"*) or urgency discrepancies (`tkt_02671`, `tkt_02688`, `tkt_02701`) depend on customer SLA tiers or headcount impact not encoded in ticket prose—explaining why priority prediction saturates around `51.5%` accuracy while category classification reaches `95.5%`.

---

## 7. Operational Recommendations

1. **Deploy `r=16` (`2.16M` params) for Routing, Keep `r=8` (`1.08M` params) for Edge Memory Budgets:** `r=16` maximizes both macro-F1s with an `8.3 MB` safetensors footprint; `r=8` retains `92.96%` category macro-F1 at half the adapter size.
2. **Add Constrained JSON Grammar / Enum Fallback:** Eliminating the `0.64%` (`"display"`, `"calendar"`) synonym leak via logit-masked decoding or a lightweight post-hoc synonym map guarantees `100.0%` schema compliance.
3. **Inject Ticket Metadata for Priority Triage:** Passing customer tier, affected-user count, and service SLA tags alongside ticket text should yield the largest remaining lift in `low` vs `medium` vs `high` separation.
