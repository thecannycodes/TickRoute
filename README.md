<div align="center">

# TickRoute

### LoRA Fine-Tuned Small Language Model for Support Ticket Routing & Priority Triage

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=flat-square)
![Transformers](https://img.shields.io/badge/Transformers-5.25-FFD21E?style=flat-square)
![PEFT](https://img.shields.io/badge/PEFT-0.22-3B82F6?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?style=flat-square)
![License](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--NC--4.0-22C55E?style=flat-square)

<br>

![TickRoute Banner](./reports/figures/banner.png)

</div>

**TickRoute** fine-tunes [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) with LoRA/PEFT to classify IT and enterprise support tickets into structured JSON (`category` and `priority`). Compared against a 6-shot prompted baseline on the untouched test set, the `r=16` adapter (`2.16M` trainable parameters, `0.436%` of base) lifts category macro-F1 by **+49.8 points** (`0.4492 -> 0.9475`), priority macro-F1 by **+17.7 points** (`0.2504 -> 0.4269`), and reduces single-ticket inference latency by eliminating verbose few-shot prompts. The trained adapter is published on Hugging Face Hub at [`thecannycodes/tickroute-qwen2.5-0.5b-lora`](https://huggingface.co/thecannycodes/tickroute-qwen2.5-0.5b-lora).

## Features

- **LoRA Parameter-Efficient Fine-Tuning:** Trains `q_proj`, `k_proj`, `v_proj`, and `o_proj` adapters (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) using only `2.16M` trainable parameters (`8.3 MB` adapter weights).
- **Target-Only Logit Projection (`SftTargetOnlyTrainer`):** Computes cross-entropy exclusively over non-`-100` assistant JSON tokens, maintaining bit-equivalent gradients (`< 6e-7` delta) while fitting cleanly on 16 GB Apple Silicon unified memory.
- **Leakage-Audited Dataset Curation:** Curates `3,136` English tickets (`2,589` text-grounded seeds from [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) + `547` cluster-isolated IT paraphrases) with TF-IDF deduplication and `0` cross-split overlaps.
- **Strict JSON Output Parser:** [`parse_prediction`](./src/tickroute/schema.py) validates schema keys and enum values (`6` categories, `4` priorities), penalizing malformed outputs or out-of-schema labels as classification errors.
- **Controlled Rank Ablation & Latency Benchmarks:** Evaluates `r = 4, 8, 16, 32` on validation (`val.jsonl`) and measures single-ticket Apple Silicon MPS and CPU latency on held-out `test.jsonl`.
- **Flat Dark-Theme Web Dashboard & API:** FastAPI service ([`server.py`](./server.py)) + React UI ([`web/`](./web)) with zero color gradients for inspecting benchmarks, confusion matrices, 20 audited errors, and live side-by-side routing.

## Architecture

```mermaid
flowchart LR
    Raw["Tobi-Bueck Seeds + IT Paraphrases"] --> Dedup["TF-IDF Dedup & Leakage Pruning"]
    Dedup --> Splits["Stratified 70 / 15 / 15 Splits"]
    Splits -->|"train.jsonl (2,203)"| Train["LoRA SFT (SftTargetOnlyTrainer)"]
    Splits -->|"val.jsonl (465)"| Ablate["Rank Ablation (r = 4, 8, 16, 32)"]
    Train --> Ablate
    Ablate -->|"Best Rank r=16"| Eval["Held-Out Test Eval & 20-Ticket Audit"]
    Splits -->|"test.jsonl (468)"| Eval
    Eval --> Hub["HF Hub Adapter + Model Card"]
    Eval --> Web["FastAPI + Plain Dark UI (/api/classify)"]
```

## Benchmarks

Curated splits in [`data/processed/`](./data/processed) (`3,136` total tickets: `2,203` train / `465` val / `468` test; `97` seed near-dups removed; max test-vs-train TF-IDF cosine `0.7893`; `~90%` clean on a `314`-ticket 10% audit sample).

### Validation Rank Ablation (`n = 465`, Test Split Untouched)

| Rank | Alpha | Trainable Params | % of Base | Best Val Loss | Category F1 | Priority F1 | Combined F1 | Parse Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `r=4` | `8` | `540,672` | `0.109%` | `0.10965` | `0.9000` | `0.4062` | `0.6531` | `100.00%` |
| `r=8` | `16` | `1,081,344` | `0.218%` | `0.10627` | `0.8998` | `0.5107` | `0.7053` | `100.00%` |
| **`r=16`** | **`32`** | **`2,162,688`** | **`0.436%`** | **`0.09943`** | **`0.9414`** | **`0.5169`** | **`0.7291`** | **`100.00%`** |
| `r=32` | `64` | `4,325,376` | `0.868%` | `0.09991` | `0.9291` | `0.4239` | `0.6765` | `100.00%` |

![TickRoute Rank Ablation](./reports/figures/ablation_ranks.png)

### Held-Out Test Comparison (`n = 468`, `seed = 42`)

| Model | Category Acc | Category Macro-F1 | Priority Acc | Priority Macro-F1 | JSON Parse Rate | MPS Latency (1-ticket) | CPU Latency (1-ticket) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Base model, prompted` | `47.86%` | `0.4492` | `33.12%` | `0.2504` | `92.09%` | `213.3 ms` | `679.0 ms` |
| `LoRA compact (r=8)` | `93.38%` | `0.9296` | `51.07%` | `0.3799` | `100.00%` | `155.6 ms` | `470.2 ms` |
| **`LoRA fine-tuned (r=16, Best Rank)`** | **`95.51%`** | **`0.9475`** | **`51.50%`** | **`0.4269`** | **`99.36%`** | **`156.2 ms`** | **`527.3 ms`** |

![TickRoute Held-Out Test Comparison](./reports/figures/comparison_test.png)

For confusion matrices and the 20-ticket root-cause audit (`9` `ambiguous_text`, `7` `label_noise`, `4` `missing_context`), see [Technical Report](./docs/REPORT.md).

## Prerequisites

- Python `3.11+` (`3.12` tested)
- `uv` (recommended) or `pip`
- Node.js `20+` and `npm` (for building the frontend dashboard)
- Apple Silicon (`MPS`), CUDA GPU, or CPU (`16 GB` RAM runs full training & ablation on `0.5B`)

## Installation

```bash
git clone https://github.com/thecannycodes/TickRoute.git
cd TickRoute
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install --no-deps -e .
```

## Usage

Run the full training and evaluation pipeline from scratch:

```bash
python -m tickroute.data_prep --target-total 3600 --seed 42
python baseline.py --split val --batch-size 8
python ablation.py --ranks 4 8 16 32
python baseline.py --split test --batch-size 8
python evaluate.py --adapter outputs/adapters/lora_r16 --split test --benchmark-cpu --latency-samples 25
python scripts/build_error_analysis.py
python scripts/build_dashboard_bundle.py
```

Build the flat dark-theme web dashboard and start the FastAPI server (or load the published Hugging Face adapter directly via `TICKROUTE_ADAPTER_DIR`):

```bash
npm --prefix web install && npm --prefix web run build
TICKROUTE_ADAPTER_DIR=thecannycodes/tickroute-qwen2.5-0.5b-lora uvicorn server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the interactive dashboard, or query the classification endpoint directly:

```bash
curl -s http://127.0.0.1:8000/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text":"VPN keeps dropping every 20 minutes since this morning, I cannot reach the file server.","compare_baseline":true}'
```

Reproduce the full walkthrough and figures in Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/tickroute_end_to_end.ipynb
```

## Configuration

| Name | Description | Default | Required |
| :--- | :--- | :--- | :--- |
| `TICKROUTE_BASE_MODEL` | Base Hugging Face causal LM ID | `Qwen/Qwen2.5-0.5B-Instruct` | No |
| `TICKROUTE_ADAPTER_DIR` | Local adapter path or HF Hub repo ID | `outputs/adapters/lora_r16` | No |
| `TICKROUTE_DEVICE` | Inference device (`auto`, `mps`, `cuda`, `cpu`) | `auto` | No |
| `TICKROUTE_BUNDLE_PATH` | Path to compiled dashboard metrics JSON | `web/public/data/dashboard_bundle.json` | No |
| `configs/lora_default.json` | LoRA rank, alpha, dropout, LR, batch size, seed | `r=16`, `lr=2e-4`, `seed=42` | Yes |
| `configs/labels.json` | Canonical category and priority schema definitions | `6` categories / `4` priorities | Yes |

## Project Structure

```text
TickRoute/
├── configs/           # Canonical label definitions and default LoRA hyperparameters
├── data/processed/    # Curated 70/15/15 JSONL splits, stats JSON, and 10% audit CSV
├── docs/              # Dataset Card, Model Card, and 2–3 page Technical Report
├── notebooks/         # Executed end-to-end reproduction notebook
├── outputs/           # Validation/test JSON metrics, predictions, and 20-ticket errors
├── reports/figures/   # Flat dark-theme PNG banner, comparison, ablation, and confusion plots
├── scripts/           # Raw inspection, error analysis, dashboard bundle, and notebook scripts
├── src/tickroute/     # Schema/parser, data prep, metrics, modeling, and flat plotting modules
├── tests/             # Unit tests for schema, leakage, metrics, plotting, and FastAPI endpoints
├── web/               # Plain dark-theme Vite + React + TypeScript dashboard & live UI
├── ablation.py        # Rank ablation runner (r = 4, 8, 16, 32)
├── baseline.py        # Zero-training 6-shot prompted baseline evaluation
├── evaluate.py        # Held-out test evaluation and CPU/MPS latency benchmarker
├── server.py          # FastAPI server for live classification and static web UI
└── train.py           # LoRA supervised fine-tuning entrypoint (SftTargetOnlyTrainer)
```

- **Published Adapter:** [thecannycodes/tickroute-qwen2.5-0.5b-lora](https://huggingface.co/thecannycodes/tickroute-qwen2.5-0.5b-lora)
- **Documentation:** [Dataset Card](./docs/DATASET_CARD.md) · [Model Card](./docs/MODEL_CARD.md) · [Technical Report](./docs/REPORT.md)

## Testing

```bash
python -c "from pathlib import Path; import tempfile; from tests.test_dataset_and_schema import *; from tests.test_metrics_and_api import *; from tests.test_server_api import *; test_parse_prediction_strict_and_fallback(); test_format_target_json_roundtrip(); test_processed_splits_no_leakage(); test_evaluate_predictions_penalizes_parse_failures(); test_flat_plotting_outputs_png(); test_health_endpoint(); test_classify_rejects_short_text(); test_bundle_endpoint_reads_json(Path(tempfile.mkdtemp())); print('ALL TESTS PASSED')"
npm --prefix web run build
```

## Contributing

1. Fork the repository and create a feature branch (`git checkout -b feat/my-change`).
2. Run the Python unit/API test checks and `npm --prefix web run build`.
3. Open a pull request describing the change and observed validation/test impact.

## License

Code is licensed under the MIT License — see [LICENSE](./LICENSE). The curated dataset splits and trained LoRA adapter weights derive from [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) and inherit its **CC-BY-NC-4.0** (Non-Commercial) license.
