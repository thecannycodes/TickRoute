"""Generate the reproducible end-to-end Jupyter notebook for TickRoute."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def create_notebook(out_path: Path = Path("notebooks/tickroute_end_to_end.ipynb")) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# TickRoute: End-to-End LoRA Fine-Tuning for Support Ticket Routing\n\n"
            "This notebook reproduces the full TickRoute workflow with a fixed random seed (`seed = 42`):\n"
            "1. **Dataset curation & leakage verification** (`Tobi-Bueck/customer-support-tickets`, `CC-BY-NC-4.0`, + cluster-isolated IT paraphrases).\n"
            "2. **Prompted baseline** on `Qwen/Qwen2.5-0.5B-Instruct` with strict JSON parsing.\n"
            "3. **LoRA fine-tuning (`r=16`) & rank ablation (`r = 4, 8, 16, 32`)** on validation data.\n"
            "4. **Held-out test evaluation** (macro-F1, parse rate, per-class metrics, confusion matrices, CPU/GPU latency).\n"
            "5. **20-ticket error analysis** (`ambiguous_text`, `label_noise`, `missing_context`).\n"
            "6. **Live inference verification** using the winning LoRA adapter."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "import json\n"
            "import os\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n"
            "import torch, transformers, peft\n\n"
            "ROOT = Path.cwd() if (Path.cwd() / 'data').exists() else Path.cwd().parent\n"
            "os.chdir(ROOT)\n\n"
            "from tickroute.modeling import set_seed, select_device, load_adapter_model, predict_single\n"
            "from tickroute.schema import CATEGORIES, PRIORITIES\n\n"
            "SEED = 42\n"
            "RUN_TRAINING = False  # Set True to re-run dataset prep, baseline, training, and ablation from scratch.\n"
            "set_seed(SEED)\n"
            "print(f'Repo root: {ROOT}')\n"
            "print(f'PyTorch {torch.__version__} | Transformers {transformers.__version__} | PEFT {peft.__version__}')\n"
            "print(f'Device: {select_device(\"auto\")} | Categories: {CATEGORIES} | Priorities: {PRIORITIES}')"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 1. Dataset Curation, Stratified Splits & Leakage Verification"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "if RUN_TRAINING:\n"
            "    from tickroute.data_prep import build_dataset\n"
            "    stats = build_dataset(seed=SEED)\n"
            "else:\n"
            "    stats = json.loads(Path('data/processed/dataset_stats.json').read_text())\n\n"
            "print('Total curated tickets:', stats['total_records'])\n"
            "print('Leakage audit:', json.dumps(stats['leakage_audit'], indent=2))\n\n"
            "split_rows = []\n"
            "for split_name, info in stats['splits'].items():\n"
            "    row = {'split': split_name, 'count': info['count'], 'avg_chars': info['avg_char_length']}\n"
            "    row.update(info['categories'])\n"
            "    split_rows.append(row)\n"
            "display(pd.DataFrame(split_rows))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. Prompted Baseline & LoRA Rank Ablation (`r = 4, 8, 16, 32`)"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "if RUN_TRAINING:\n"
            "    from baseline import run_baseline\n"
            "    from ablation import run_ablation\n"
            "    run_baseline('Qwen/Qwen2.5-0.5B-Instruct', Path('data/processed/val.jsonl'), Path('outputs'), 'val', seed=SEED)\n"
            "    ablation = run_ablation(Path('configs/lora_default.json'))\n"
            "else:\n"
            "    ablation = json.loads(Path('outputs/metrics/ablation_val.json').read_text())\n\n"
            "print(f\"Best validation LoRA rank: r={ablation['best_rank']} ({ablation['best_adapter_dir']})\")\n"
            "abl_df = pd.DataFrame(ablation['runs'])[\n"
            "    ['rank', 'lora_alpha', 'trainable_params', 'trainable_pct', 'best_val_loss',\n"
            "     'val_category_accuracy', 'val_category_macro_f1', 'val_priority_accuracy',\n"
            "     'val_priority_macro_f1', 'val_parse_success_rate']\n"
            "]\n"
            "display(abl_df)\n"
            "if Path('reports/figures/ablation_ranks.png').exists():\n"
            "    display(Image(filename='reports/figures/ablation_ranks.png'))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. Held-Out Test Set Comparison & Confusion Matrices"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "bundle = json.loads(Path('web/public/data/dashboard_bundle.json').read_text())\n"
            "cmp_rows = []\n"
            "for m in bundle['comparison']:\n"
            "    gpu_ms = m.get('single_ticket_latency_gpu', {}).get('mean_ms')\n"
            "    cpu_ms = m.get('single_ticket_latency_cpu', {}).get('mean_ms')\n"
            "    cmp_rows.append({\n"
            "        'Model': m['label'],\n"
            "        'Category Acc': m['category_accuracy'],\n"
            "        'Category Macro-F1': m['category_macro_f1'],\n"
            "        'Priority Acc': m['priority_accuracy'],\n"
            "        'Priority Macro-F1': m['priority_macro_f1'],\n"
            "        'Parse Rate': m['parse_success_rate'],\n"
            "        'GPU Latency (ms)': gpu_ms,\n"
            "        'CPU Latency (ms)': cpu_ms,\n"
            "        'Trainable Params': m['params']['trainable_params'],\n"
            "    })\n"
            "display(pd.DataFrame(cmp_rows))\n\n"
            "for fig_name in ['comparison_test.png', 'confusion_category.png', 'confusion_priority.png']:\n"
            "    p = Path('reports/figures') / fig_name\n"
            "    if p.exists():\n"
            "        display(Image(filename=str(p)))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. Error Analysis (20 Misclassified Held-Out Test Tickets)"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "err = bundle['error_analysis']\n"
            "print('Cause breakdown (n=20):', err['cause_counts'])\n"
            "err_df = pd.DataFrame(err['cases'])[\n"
            "    ['id', 'cause', 'gold_category', 'pred_category', 'gold_priority', 'pred_priority', 'explanation']\n"
            "]\n"
            "display(err_df)\n"
            "if Path('reports/figures/error_breakdown.png').exists():\n"
            "    display(Image(filename='reports/figures/error_breakdown.png'))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Live Inference Sanity Check with Trained LoRA Adapter"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "device = select_device('auto')\n"
            "best_adapter = ablation['best_adapter_dir']\n"
            "model, tokenizer = load_adapter_model('Qwen/Qwen2.5-0.5B-Instruct', best_adapter, device=device)\n\n"
            "sample_tickets = [\n"
            "    \"VPN keeps dropping every 20 minutes since this morning, I can't reach the file server.\",\n"
            "    \"Production Exchange mail relay is rejecting all outbound messages org-wide with 550 errors.\",\n"
            "    \"Could you share last quarter's cloud invoice breakdown for the Finance cost center?\",\n"
            "]\n"
            "for text in sample_tickets:\n"
            "    pred, ms = predict_single(model, tokenizer, text, device=device, mode='sft')\n"
            "    print(f'[{ms:.1f} ms | {device}] {text[:70]}... -> category={pred.category}, priority={pred.priority} (raw={pred.raw_output})')"
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }
    out_path.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"Wrote notebook template to {out_path}")


if __name__ == "__main__":
    create_notebook()
