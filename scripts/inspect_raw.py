"""Download and inspect Tobi-Bueck/customer-support-tickets raw files."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "aa_dataset-tickets-multi-lang-5-2-50-version.csv",
    "dataset-tickets-multi-lang-4-20k.csv",
]

for fname in FILES:
    local_path = hf_hub_download(
        repo_id="Tobi-Bueck/customer-support-tickets",
        filename=fname,
        repo_type="dataset",
        local_dir=RAW_DIR,
    )
    df = pd.read_csv(local_path)
    print(f"\n=== {fname} === shape={df.shape}")
    print("Columns:", list(df.columns))
    if "language" in df.columns:
        print("Language counts:", df["language"].value_counts(dropna=False).to_dict())
        en = df[df["language"].astype(str).str.lower() == "en"]
    else:
        en = df
    print(f"English rows: {len(en)}")
    for col in ("priority", "type", "queue"):
        if col in en.columns:
            print(f"  {col}:", en[col].value_counts(dropna=False).to_dict())
    tag_cols = [c for c in en.columns if c.startswith("tag_")]
    if tag_cols:
        tags = Counter()
        for col in tag_cols:
            for val in en[col].dropna().astype(str):
                tags[val.strip()] += 1
        print("  top 35 tags:", tags.most_common(35))
