"""Extract and export misclassified held-out test tickets for manual error analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def export_candidates(errors_path: Path, out_path: Path, limit: int = 35) -> list[dict[str, Any]]:
    errors = json.loads(errors_path.read_text(encoding="utf-8"))
    # Prioritize category errors and combined errors first, then priority-only errors.
    cat_errs = [e for e in errors if e.get("pred_category") != e.get("gold_category")]
    pri_only = [e for e in errors if e.get("pred_category") == e.get("gold_category") and e.get("pred_priority") != e.get("gold_priority")]
    ordered = cat_errs[:20] + pri_only[:15]
    if len(ordered) < limit:
        seen = {e["id"] for e in ordered}
        for e in errors:
            if e["id"] not in seen:
                ordered.append(e)
            if len(ordered) >= limit:
                break
    out_path.write_text(json.dumps(ordered[:limit], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Total test errors: {len(errors)} (category={len(cat_errs)}, priority-only={len(pri_only)}). Exported {len(ordered[:limit])} candidates to {out_path}")
    return ordered[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export misclassified test tickets for error analysis.")
    parser.add_argument("--errors", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/metrics/error_candidates.json"))
    parser.add_argument("--limit", type=int, default=35)
    args = parser.parse_args()
    export_candidates(args.errors, args.out, limit=args.limit)


if __name__ == "__main__":
    main()
