"""Build the 20-ticket curated error analysis artifact from held-out test errors."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

CURATED_20: dict[str, tuple[str, str]] = {
    "tkt_02674": (
        "ambiguous_text",
        "Ticket mentions both SQL Server software updates and laptop/peripheral hardware ('SQL Server, laptop, and peripherals'); model prioritized software over hardware.",
    ),
    "tkt_02693": (
        "ambiguous_text",
        "Ticket combines an identity/SSO issue with 'Git email mismatch', causing the model to route to email instead of access_and_accounts.",
    ),
    "tkt_02722": (
        "ambiguous_text",
        "Ticket opens with 'Login Problem on Windows 10' and mentions checking keyboard hardware; model predicted access_and_accounts from login framing.",
    ),
    "tkt_02793": (
        "ambiguous_text",
        "Monitor hardware ticket where the adapter emitted valid JSON syntax but leaked the out-of-schema synonym 'display' instead of 'hardware'.",
    ),
    "tkt_02820": (
        "ambiguous_text",
        "Ticket describes 'Unexpected Server Crashes' paired with 'insufficient bandwidth allocation'; model routed to software rather than network.",
    ),
    "tkt_02861": (
        "ambiguous_text",
        "Ticket mixes ThinkPad X1 Carbon hardware specs with MATLAB R2021a software performance lag; model routed to software.",
    ),
    "tkt_02954": (
        "ambiguous_text",
        "Calendar .ics attachment issue referencing Google Workspace and SMTP code 550 5.7.1; model predicted software instead of email.",
    ),
    "tkt_03027": (
        "ambiguous_text",
        "Ticket reports Mac Workstation crashes specifically while running Sage Accounting and ClickUp; model predicted software rather than hardware.",
    ),
    "tkt_03081": (
        "ambiguous_text",
        "Calendar invitation disappearance ticket where the adapter emitted out-of-schema 'calendar' instead of 'email' (1 of 3 test parse failures).",
    ),
    "tkt_02757": (
        "label_noise",
        "Seed ticket from non-IT queue labeled 'other' despite explicitly requesting Azure/Keras data-analytics setup instructions; model prediction ('software') is semantically cleaner.",
    ),
    "tkt_02828": (
        "label_noise",
        "Pre-sales inquiry about Norton 360 features was tagged network/critical by keyword rules ('firewall', 'ransomware'), whereas the text is an informational software question.",
    ),
    "tkt_02842": (
        "label_noise",
        "Unauthorized access alert at 03:00 AM was upstream-labeled 'low' priority and asked about a software update; model routed to software/medium.",
    ),
    "tkt_02918": (
        "label_noise",
        "API integration utilities bug was mapped to 'other' via its upstream queue; model's 'software' prediction aligns better with the ticket text.",
    ),
    "tkt_03055": (
        "label_noise",
        "Crash in a digital campaign platform was mapped to 'other' due to marketing cues despite describing a technical application crash.",
    ),
    "tkt_02703": (
        "label_noise",
        "Upstream seed marked an ongoing multi-product Outlook outage as 'low' priority; model predicted 'high' priority from outage severity cues.",
    ),
    "tkt_02709": (
        "label_noise",
        "Upstream seed marked a persistent Outlook/GitHub service interruption as 'low' priority; model predicted 'critical' from outage text.",
    ),
    "tkt_02895": (
        "missing_context",
        "Terse 5-word stub ('Challenge with System Efficiency / Seeking assistance') lacks enough domain or urgency context for reliable routing.",
    ),
    "tkt_02671": (
        "missing_context",
        "Intermittent SaaS connectivity ticket omits user count and SLA deadline; model escalated priority to 'high' while gold label is 'low'.",
    ),
    "tkt_02688": (
        "missing_context",
        "Duplicate subscription charge ticket lacks account tier/financial threshold context needed to distinguish 'medium' vs 'high' urgency.",
    ),
    "tkt_02701": (
        "missing_context",
        "Customer wrote 'urgently require assistance' on a billing discrepancy, prompting 'high' prediction when internal SLA labeled it 'medium'.",
    ),
}


def build_error_analysis(
    errors_path: Path = Path("outputs/metrics/errors_lora_r16_test.json"),
    out_path: Path = Path("outputs/metrics/error_analysis_20.json"),
    model_tag: str = "lora_r16",
) -> dict[str, Any]:
    all_errors = {row["id"]: row for row in json.loads(errors_path.read_text(encoding="utf-8"))}
    cases: list[dict[str, Any]] = []
    for tid, (cause, explanation) in CURATED_20.items():
        if tid not in all_errors:
            raise KeyError(f"Expected error ticket {tid} not found in {errors_path}")
        row = all_errors[tid]
        cases.append(
            {
                "id": tid,
                "text": row["text"],
                "source": row.get("source"),
                "gold_category": row["gold_category"],
                "gold_priority": row["gold_priority"],
                "pred_category": row["pred_category"],
                "pred_priority": row["pred_priority"],
                "parse_ok": row["parse_ok"],
                "raw_output": row["raw_output"],
                "cause": cause,
                "explanation": explanation,
            }
        )

    counts = dict(Counter(c["cause"] for c in cases))
    payload = {
        "model_tag": model_tag,
        "total_inspected": len(cases),
        "cause_counts": counts,
        "cases": cases,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(cases)}-ticket error analysis to {out_path}: {counts}")
    return payload


if __name__ == "__main__":
    build_error_analysis()
