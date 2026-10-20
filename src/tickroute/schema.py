"""Label schema, prompt construction, and strict JSON output parsing for TickRoute."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

CATEGORIES: tuple[str, ...] = (
    "network",
    "access_and_accounts",
    "software",
    "hardware",
    "email",
    "other",
)

PRIORITIES: tuple[str, ...] = (
    "low",
    "medium",
    "high",
    "critical",
)

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "network": "VPN, Wi-Fi, LAN/Ethernet, DNS, firewall, proxy, connectivity outages, and routing issues.",
    "access_and_accounts": "SSO, MFA/2FA, password resets, account lockouts, permissions/RBAC, and login credentials.",
    "software": "Desktop/enterprise software, SaaS apps, OS bugs, crashes, installations, licenses, and API integrations.",
    "hardware": "Laptops, workstations, monitors, printers, peripherals, batteries, docks, and physical device failures.",
    "email": "Outlook/Exchange/Gmail, mail delivery/bounces, spam filtering, distribution lists, and calendar sync.",
    "other": "General inquiries, billing/procurement, policy questions, documentation requests, and non-IT admin tickets.",
}

PRIORITY_DESCRIPTIONS: dict[str, str] = {
    "low": "Informational inquiry, minor/cosmetic issue, or request with easy workaround.",
    "medium": "Single-user workflow impairment or partial degradation without immediate deadline risk.",
    "high": "Severe blocker, recurring multi-user disruption, or urgent deadline-sensitive failure.",
    "critical": "Organization-wide outage, active security/data-breach incident, or total work stoppage.",
}

SFT_SYSTEM_PROMPT = (
    "You are an IT support ticket routing classifier. "
    "Classify the ticket into one category (network, access_and_accounts, software, hardware, email, other) "
    "and one priority (low, medium, high, critical). "
    'Respond ONLY with a valid JSON object: {"category": "<category>", "priority": "<priority>"}.'
)

BASELINE_SYSTEM_PROMPT = (
    "You are an IT support ticket routing classifier.\n"
    "Given an IT support ticket, classify it into EXACTLY ONE category and ONE priority.\n\n"
    "Allowed categories:\n"
    "- network: VPN, Wi-Fi, LAN/Ethernet, DNS, firewall, proxy, connectivity outages\n"
    "- access_and_accounts: SSO, MFA/2FA, password resets, account lockouts, RBAC/permissions, login issues\n"
    "- software: OS bugs, enterprise/desktop apps, SaaS, crashes, installations, licenses, API integrations\n"
    "- hardware: Laptops, desktops, monitors, printers, docks, peripherals, physical failures\n"
    "- email: Outlook/Exchange/Gmail, bounce-backs, delivery failures, spam filter, calendar sync\n"
    "- other: General inquiries, billing/procurement, documentation requests, non-IT admin requests\n\n"
    "Allowed priorities:\n"
    "- low: Informational question, minor request, or non-blocking issue\n"
    "- medium: Single-user impairment or partial degradation with workaround\n"
    "- high: Major blocker, recurring team issue, or urgent deadline impact\n"
    "- critical: Company-wide outage, active security breach, or total work stoppage\n\n"
    'Output ONLY raw JSON with keys "category" and "priority" and no extra text or markdown.'
)

FEW_SHOT_EXAMPLES: list[tuple[str, dict[str, str]]] = [
    (
        "VPN keeps dropping every 20 minutes since this morning, I can't reach the file server.",
        {"category": "network", "priority": "high"},
    ),
    (
        "I got a new phone and my Okta MFA push isn't arriving, so I'm locked out of SSO.",
        {"category": "access_and_accounts", "priority": "high"},
    ),
    (
        "Production mail relay is rejecting all outbound company emails with 550 errors across the entire org.",
        {"category": "email", "priority": "critical"},
    ),
    (
        "My docking station no longer detects either external monitor after a power flicker.",
        {"category": "hardware", "priority": "medium"},
    ),
    (
        "Jira plugin crashes with a null pointer error whenever exporting sprint reports to CSV.",
        {"category": "software", "priority": "medium"},
    ),
    (
        "Could you share the PDF invoice breakdown for last month's cloud training seats?",
        {"category": "other", "priority": "low"},
    ),
]


def format_target_json(category: str, priority: str) -> str:
    """Serialize canonical label pair into a compact JSON string."""
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category: {category}")
    if priority not in PRIORITIES:
        raise ValueError(f"Unknown priority: {priority}")
    return json.dumps({"category": category, "priority": priority}, separators=(",", ":"))


def build_sft_messages(text: str, category: str | None = None, priority: str | None = None) -> list[dict[str, str]]:
    """Build chat messages for LoRA supervised fine-tuning or LoRA inference."""
    messages = [
        {"role": "system", "content": SFT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Ticket:\n{text.strip()}"},
    ]
    if category is not None and priority is not None:
        messages.append({"role": "assistant", "content": format_target_json(category, priority)})
    return messages


