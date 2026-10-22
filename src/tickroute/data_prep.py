"""Dataset curation, paraphrase augmentation, deduplication, and leakage-audited splitting."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from tickroute.schema import CATEGORIES, PRIORITIES

RAW_FILES = (
    "aa_dataset-tickets-multi-lang-5-2-50-version.csv",
    "dataset-tickets-multi-lang-4-20k.csv",
)
REPO_ID = "Tobi-Bueck/customer-support-tickets"

_MARKETING_RE = re.compile(
    r"\b(?:marketing|campaign|newsletter|mailchimp|sendgrid|social media|promotion|advertising|seo|lead generation)\b",
    re.IGNORECASE,
)
_FINANCE_DOMAIN_RE = re.compile(
    r"\b(?:investment|portfolio|stock|trading|equity|forex|cryptocurrency|rebalancing|wealth)\b",
    re.IGNORECASE,
)
_NOISY_MEDICAL_TEMPLATE_RE = re.compile(
    r"\b(?:medical data|patient information|patient records|medical records|confidential medical|"
    r"hipaa|hospital systems|hospital's systems|healthcare facility|healthcare provider|emr/pacs)\b",
    re.IGNORECASE,
)
_EMAIL_IT_RE = re.compile(
    r"\b(?:outlook|exchange server|exchange online|smtp|imap|pop3|webmail|shared mailbox|"
    r"email delivery|email sync|distribution list|bounce[- ]?back|ndr|phishing email|spam filter|calendar invite)\b",
    re.IGNORECASE,
)
_ACCESS_RE = re.compile(
    r"\b(?:password reset|forgot password|locked out|account lockout|single sign[- ]on|sso|mfa|2fa|"
    r"two[- ]factor|authenticator|login failed|login failure|login failures|login difficulties|"
    r"login issue|login problem|unable to log in|cannot log in|access denied|permission denied|"
    r"role[- ]based|rbac|active directory|okta|entra|account management portal|"
    r"account provisioning|account suspension|unauthorized access)\b",
    re.IGNORECASE,
)
_NETWORK_RE = re.compile(
    r"\b(?:vpn|wi-?fi|wireless network|ethernet|network connectivity|network connection|network outage|"
    r"router|switch|firewall|dns|dhcp|proxy server|packet loss|bandwidth|internet connection|subnet|tunnel)\b",
    re.IGNORECASE,
)
_HARDWARE_RE = re.compile(
    r"\b(?:laser printer|printer|laptop|workstation|docking station|keyboard|mouse|headset|battery|"
    r"power supply|hard drive|ssd|motherboard|nas|projector|audio hardware|device failure|"
    r"hardware failure|hardware issue|external monitor|computer monitor|dual monitor|display hardware)\b",
    re.IGNORECASE,
)
_SOFTWARE_RE = re.compile(
    r"\b(?:software|application crash|crash|stack trace|null pointer|bug|patch|firmware|"
    r"installation|installer|license key|api integration|sdk|saas|erp|crm|jira|slack|excel|powerpoint)\b",
    re.IGNORECASE,
)
_INQUIRY_LOW_RE = re.compile(
    r"\b(?:seek(?:ing)? (?:detailed )?information|prerequisites|could you (?:kindly )?provide|"
    r"guidance on|how do i|inquiry regarding|request for clarification|asking about)\b",
    re.IGNORECASE,
)
_CRITICAL_CUE_RE = re.compile(
    r"\b(?:company[- ]wide|organization[- ]wide|entire org|all users|widespread outage|"
    r"data breach|cyberattack|ransomware|production down|total outage|critical outage|"
    r"critical problem|critical failure|major outage|system failure)\b",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Normalize text for exact and near-duplicate checks."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()


def text_hash(text: str) -> str:
    """Stable SHA-256 hash of normalized ticket text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:16]


def clean_ticket_text(subject: Any, body: Any) -> str:
    """Format raw subject + body into clean plain ticket text."""
    subj = "" if pd.isna(subject) else str(subject).strip()
    bdy = "" if pd.isna(body) else str(body).strip()
    bdy = bdy.replace("\\n", "\n")
    bdy = re.sub(r"<br\s*/?>", "\n", bdy, flags=re.IGNORECASE)
    bdy = re.sub(r"</?(?:p|div|span|b|strong|i|em|ul|ol|li)[^>]*>", " ", bdy, flags=re.IGNORECASE)
    subj = html.unescape(subj)
    bdy = html.unescape(bdy)
    bdy = re.sub(r"[ \t]+", " ", bdy)
    bdy = re.sub(r"\n{3,}", "\n\n", bdy).strip()
    if subj and bdy:
        if subj.lower() in bdy[: len(subj) + 25].lower():
            return bdy
        return f"{subj}\n\n{bdy}"
    return subj or bdy


def _extract_tags(row: pd.Series) -> str:
    vals = []
    for i in range(1, 9):
        val = row.get(f"tag_{i}")
        if pd.notna(val) and str(val).strip():
            vals.append(str(val).strip().lower())
    return "|".join(vals)


def _classify_seed_row(row: pd.Series, text: str) -> tuple[str | None, str | None]:
    """Map a Tobi-Bueck English ticket strictly using text-grounded category and priority signals."""
    tags = _extract_tags(row)
    queue = str(row.get("queue", "")).strip()
    ticket_type = str(row.get("type", "")).strip()
    raw_pri = str(row.get("priority", "")).strip().lower()
    if raw_pri not in {"low", "medium", "high"}:
        return None, None

    text_l = text.lower()
    if _MARKETING_RE.search(text_l) or any(w in tags for w in ("marketing", "campaign", "lead", "strategy")):
        if queue in {"Sales and Pre-Sales", "Customer Service", "Billing and Payments"}:
            return "other", raw_pri
        return None, None

    if _FINANCE_DOMAIN_RE.search(text_l):
        if queue in {"Billing and Payments", "Sales and Pre-Sales", "Customer Service", "General Inquiry"}:
            return "other", raw_pri
        return None, None

    # Skip repetitive hospital/HIPAA medical-record templates in Tobi-Bueck that pollute IT hardware/network queues.
    if _NOISY_MEDICAL_TEMPLATE_RE.search(text_l):
        return None, None

    # Require text-level evidence for IT categories (never rely blindly on noisy upstream tags alone).
    subj_l = ("" if pd.isna(row.get("subject")) else str(row.get("subject"))).lower()
    has_email = bool(_EMAIL_IT_RE.search(subj_l)) or (
        bool(_EMAIL_IT_RE.search(text_l)) and not ("monday.com" in text_l or "wave integration" in text_l)
    )
    has_acc = bool(_ACCESS_RE.search(text_l))
    has_net = bool(_NETWORK_RE.search(text_l))
    has_hw = bool(_HARDWARE_RE.search(text_l))
    has_sw = bool(_SOFTWARE_RE.search(text_l))

    category: str | None = None
    if queue in {"Billing and Payments", "Returns and Exchanges", "Sales and Pre-Sales", "Human Resources", "General Inquiry"}:
        if not (has_net or has_hw or has_sw or has_email or has_acc or "outage" in tags or "security" in tags):
            category = "other"
        elif has_acc and not (has_net or has_hw or has_sw):
            category = "access_and_accounts"
    elif has_email and not (has_hw or has_net):
        category = "email"
    elif has_acc and not (has_hw or has_net):
        category = "access_and_accounts"
    elif has_hw and not (has_net or has_email):
        category = "hardware"
    elif has_net and not (has_hw or has_email or has_acc):
        category = "network"
    elif has_sw and not (has_net or has_hw or has_acc or has_email):
        category = "software"

    if category is None:
        return None, None

    # Text-grounded priority mapping: never promote pure informational requests to critical.
    is_inquiry = bool(_INQUIRY_LOW_RE.search(text_l)) and ticket_type == "Request"
    if is_inquiry and raw_pri == "high":
        priority = "medium"
    elif raw_pri == "high" and not is_inquiry and (
        bool(_CRITICAL_CUE_RE.search(text_l))
        or (queue == "Service Outages and Maintenance" and ticket_type == "Incident")
        or ("breach" in tags and "unauthorized access" in text_l)
    ):
        priority = "critical"
    else:
        priority = raw_pri

    return category, priority


