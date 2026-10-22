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


