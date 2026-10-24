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


def _build_augmented_scenarios(rng: random.Random) -> list[dict[str, Any]]:
    """Generate diverse, style-balanced IT paraphrase clusters with strict cluster isolation."""
    openings_concise = ["", "", "Hi IT —", "Quick ticket:", "Support:", "Helpdesk request:"]
    openings_email = [
        "Hello IT Support Team,\n\n",
        "Hi Helpdesk,\n\n",
        "Dear Systems Administration,\n\n",
        "Hello Support,\n\n",
    ]
    elaborations = [
        "We tried restarting the client and checking local settings on {device}, but the issue persists for {team}.",
        "This started after this morning's maintenance window at the {location} site and impacts daily workflows.",
        "Multiple users in {team} flagged the same symptom earlier today; attached logs show code {code}.",
        "Workaround attempts using web access did not resolve the problem for our {location} staff.",
    ]
    devices = ["Windows 11 ThinkPad", "MacBook Pro M3", "Ubuntu 24.04 desktop", "Dell Latitude 7440", "iPhone 15"]
    locations = ["London office", "Austin HQ", "New York office", "Berlin hub", "Toronto branch", "Building B"]
    teams = ["Finance", "Engineering", "Sales Ops", "Customer Success", "Legal", "Data Science", "HR"]
    error_codes = ["0x8004010F", "550 5.7.1", "ERR_CONNECTION_TIMED_OUT", "AADSTS50076", "HTTP 403", "554 5.2.2"]

    scenario_bank: list[tuple[str, str, list[str]]] = [
        # --- EMAIL ---
        (
            "email",
            "low",
            [
                "Could you update the display name on the {team} shared mailbox and add two new team members?",
                "How do I set separate out-of-office auto-replies for internal colleagues versus external clients in Outlook?",
                "Please grant calendar delegate permissions so my lead can view free/busy slots on my {device}.",
                "Can we extend the auto-archive retention policy on our project distribution list from 90 to 180 days?",
                "I need a secondary email alias configured for vendor invoices without altering my primary corporate login.",
                "Where is the company guide for syncing standardized HTML email signatures across Outlook desktop and OWA?",
                "Please remove a departed contractor from the {team} mailing list so they stop receiving status digests.",
                "Outlook sidebar fonts look compressed on a 4K external monitor connected to my {device}; is there a DPI toggle?",
                "Could you enable shared calendar editing rights for the {location} conference room resource mailbox?",
                "Can we set up an automatic forwarding rule from our legacy intake mailbox to the new {team} queue?",
                "I would like to opt our {team} alias out of weekly automated digest notifications from the mail portal.",
                "How do I export a single email folder to PST on {device} for annual compliance archiving?",
            ],
        ),
        (
            "email",
            "medium",
            [
                "Outlook on my {device} prompts for modern authentication every hour even though webmail stays signed in.",
                "Emails from our invoicing alias are landing in external clients' spam folders; please inspect SPF and DKIM records.",
                "My local Outlook OST cache stopped downloading new emails after folder cleanup and throws error {code}.",
                "Calendar invites sent to external Google Workspace guests arrive as raw .ics attachments instead of native invites.",
                "Messages with 10+ MB attachments remain stuck in Outbox on {device} while plain-text emails deliver fine.",
                "Shared mailbox alerts for {team} arrive 25 minutes later in Outlook desktop than in webmail.",
                "Inbox rules configured to sort CI/CD alert emails stopped executing after Tuesday's Outlook update.",
                "Recipient autocomplete suggestions disappeared across Outlook compose windows following a profile rebuild.",
                "Legitimate vendor PDFs are being held in spam quarantine too aggressively for the {team} distribution list.",
                "Replies sent from our shared support mailbox duplicate across both Sent Items folders on {device}.",
                "Search indexing in Outlook desktop returns zero results for messages older than two weeks despite full cache.",
                "External calendar updates from partner domains fail to update rescheduled meeting times in Exchange.",
                "HTML images inside internal HR newsletter emails fail to load automatically on managed {device} clients.",
                "Distribution list expansion shows an outdated member roster in Outlook even after directory updates.",
            ],
        ),
        (
            "email",
            "high",
            [
                "All outbound emails from our support alias are bouncing with '{code} Relay access denied' since 08:30 AM.",
                "Exchange Online stays 'Disconnected' in Outlook on {device}, blocking all incoming and outgoing mail.",
                "Our {team} shared mailbox returns '554 5.2.2 mailbox full' to customers despite purging deleted folders.",
                "Recurring executive all-hands calendar invitations vanished from 14 staff calendars after a delegate edit.",
                "Automated password-reset and billing emails from our internal SMTP relay are backing up and timing out.",
                "Outlook crashes immediately on startup with an OST corruption error right before a customer escalation call.",
                "External partner domains report our outbound mail IP is throttled and delivering contracts four hours late.",
                "All inbound emails containing signed PDF attachments from legal counsel are stripped by the mail gateway filter.",
                "DKIM signing keys appear mismatched on our secondary mail domain, causing major customers to reject messages.",
                "IMAP/SMTP relay credentials for our ticketing daemon stopped authenticating after overnight Exchange patching.",
                "Shared mailbox permissions disappeared for the entire {team} escalation desk after directory sync.",
                "Auto-responder loops between our support alias and a client portal are flooding the mailbox queue.",
            ],
        ),
        (
            "email",
            "critical",
            [
                "Company-wide mail outage: Exchange outbound SMTP connector is rejecting all external mail ({code}).",
                "Active phishing campaign spoofing executive display names bypassed quarantine and hit 200+ employee inboxes.",
                "Production mail gateway is down across all offices; zero inbound or outbound corporate email is flowing.",
                "Mail routing loop is bouncing all customer support replies across every regional mailbox simultaneously.",
                "Compromised employee mailbox is blasting external phishing links via internal distribution lists; urgent block needed.",
                "Microsoft 365 Exchange transport service outage halted all automated alert and customer notification emails globally.",
            ],
        ),
        # --- ACCESS AND ACCOUNTS ---
        (
            "access_and_accounts",
            "low",
            [
                "Please grant read-only Looker dashboard access for a new {team} analyst starting next Monday.",
                "Could you share the rotation schedule policy for non-human service account credentials in staging?",
                "Please upgrade my GitHub organization role from outside collaborator to member for {team}.",
                "Could you add our new hire to the Confluence engineering space permissions group?",
                "How do I register a hardware FIDO2 backup key in Okta self-service settings?",
                "Please enable read access to the Q4 shared drive folder for three {team} reviewers.",
            ],
        ),
        (
            "access_and_accounts",
            "medium",
            [
                "Okta MFA push prompts stopped arriving after switching phones; I need a temporary MFA enrollment reset.",
                "SSO login to Workday enters a redirect loop and fails with {code} on my {device}.",
                "I have read permissions on the staging S3 bucket but get AccessDenied when uploading {team} artifacts.",
                "My Active Directory password expired while traveling and self-service SMS verification fails.",
                "A newly onboarded engineer at {location} is missing the SSO application tile for Snowflake.",
                "Temporary elevated role assignment for database debugging expired mid-session without renewal notice.",
                "Google Workspace SSO sign-in fails with SAML assertion mismatch on {device}.",
            ],
        ),
        (
            "access_and_accounts",
            "high",
            [
                "My corporate account is locked out after an automated CLI retry loop and I am completely blocked from work.",
                "Okta Verify rejects valid 6-digit TOTP codes for three {team} engineers ahead of today's release.",
                "SSH bastion certificates for the {location} pod expired early, blocking all production jump-host logins.",
                "RBAC group sync broke after an identity provider change and revoked on-call admin permissions.",
                "Service account token for nightly ETL pipelines was deactivated unexpectedly, halting {team} jobs.",
            ],
        ),
        (
            "access_and_accounts",
            "critical",
            [
                "Org-wide SSO identity provider outage: staff across all offices receive {code} on every login attempt.",
                "Suspected credential stuffing attack triggered simultaneous Active Directory lockouts for 80+ employees.",
                "Terminated contractor session token remains active in production admin portal; immediate revocation required.",
            ],
        ),
        # --- NETWORK ---
        (
            "network",
            "low",
            [
                "Could you send guest Wi-Fi VLAN onboarding credentials for visiting auditors at {location}?",
                "Is split-tunneling enabled on the corporate VPN profile for documentation downloads?",
                "Which internal DNS search domain should we configure for Ubuntu laptops at {location}?",
            ],
        ),
        (
            "network",
            "medium",
            [
                "Corporate Wi-Fi at {location} drops packets every 10 minutes on my {device} while Ethernet stays stable.",
                "Internal DNS resolution over WireGuard VPN takes 8+ seconds from {location}.",
                "Firewall policy appears to block outbound port 8443 to our sandbox API from the {team} subnet.",
            ],
        ),
        (
            "network",
            "high",
            [
                "VPN keeps dropping every 15 minutes since this morning and I cannot reach the file server ({code}).",
                "Conference wing switch at {location} lost uplink, disconnecting all Ethernet jacks and VoIP phones.",
                "Packet loss exceeded 25% on the {location} WAN link, breaking video calls for {team}.",
            ],
        ),
        (
            "network",
            "critical",
            [
                "Complete corporate VPN gateway outage: remote employees globally cannot connect to internal systems.",
                "Core firewall HA failover failed at {location}, cutting off all office internet and datacenter traffic.",
            ],
        ),
        # --- HARDWARE ---
        (
            "hardware",
            "low",
            [
                "Could I request a replacement ergonomic mouse and USB-C adapter at {location}?",
                "The wireless keyboard battery latch broke at my {location} desk; can I swap it at IT pickup?",
            ],
        ),
        (
            "hardware",
            "medium",
            [
                "My Thunderbolt dock on {device} stops charging and drops external monitors after sleep wake.",
                "The 4th-floor laser printer jams on every duplex print job with a paper feed roller fault.",
                "My laptop cooling fan rattles loudly and CPU temperatures spike to 95C even while idle.",
            ],
        ),
        (
            "hardware",
            "high",
            [
                "My {device} battery swelled overnight and lifted the trackpad; I need a loaner laptop immediately.",
                "Workstation fails to POST after a power blip, blinking an amber motherboard diagnostic LED.",
            ],
        ),
        (
            "hardware",
            "critical",
            [
                "Primary NAS chassis at {location} flagged two failed drive bays simultaneously with degraded RAID.",
                "Server room UPS battery bank hit thermal shutdown and dropped power to rack B switches.",
            ],
        ),
        # --- SOFTWARE ---
        (
            "software",
            "low",
            [
                "Can I have a JetBrains PyCharm Pro license assigned for Python work on my {device}?",
                "Where do I install the approved PDF markup tool from the self-service software catalog?",
            ],
        ),
        (
            "software",
            "medium",
            [
                "Docker Desktop crashes on launch with a VM daemon error after upgrading macOS on {device}.",
                "Excel hangs for 30 seconds whenever {team} analysts refresh PowerQuery data connections.",
                "Jira webhook integration throws HTTP 422 validation errors following our client SDK upgrade.",
            ],
        ),
        (
            "software",
            "high",
            [
                "Latest endpoint agent rollout caused continuous BSOD boot loops across 12 {team} laptops.",
                "ERP billing module crashes during month-end ledger export with unhandled exception {code}.",
            ],
        ),
        (
            "software",
            "critical",
            [
                "Production PostgreSQL migration locked the core CRM tables; customer portal returns HTTP 500 globally.",
                "Critical memory leak crash in the API gateway software is restarting all worker pods every 40 seconds.",
            ],
        ),
        # --- OTHER ---
        (
            "other",
            "low",
            [
                "Could you share a copy of last quarter's cloud tooling invoice for the {team} cost center?",
                "What is the return shipping label workflow when a summer intern ships back equipment?",
                "Who signs off on cross-department software budget transfers for {team}?",
            ],
        ),
        (
            "other",
            "medium",
            [
                "Vendor invoice #48219 bills the wrong license seat count for November—please review with billing.",
                "We need instructions for updating supplier tax and contact details in the procurement portal.",
            ],
        ),
        (
            "other",
            "high",
            [
                "Annual supplier renewal wire failed verification and vendor threatened service suspension tomorrow.",
                "Compliance audit requires signed Q3 procurement approval records before 5 PM today.",
            ],
        ),
    ]

    # Also allow hardware / network / access / email expansions with realistic scenario depth
    additional_scenarios: list[tuple[str, str, list[str]]] = [
        (
            "network",
            "low",
            [
                "Could you whitelist the staging webhook IP range on the {location} outbound NAT rule?",
                "What static DNS resolver IP should we configure on our {location} lab subnet?",
                "How do I enable split-horizon DNS when running Docker containers over VPN on {device}?",
            ],
        ),
        (
            "network",
            "medium",
            [
                "Wi-Fi roaming between 2nd and 3rd floor access points at {location} drops SSH sessions every few minutes.",
                "Corporate proxy authentication keeps timing out on {device} whenever pulling container layers.",
                "VPN throughput dropped below 2 Mbps from {location}, making screen sharing laggy for {team}.",
                "Site-to-site IPsec tunnel between {location} and AWS us-east-1 experiences intermittent packet drops.",
            ],
        ),
        (
            "network",
            "high",
            [
                "GlobalProtect VPN fails TLS handshake with certificate timeout for all remote {team} staff.",
                "Core switch port-channel flap at {location} cut off wired Ethernet across the entire north wing.",
                "BGP route flapping at {location} is causing 40% packet loss to our cloud git repositories.",
            ],
        ),
        (
            "hardware",
            "low",
            [
                "Can I order a second USB-C monitor cable and laptop stand for my desk at {location}?",
                "My headset ear cushion tore after two years of use; could IT swap in a spare set?",
                "Could you assign a spare Kensington laptop lock before my travel to {location}?",
            ],
        ),
        (
            "hardware",
            "medium",
            [
                "External 27-inch Dell monitor flickers black every 5 minutes over DisplayPort from my {device}.",
                "Badge reader at {location} 4th-floor lab intermittently fails to beep or unlock.",
                "Laptop keyboard 'E' and 'R' keys double-register or stick on my {device} during typing.",
                "Conference room Logitech Rally bar microphone array is not detected over USB by the room PC.",
                "Desktop workstation power button requires 3-4 presses before the PSU spins up.",
            ],
        ),
        (
            "hardware",
            "high",
            [
                "NVMe SSD on my {device} started throwing SMART read failures and freezing the OS every 10 minutes.",
                "USB-C charging ports on my {device} stopped accepting power completely; battery is at 4%.",
                "Main warehouse Zebra thermal shipping printer stopped feeding labels and shows printhead fault.",
                "Audio codec board on our executive boardroom hub failed right before tomorrow's board call.",
            ],
        ),
        (
            "access_and_accounts",
            "medium",
            [
                "After my name change in HRIS, my SSO username and Git email mismatch block access to internal tools.",
                "Okta group membership for {team} read-write Snowflake roles did not propagate after approval.",
                "VPN client rejects my Active Directory credentials even though I can sign into webmail fine.",
            ],
        ),
        (
            "access_and_accounts",
            "high",
            [
                "On-call engineer cannot assume the production IAM break-glass role due to expired MFA policy.",
                "Bulk password expiry locked out 15 {team} contractors ahead of sprint handoff.",
            ],
        ),
        (
            "email",
            "medium",
            [
                "Shared calendar room booking conflicts are not auto-declining double-booked slots in Exchange.",
                "Outlook Mac client on {device} fails to render S/MIME signed emails from our legal counsel.",
            ],
        ),
        (
            "email",
            "high",
            [
                "Inbound support ticket ingestion mailbox stopped polling IMAP/OAuth2 since 06:00 UTC.",
                "DMARC alignment failure is causing all customer invoice emails from our EU domain to bounce.",
            ],
        ),
    ]
    scenario_bank.extend(additional_scenarios)

    records: list[dict[str, Any]] = []
    cluster_counter = 0
    for cat, pri, templates in scenario_bank:
        for tmpl in templates:
            cluster_counter += 1
            cluster_id = f"aug_cluster_{cluster_counter:04d}"
            n_variants = 5 if cat in {"email", "hardware"} else (4 if cat == "access_and_accounts" else 3)
            seen_local: set[str] = set()
            for v_idx in range(n_variants):
                base = tmpl.format(
                    team=rng.choice(teams),
                    location=rng.choice(locations),
                    device=rng.choice(devices),
                    code=rng.choice(error_codes),
                )
                elab = rng.choice(elaborations).format(
                    team=rng.choice(teams),
                    location=rng.choice(locations),
                    device=rng.choice(devices),
                    code=rng.choice(error_codes),
                )
                if v_idx % 3 == 0:
                    text = f"{rng.choice(openings_concise)} {base}".strip()
                elif v_idx % 3 == 1:
                    text = f"{rng.choice(openings_email)}{base} {elab}\n\nPlease advise on next steps."
                else:
                    text = f"{rng.choice(openings_email)}{elab} Specifically: {base}".strip()

                norm = normalize_text(text)
                if norm in seen_local:
                    continue
                seen_local.add(norm)
                records.append(
                    {
                        "text": text,
                        "category": cat,
                        "priority": pri,
                        "source": "paraphrase_augmented",
                        "cluster_id": cluster_id,
                        "raw_queue": None,
                    }
                )
    return records


def load_and_curate_seed_records(raw_dir: Path) -> list[dict[str, Any]]:
    """Download raw Tobi-Bueck CSVs if absent and extract clean mapped English seed tickets."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for fname in RAW_FILES:
        local_path = raw_dir / fname
        if not local_path.exists():
            hf_hub_download(
                repo_id=REPO_ID,
                filename=fname,
                repo_type="dataset",
                local_dir=raw_dir,
            )
        frames.append(pd.read_csv(local_path))

    df = pd.concat(frames, ignore_index=True)
    df = df[df["language"].astype(str).str.lower() == "en"].copy()
    df["text"] = [clean_ticket_text(s, b) for s, b in zip(df["subject"], df["body"])]
    df = df[df["text"].str.len() >= 50].copy()
    df["norm_hash"] = df["text"].map(text_hash)
    df = df.drop_duplicates(subset=["norm_hash"]).reset_index(drop=True)

    seeds: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        cat, pri = _classify_seed_row(row, row["text"])
        if cat is None or pri is None:
            continue
        seeds.append(
            {
                "text": row["text"],
                "category": cat,
                "priority": pri,
                "source": "tobi_bueck_seed",
                "cluster_id": f"seed_{row['norm_hash']}",
                "raw_queue": str(row.get("queue", "")),
            }
        )
    return seeds


def deduplicate_near_duplicates(
    records: list[dict[str, Any]],
    cosine_threshold: float = 0.85,
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate exact and TF-IDF near-duplicate records within a record pool."""
    if not records:
        return [], 0

    seen_hashes: set[str] = set()
    unique_records: list[dict[str, Any]] = []
    for rec in records:
        h = text_hash(rec["text"])
        if h not in seen_hashes:
            seen_hashes.add(h)
            unique_records.append(rec)

    texts = [r["text"] for r in unique_records]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000, strip_accents="unicode")
    mat = vec.fit_transform(texts)

    keep_mask = np.ones(len(unique_records), dtype=bool)
    batch_size = 512
    for start in range(0, len(unique_records), batch_size):
        end = min(start + batch_size, len(unique_records))
        sims = cosine_similarity(mat[start:end], mat[:end])
        for i in range(end - start):
            global_i = start + i
            if not keep_mask[global_i]:
                continue
            row_sims = sims[i, :global_i]
            if global_i > 0 and np.any((row_sims >= cosine_threshold) & keep_mask[:global_i]):
                keep_mask[global_i] = False

    kept = [rec for rec, flag in zip(unique_records, keep_mask) if flag]
    return kept, len(records) - len(kept)


def stratified_cluster_split(
    records: list[dict[str, Any]],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records 70/15/15 stratified by (category, priority) while keeping cluster_id intact."""
    rng = random.Random(seed)
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        clusters[rec["cluster_id"]].append(rec)

    strata_clusters: dict[tuple[str, str], list[list[dict[str, Any]]]] = defaultdict(list)
    for items in clusters.values():
        strata_clusters[(items[0]["category"], items[0]["priority"])].append(items)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []

    for stratum in sorted(strata_clusters.keys()):
        group_list = strata_clusters[stratum]
        rng.shuffle(group_list)
        total_items = sum(len(g) for g in group_list)
        target_val = round(total_items * ratios[1])
        target_test = round(total_items * ratios[2])

        val_n, test_n = 0, 0
        for g in group_list:
            if test_n < target_test and (test_n + len(g) <= target_test + 2 or test_n == 0):
                test.extend(g)
                test_n += len(g)
            elif val_n < target_val and (val_n + len(g) <= target_val + 2 or val_n == 0):
                val.extend(g)
                val_n += len(g)
            else:
                train.extend(g)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def audit_and_prune_cross_split_leakage(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    test: list[dict[str, Any]],
    leakage_threshold: float = 0.80,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Verify and prune any near-duplicate overlap across train/val/test."""
    train_texts = [r["text"] for r in train]
    val_texts = [r["text"] for r in val]
    test_texts = [r["text"] for r in test]

    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=1, max_features=30000, strip_accents="unicode")
    vec.fit(train_texts + val_texts + test_texts)
    m_train = vec.transform(train_texts)
    m_val = vec.transform(val_texts)
    m_test = vec.transform(test_texts)

    def _max_cross_sim(m_a: Any, m_b: Any) -> np.ndarray:
        max_vals = np.zeros(m_a.shape[0], dtype=np.float32)
        for start in range(0, m_a.shape[0], 256):
            end = min(start + 256, m_a.shape[0])
            sims = cosine_similarity(m_a[start:end], m_b)
            max_vals[start:end] = sims.max(axis=1)
        return max_vals

    val_vs_train = _max_cross_sim(m_val, m_train)
    test_vs_train = _max_cross_sim(m_test, m_train)
    test_vs_val = _max_cross_sim(m_test, m_val)

    pruned_val = [r for r, s in zip(val, val_vs_train) if s < leakage_threshold]
    pruned_test = [
        r
        for r, s_tr, s_va in zip(test, test_vs_train, test_vs_val)
        if s_tr < leakage_threshold and s_va < leakage_threshold
    ]

    train_hashes = {text_hash(r["text"]) for r in train}
    val_hashes = {text_hash(r["text"]) for r in pruned_val}
    test_hashes = {text_hash(r["text"]) for r in pruned_test}

    m_val_clean = vec.transform([r["text"] for r in pruned_val])
    m_test_clean = vec.transform([r["text"] for r in pruned_test])

    audit = {
        "leakage_threshold": leakage_threshold,
        "pruned_from_val": len(val) - len(pruned_val),
        "pruned_from_test": len(test) - len(pruned_test),
        "exact_overlap_train_val": len(train_hashes & val_hashes),
        "exact_overlap_train_test": len(train_hashes & test_hashes),
        "exact_overlap_val_test": len(val_hashes & test_hashes),
        "post_prune_max_sim_val_train": round(float(_max_cross_sim(m_val_clean, m_train).max()), 4),
        "post_prune_max_sim_test_train": round(float(_max_cross_sim(m_test_clean, m_train).max()), 4),
        "post_prune_max_sim_test_val": round(float(_max_cross_sim(m_test_clean, m_val_clean).max()), 4),
    }
    return train, pruned_val, pruned_test, audit


def build_dataset(
    raw_dir: Path = Path("data/raw"),
    out_dir: Path = Path("data/processed"),
    target_total: int = 3600,
    seed: int = 42,
) -> dict[str, Any]:
    """Build curated, deduplicated, leakage-audited JSONL splits."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and filtering Tobi-Bueck/customer-support-tickets seed records...")
    seeds = load_and_curate_seed_records(raw_dir)
    print(f"Raw mapped English seeds: {len(seeds)}")

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in seeds:
        by_cat[rec["category"]].append(rec)

    print("Available clean seed counts:", {c: len(by_cat[c]) for c in CATEGORIES})

    seed_caps = {
        "software": 1300,
        "network": 900,
        "hardware": 500,
        "other": 900,
        "access_and_accounts": 500,
        "email": 200,
    }
    sampled_seeds: list[dict[str, Any]] = []
    for cat in CATEGORIES:
        items = by_cat[cat]
        rng.shuffle(items)
        sampled_seeds.extend(items[: seed_caps[cat]])

    aug_records = _build_augmented_scenarios(rng)
    print(f"Generated paraphrase-augmented records: {len(aug_records)}")

    deduped_seeds, seed_dups_removed = deduplicate_near_duplicates(sampled_seeds, cosine_threshold=0.85)
    print(f"Seed records after TF-IDF near-dup removal (>=0.85): {len(deduped_seeds)} (removed {seed_dups_removed})")

    target_per_cat = {
        "software": 1000,
        "network": 680,
        "hardware": 380,
        "other": 720,
        "access_and_accounts": 480,
        "email": 340,
    }

    combined_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in deduped_seeds:
        combined_by_cat[rec["category"]].append(rec)

    aug_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in aug_records:
        aug_by_cat[rec["category"]].append(rec)

    final_pool: list[dict[str, Any]] = []
    for cat in CATEGORIES:
        seed_cat = combined_by_cat[cat]
        aug_cat = aug_by_cat[cat]
        rng.shuffle(seed_cat)
        rng.shuffle(aug_cat)

        cap = int(round(target_per_cat[cat] * (target_total / 3600.0)))
        n_aug = min(len(aug_cat), max(cap - len(seed_cat), min(100, cap // 4)))
        n_seed = min(len(seed_cat), cap - n_aug)
        chosen = seed_cat[:n_seed] + aug_cat[:n_aug]
        if len(chosen) < cap:
            extra = (seed_cat[n_seed:] + aug_cat[n_aug:])[: cap - len(chosen)]
            chosen.extend(extra)
        final_pool.extend(chosen)

    train_raw, val_raw, test_raw = stratified_cluster_split(final_pool, seed=seed)
    train, val, test, leakage_audit = audit_and_prune_cross_split_leakage(
        train_raw, val_raw, test_raw, leakage_threshold=0.80
    )

    idx_counter = 1
    splits = {"train": train, "val": val, "test": test}
    all_records_for_audit: list[dict[str, Any]] = []
    for split_name, items in splits.items():
        out_path = out_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item in items:
                record = {
                    "id": f"tkt_{idx_counter:05d}",
                    "text": item["text"],
                    "category": item["category"],
                    "priority": item["priority"],
                    "source": item["source"],
                    "cluster_id": item["cluster_id"],
                }
                idx_counter += 1
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                all_records_for_audit.append({"split": split_name, **record})

    audit_df = pd.DataFrame(all_records_for_audit)
    sampled_indices = (
        audit_df.groupby(["split", "category"], group_keys=False)
        .sample(frac=0.10, random_state=seed)
        .index
    )
    audit_sample = audit_df.loc[sampled_indices].reset_index(drop=True)
    audit_sample["manual_verified_label_ok"] = ""
    audit_sample["audit_note"] = ""
    audit_sample.to_csv(out_dir / "audit_sample_10pct.csv", index=False)

    stats: dict[str, Any] = {
        "seed": seed,
        "seed_dataset": REPO_ID,
        "seed_license": "cc-by-nc-4.0",
        "seed_near_duplicates_removed": seed_dups_removed,
        "total_records": sum(len(v) for v in splits.values()),
        "leakage_audit": leakage_audit,
        "audit_sample_size": len(audit_sample),
        "splits": {},
    }
    for split_name, items in splits.items():
        cat_counts = dict(Counter(r["category"] for r in items))
        pri_counts = dict(Counter(r["priority"] for r in items))
        src_counts = dict(Counter(r["source"] for r in items))
        avg_chars = round(float(np.mean([len(r["text"]) for r in items])), 1)
        stats["splits"][split_name] = {
            "count": len(items),
            "categories": {c: cat_counts.get(c, 0) for c in CATEGORIES},
            "priorities": {p: pri_counts.get(p, 0) for p in PRIORITIES},
            "sources": src_counts,
            "avg_char_length": avg_chars,
        }

    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated TickRoute ticket dataset splits.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--target-total", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        target_total=args.target_total,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
