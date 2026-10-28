---
license: cc-by-nc-4.0
language:
- en
task_categories:
- text-classification
size_categories:
- 1K<n<10K
tags:
- support-tickets
- it-helpdesk
- ticket-routing
- lora
- peft
---

# TickRoute Dataset Card

## Overview

The **TickRoute** dataset (`3,136` English IT and customer support tickets) is curated for joint **category routing** (6 classes) and **priority triage** (4 classes) using small language models.

- **Primary Seed Dataset:** [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (`CC-BY-NC-4.0`, `aa_dataset-tickets-multi-lang-5-2-50-version.csv` and `dataset-tickets-multi-lang-4-20k.csv`).
- **License:** **CC-BY-NC-4.0** (inherited from `Tobi-Bueck/customer-support-tickets`, Non-Commercial).
- **Seed vs. Paraphrase Augmentation Share:** `2,589` curated real seed tickets (`82.6%`) + `547` cluster-isolated enterprise IT paraphrase tickets (`17.4%`, used primarily to expand `email`, `hardware`, `access_and_accounts`, and `critical` coverage and remove ticket-length shortcuts across classes).

## Label Schema

### Categories (6 classes)

| Category ID | Scope |
|---|---|
| `network` | VPN, Wi-Fi, LAN/Ethernet, DNS, DHCP, firewall, proxy, packet loss, and routing outages. |
| `access_and_accounts` | SSO, MFA/2FA, password resets, account lockouts, RBAC permissions, and access requests. |
| `software` | Enterprise/desktop applications, SaaS platforms, crashes, bugs, installations, licenses, and API integrations. |
| `hardware` | Laptops, workstations, monitors, printers, docks, batteries, storage drives, and physical device faults. |
| `email` | Outlook/Exchange/SMTP/IMAP delivery, bounces, shared mailboxes, calendar sync, and spam/phishing filters. |
| `other` | Billing/invoicing, procurement, marketing/sales inquiries, HR admin questions, and general non-IT tickets. |

### Priorities (4 classes)

| Priority ID | Scope |
|---|---|
| `low` | Informational question, how-to request, or minor issue with an easy workaround. |
| `medium` | Single-user impairment or partial feature degradation without immediate deadline risk. |
| `high` | Severe blocker, recurring team disruption, or urgent deadline-sensitive failure. |
| `critical` | Organization-wide outage, active security/data-breach incident, or total work stoppage. |

## Data Format (JSONL)

Each line in `data/processed/{train,val,test}.jsonl` is a JSON object:

```json
{"id": "tkt_00001", "text": "VPN keeps dropping every 20 minutes since this morning, I can't reach the file server.", "category": "network", "priority": "high", "source": "paraphrase_augmented", "cluster_id": "aug_cluster_0065"}
```

## Split & Class Distributions (`seed = 42`)

Stratified by `(category, priority)` and grouped by `cluster_id` (`70% train / 15% val / 15% test`):

| Split | Total | `network` | `access_and_accounts` | `software` | `hardware` | `email` | `other` | Avg Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 2,203 | 362 | 262 | 698 | 184 | 191 | 506 | 390.1 |
| `val` | 465 | 74 | 58 | 147 | 40 | 43 | 103 | 399.9 |
| `test` | 468 | 78 | 55 | 146 | 41 | 42 | 106 | 388.2 |
| **Total** | **3,136** | **514** | **375** | **991** | **265** | **276** | **715** | **391.3** |

Priority counts across splits:

| Split | `low` | `medium` | `high` | `critical` |
|---|---:|---:|---:|---:|
| `train` | 481 | 926 | 696 | 100 |
| `val` | 100 | 193 | 146 | 26 |
| `test` | 101 | 199 | 147 | 21 |
| **Total** | **682** | **1,318** | **989** | **147** |

## Quality Checks & Leakage Audit

1. **Exact Deduplication:** Normalized SHA-256 hashes ensure `0` exact duplicate tickets exist within or across splits (`exact_overlap_train_val = 0`, `exact_overlap_train_test = 0`, `exact_overlap_val_test = 0`).
2. **Upstream Seed Near-Duplicate Removal:** `97` near-duplicate English seed tickets with TF-IDF 1–2-gram cosine similarity `>= 0.85` were removed prior to splitting.
3. **Cluster-Isolated Splitting & Post-Split Leakage Pruning:** Paraphrase clusters remain wholly inside a single split, and cross-split TF-IDF 1–3-gram verification pruned `16` validation and `12` test candidates exceeding `0.80` cosine similarity. Maximum post-prune cross-split cosine similarities are `0.7900` (val vs. train), `0.7893` (test vs. train), and `0.7988` (test vs. val).
4. **10% Stratified Manual Quality Audit (`n = 314`):** A random 10% stratified checklist (`data/processed/audit_sample_10pct.csv`) was inspected. Roughly `~90%` of audited tickets exhibit unambiguous category/priority alignment, while `~10%` reflect genuine real-world multi-domain overlap (e.g., `"SaaS crashes on laptop"` spanning `software`/`hardware`, or `"login failures on platform"` spanning `access_and_accounts`/`network`).
