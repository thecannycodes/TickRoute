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

