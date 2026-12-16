---
layout: post
title: "Day 01 · The PDE exam and how to prepare"
description: "What the Google Cloud Professional Data Engineer exam really tests, and a 30-day plan to get ready for it."
date: 2026-12-16 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 1
post_type: lesson
tags: [gcp, data-engineering, certification]
---

The Google Cloud Professional Data Engineer (PDE) certification is not a memory test. It checks whether you can look at a business problem and pick the right data architecture on Google Cloud, and explain why the other options are worse. That is the skill this 30-day series trains.

<!--more-->

## Why it matters

Most data teams don't fail because they can't write SQL. They fail because they pick a database that doesn't scale, a streaming design that loses events, or a warehouse layout that makes every query expensive. The PDE exam is built around exactly those decisions, which is why it's worth studying even if you never sit the exam.

## The essentials

### What the exam looks like

At the time of writing, the exam is a proctored, multiple-choice test of around two hours with roughly 50 to 60 questions. Google recommends several years of industry experience, including at least one year designing solutions on Google Cloud. Formats, prices and topics change, so **always check the official certification page before you book**.

### What it tests

The official exam guide groups the content into five domains:

| Domain | What it really asks you |
| --- | --- |
| Designing data processing systems | Can you choose an architecture that meets requirements for scale, cost, security and reliability? |
| Ingesting and processing data | Batch or streaming? Dataflow, Dataproc or something simpler? |
| Storing data | Which storage service fits the access pattern? |
| Preparing and using data for analysis | How do you model, transform and share data for analysts and ML? |
| Maintaining and automating data workloads | How do you orchestrate, monitor and keep pipelines cheap and healthy? |

Security and governance (IAM, encryption, data protection) appear across all five.

### How questions are written

Expect short business scenarios: *"A retail company ingests 2 TB of clickstream per day and needs dashboards updated within a minute..."* followed by four plausible answers. Usually two options are clearly wrong and two are close. The winning answer is the one that meets **every** requirement in the scenario, often with the least operational effort.

That last part matters: when two answers both work, Google tends to favor the **managed, serverless** option.

## When to use this plan, and when not to

This series works best if you already know basic SQL and have some idea of what a data pipeline is. You don't need prior Google Cloud experience; Day 2 starts with the fundamentals.

If you already work on GCP every day, skim Week 1 and focus on the practice posts. They're where gaps show up.

The plan:

- **Week 1 (Days 1 to 7): foundations.** GCP basics, Cloud Storage, core data concepts, BigQuery.
- **Week 2 (Days 8 to 14): ingestion and processing.** Pub/Sub, Dataflow, Dataproc, migration, orchestration.
- **Week 3 (Days 15 to 21): storage and modeling.** Choosing databases, Bigtable, Spanner, BigQuery modeling, governance.
- **Week 4 (Days 22 to 28): advanced.** Security, operations, cost, ML, disaster recovery, reference architectures.
- **Days 29 and 30: exam prep.** Two mock exams and an exam-day strategy.

The full calendar is on the [series page]({{ '/gcp-pde-30-days/' | relative_url }}).

## Exam tips

- Read the **last sentence** of each question first. It tells you what is actually being asked (cheapest? fastest? least maintenance?).
- Underline the constraints: latency, data volume, global vs regional, compliance. Each one eliminates options.
- Prefer managed services unless the scenario gives a reason not to (existing Spark code, a specific open-source tool, custom hardware).
- Beware of answers that work but add unnecessary components. Simpler usually wins.
- Hands-on practice beats reading. Use the free tier or a sandbox project to try each service at least once.

## How to study with this series

1. Read the lesson each morning (15 to 20 minutes).
2. Do the practice post without looking at the answers, then check them.
3. Keep a "mistakes log": one line for every question you got wrong and why.
4. Review the log on recap days (7, 14, 21) and before the mock exams.

## Tomorrow

Day 2 covers **GCP fundamentals for data**: projects, IAM, regions and billing, the base everything else builds on. Follow along on the [series page]({{ '/gcp-pde-30-days/' | relative_url }}).
