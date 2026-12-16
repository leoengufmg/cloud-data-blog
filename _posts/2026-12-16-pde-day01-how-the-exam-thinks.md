---
layout: post
title: "How the PDE exam thinks, and how to prepare for it"
description: "The certification doesn't test whether you remember services. It tests whether you can pick the right architecture under constraints. Here's how to train that skill."
date: 2026-12-16 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 1
domains: [All five]
tags: [gcp, data-engineering, certification]
---

The Google Cloud Professional Data Engineer (PDE) exam is a design review in disguise. Every question hands you a business situation and asks which architecture you would ship. Today's guide explains how those questions are built, gives you a decision lens you'll use for the next 29 days, and ends with a short diagnostic so you know where to focus.

<!--more-->

## What the exam covers

At the time of writing, the exam is a proctored, multiple-choice test of about two hours with roughly 50 to 60 questions. Google recommends several years of industry experience, including at least one year designing solutions on Google Cloud. Formats and topics change, so confirm the current details on Google Cloud's official certification page before you book.

The official exam guide groups the content into five domains. Here is what each one is really asking:

| Domain | The question behind it | Where we cover it |
| --- | --- | --- |
| Designing data processing systems | Does your architecture meet the requirements for scale, cost, security and reliability? | Days 4, 15, 27, 28 |
| Ingesting and processing data | Batch or streaming? Which processing engine, and why? | Days 8 to 13 |
| Storing data | Which storage service matches the access pattern? | Days 3, 5, 6, 16 to 19 |
| Preparing and using data for analysis | How do you model, transform and share data for analysts and ML? | Days 18, 20, 26 |
| Maintaining and automating workloads | How do you orchestrate, monitor and keep pipelines cheap and healthy? | Days 13, 24, 25 |

Security and governance appear in all five, which is why they get their own days (19, 22 and 23).

<div class="callout callout-key" markdown="1">
**Key idea.** You won't be asked to recite a product's features. You'll be asked to choose between two or three services that could all work, and to pick the one that fits the constraints best.
</div>

<div class="check" markdown="1">
**Check yourself.** A question describes a nightly pipeline that keeps failing and asks how to get alerted and retry automatically. Which domain is it testing?

- A. Storing data
- B. Maintaining and automating data workloads
- C. Preparing and using data for analysis
- D. Ingesting and processing data

<details markdown="1">
<summary>Show answer</summary>

**B.** Alerting, retries and scheduling are operations concerns. The pipeline already exists; the question is how to keep it healthy. Revisit [the domain table](#what-the-exam-covers).
</details>
</div>

## How a question is built

Almost every question follows the same shape. Once you see it, you can take questions apart instead of guessing.

<figure class="diagram">
<ol class="flow">
<li><strong>Scenario</strong><span>Who they are and what they already have</span></li>
<li><strong>Constraints</strong><span>Latency, volume, cost, team size, compliance</span></li>
<li><strong>Goal</strong><span>Usually the last sentence</span></li>
<li><strong>Eliminate</strong><span>Options that break any constraint</span></li>
<li><strong>Choose</strong><span>The one with the least operational effort</span></li>
</ol>
<figcaption class="diagram-caption">Read every question in this order.</figcaption>
</figure>

Let's dissect an example written for this guide:

> A media company collects about 3 TB of player events per day from mobile apps. Product managers want dashboards that reflect activity within a minute. The data team is small and doesn't want to manage servers. **What should they build?**

1. **Scenario:** high-volume event data from apps.
2. **Constraints:** near real time (under a minute), small team, no servers to manage.
3. **Goal:** an ingestion and analytics architecture.
4. **Eliminate:** anything batch (a nightly job breaks the one-minute constraint) and anything self-managed (a Kafka cluster on VMs breaks the small-team constraint).
5. **Choose:** managed streaming ingestion into a serverless warehouse, for example Pub/Sub into BigQuery, with Dataflow in between if events need transforming.

<div class="callout callout-trap" markdown="1">
**Common trap.** Options that *work* but add components the scenario never asked for. If one answer is three services and another is one, and both meet every constraint, the simpler one usually wins.
</div>

<div class="check" markdown="1">
**Check yourself.** In the media company example, which option should you eliminate first?

- A. Pub/Sub feeding BigQuery
- B. A nightly batch load from Cloud Storage into BigQuery
- C. Pub/Sub, then Dataflow, then BigQuery
- D. BigQuery with dashboards on top

<details markdown="1">
<summary>Show answer</summary>

**B.** A nightly load can't meet the "within a minute" constraint, so it's out before you compare anything else. A and C are both plausible depending on whether events need transforming. Revisit [how a question is built](#how-a-question-is-built).
</details>
</div>

## The decision lens: signals in the scenario

Scenarios hint at the right service through a few recurring signals. This table is the lens we'll sharpen all month. Treat it as a starting point, not a rulebook: each row gets a full day later.

| When the scenario says | Think first of | Deep dive |
| --- | --- | --- |
| Analytics with SQL over very large data, serverless | BigQuery | Days 5, 6, 18 |
| Events arriving continuously from many producers | Pub/Sub | Day 8 |
| New batch or streaming pipeline, autoscaling, little ops | Dataflow | Days 9, 10 |
| Existing Spark or Hadoop jobs, minimal code changes | Dataproc | Day 11 |
| Very low-latency reads and writes by key, huge scale | Bigtable | Day 16 |
| Relational and strongly consistent across regions | Spanner | Day 17 |
| Standard relational app database, single region | Cloud SQL or AlloyDB | Day 17 |
| Files of any kind, data lake, cheap long-term storage | Cloud Storage | Day 3 |
| Workflow with dependencies, team knows Airflow | Cloud Composer | Day 13 |

<div class="callout callout-tip" markdown="1">
**Exam tip.** When two answers both satisfy every requirement, prefer the **managed or serverless** one. Choose a self-managed or cluster-based option only when the scenario gives a reason: existing code, a specific open-source tool, or special configuration.
</div>

<div class="check" markdown="1">
**Check yourself.** A retailer has 200 Spark jobs on premises and must move to Google Cloud this quarter with as few code changes as possible. What fits best?

- A. Rewrite the jobs in Apache Beam and run them on Dataflow
- B. Run the jobs on Dataproc
- C. Convert the jobs to BigQuery scheduled queries
- D. Run Spark on self-managed Compute Engine VMs

<details markdown="1">
<summary>Show answer</summary>

**B.** "Existing Spark" plus "few code changes" points straight to Dataproc. A and C mean rewriting everything. D works, but it adds cluster management that Dataproc already handles. Revisit [the decision lens](#the-decision-lens-signals-in-the-scenario).
</details>
</div>

<div class="check" markdown="1">
**Check yourself.** A fintech app needs a relational database for account balances, with strong consistency, serving users in North America and Europe with writes in both regions. What fits best?

- A. Cloud SQL with a cross-region read replica
- B. Bigtable with replication
- C. Spanner
- D. BigQuery

<details markdown="1">
<summary>Show answer</summary>

**C.** Relational, strongly consistent and multi-region writes is exactly Spanner's job. A read replica (A) doesn't accept writes in the second region. Bigtable (B) isn't relational. BigQuery (D) is for analytics, not transactions. Revisit [the decision lens](#the-decision-lens-signals-in-the-scenario).
</details>
</div>

## Your 30-day path

The series moves through five stages, from foundations to exam day. Each day is one guide like this one: concepts, diagrams, and questions tied to every section.

<figure class="diagram">
<ol class="flow">
<li class="stage--foundations"><strong>Foundations</strong><span>Days 1–7</span></li>
<li class="stage--ingest"><strong>Ingest and process</strong><span>Days 8–14</span></li>
<li class="stage--storage"><strong>Store and model</strong><span>Days 15–21</span></li>
<li class="stage--advanced"><strong>Secure and operate</strong><span>Days 22–28</span></li>
<li class="stage--exam"><strong>Exam ready</strong><span>Days 29–30</span></li>
</ol>
<figcaption class="diagram-caption">The full calendar, with links to every published day, is on the <a href="{{ '/gcp-pde-30-days/' | relative_url }}">series page</a>.</figcaption>
</figure>

How to get the most out of it:

1. **Read actively.** Answer each *Check yourself* question before opening the answer.
2. **Keep a mistakes log.** One line per wrong answer: the question's signal, what you picked, what was right and why. This is the most valuable study artifact you'll build.
3. **Touch the services.** Reading isn't enough. A sandbox project on the free tier is plenty to click through each service once.
4. **Review on recap days.** Days 7, 14 and 21 revisit your log before moving on.

## Diagnostic: find your gaps

Six quick questions across the domains. Don't aim for a score; aim to find which days to read twice. Each answer points to the day that covers it.

<div class="check" markdown="1">
**1.** Raw JSON files are read often in their first week and almost never after a year. How do you keep storage costs low with no manual work?

- A. Keep everything in the Standard class
- B. Add lifecycle rules that move objects to colder classes as they age
- C. Run a monthly script that copies old files to another bucket
- D. Load everything into BigQuery and delete the files

<details markdown="1">
<summary>Show answer</summary>

**B.** Lifecycle rules change storage class automatically by age. C is manual work; D throws away the raw data. Covered on **Day 3**.
</details>
</div>

<div class="check" markdown="1">
**2.** A query on a 5 TB BigQuery table always filters by `event_date` but scans the whole table. What is the most effective fix?

- A. Buy more slots
- B. Partition the table by `event_date`
- C. Create a view with the filter
- D. Export the table to Cloud Storage

<details markdown="1">
<summary>Show answer</summary>

**B.** Partitioning lets BigQuery skip partitions it doesn't need. More slots (A) speed the query up but don't reduce bytes scanned; a view (C) scans the same data. Covered on **Day 6**.
</details>
</div>

<div class="check" markdown="1">
**3.** Sensor events must update a dashboard within seconds, and some arrive minutes late. Which design fits?

- A. Cloud Storage and a nightly Dataproc job
- B. Pub/Sub and a streaming Dataflow pipeline with windows and allowed lateness
- C. Cloud SQL and a cron job every minute
- D. An hourly BigQuery Data Transfer Service job

<details markdown="1">
<summary>Show answer</summary>

**B.** Streaming plus late data is what Dataflow's windowing and lateness settings are for. A and D are batch; C doesn't scale for streams. Covered on **Days 8 and 10**.
</details>
</div>

<div class="check" markdown="1">
**4.** Analysts may query a customers table but must not see the email column; the support team can. What's the cleanest approach?

- A. Keep two copies of the table
- B. Column-level security with policy tags
- C. Ask analysts not to select the column
- D. Encrypt the column with a customer-managed key

<details markdown="1">
<summary>Show answer</summary>

**B.** Policy tags control access per column in a single table. Copies (A) drift; encryption at rest (D) doesn't control who sees query results. Covered on **Day 22**.
</details>
</div>

<div class="check" markdown="1">
**5.** A streaming pipeline crashes on malformed messages. The team wants it to keep running and review the bad messages later. What should they do?

- A. Add more workers
- B. Catch parsing errors and send bad records to a dead-letter destination
- C. Restart the job after each failure
- D. Switch to batch processing

<details markdown="1">
<summary>Show answer</summary>

**B.** A dead-letter path isolates bad input without stopping good data. More workers or restarts don't fix bad records. Covered on **Days 9 and 24**.
</details>
</div>

<div class="check" markdown="1">
**6.** A team wants a simple churn model trained on data already in BigQuery, using SQL and without moving data. What's the fastest path?

- A. Export to Cloud Storage and train on a VM
- B. BigQuery ML
- C. A custom model on Dataproc
- D. Stored procedures in Cloud SQL

<details markdown="1">
<summary>Show answer</summary>

**B.** BigQuery ML trains models with SQL where the data lives. Covered on **Day 26**.
</details>
</div>

**How to read your result:** five or six right means focus on the advanced weeks; three or four is a typical start; fewer than three means Week 1 will pay off the most. Either way, add every miss to your mistakes log.

## Tomorrow

Day 2 builds the base everything else sits on: **projects, IAM, regions and billing**, seen through the eyes of a data team setting up its first Google Cloud environment.
