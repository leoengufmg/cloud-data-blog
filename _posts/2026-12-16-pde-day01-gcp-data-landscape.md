---
layout: post
title: "The Google Cloud data landscape: how the pieces fit"
description: "A map of Google Cloud's data services, organized by the stages data goes through: what each service does, when to reach for it, and how they connect into one platform."
date: 2026-12-16 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 1
domains: [All five]
tags: [gcp, data-engineering, certification]
---

Google Cloud has dozens of data products, and at first it's hard to tell which ones matter and how they relate. They line up neatly, though, behind the stages every piece of data goes through: it arrives, it gets stored, it gets transformed, and someone uses it, all while it's secured and governed. This article builds that map; every later day zooms into one part of it.

<!--more-->

## The data lifecycle on Google Cloud

Almost any data platform, on any cloud, can be described with five stages. Four of them happen in order; the fifth runs across all of them.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="stage--ingest"><strong>Ingest</strong><span>Bring data in from apps, databases, files and SaaS tools</span></li>
<li class="stage--foundations"><strong>Store</strong><span>Keep it in the right shape for how it will be read</span></li>
<li class="stage--storage"><strong>Process</strong><span>Clean, join, aggregate and enrich it</span></li>
<li class="stage--exam"><strong>Analyze and serve</strong><span>Dashboards, queries and models</span></li>
</ol>
<figcaption class="diagram-caption">Governance and security apply to every stage, not just the last one.</figcaption>
</figure>

Thinking in stages does two useful things. First, it turns a long product catalog into a short list of decisions: for each stage, which service fits this workload? Second, it shows where the boundaries between services are. Most architecture problems happen at those boundaries: a streaming source feeding a batch-only store, or a transactional database being used for analytics.

<div class="callout callout-key" markdown="1">
**Key idea.** Choose services by **access pattern**, not by familiarity. The same data might be ingested as events, stored as files, processed in a stream and served from a warehouse. Each stage gets the tool that fits it.
</div>

## Ingest: getting data in

Data arrives in a few typical shapes, and each shape has a natural entry point on Google Cloud.

| Service | Source | Shape of the data |
| --- | --- | --- |
| **Pub/Sub** | Apps, devices, clickstreams | Small events, continuously |
| **Datastream** | Operational databases | Inserts, updates and deletes (CDC) |
| **Storage Transfer Service** | Other clouds, on-premises file systems | Large batches, over the network |
| **Transfer Appliance** | Data centers with very large volumes | Offline, shipped on a device |
| **BigQuery Data Transfer Service** | SaaS tools, other warehouses | Scheduled extracts |
| **Cloud Storage** | Partners and batch jobs | Files dropped in a landing bucket |

**Pub/Sub** is a global messaging service. Producers publish messages to a topic; consumers read them through subscriptions. It decouples the systems that create events from the ones that process them, absorbs traffic spikes, and keeps messages until they're acknowledged. We'll go deep on it on Day 8.

**Datastream** reads the change log of databases such as MySQL, PostgreSQL, Oracle and SQL Server and replicates changes with low latency into BigQuery or Cloud Storage. It's the usual answer when analytics needs to stay close to real time without putting query load on the production database.

The transfer services cover bulk movement: whole datasets from another cloud, an on-premises file system, or a SaaS application, on a schedule and without writing custom code.

## Store: picking a home for the data

Storage is where most design decisions live, because each service is built for a different way of reading data. A quick way to place them:

| Service | What it is | Best for | Not meant for |
| --- | --- | --- | --- |
| **Cloud Storage** | Object storage | Raw files, data lakes, archives, any format | Querying individual rows quickly |
| **BigQuery** | Serverless analytical warehouse | SQL analytics over very large data | High-rate single-row updates |
| **Bigtable** | Wide-column NoSQL | Millisecond reads and writes by key at huge scale | Joins and ad hoc SQL |
| **Spanner** | Distributed relational database | Strongly consistent transactions, regional or global | Small, simple single-region apps |
| **Cloud SQL** | Managed MySQL, PostgreSQL, SQL Server | Standard transactional applications | Analytics over billions of rows |
| **AlloyDB** | PostgreSQL-compatible database | Demanding PostgreSQL workloads | Non-PostgreSQL engines |
| **Firestore** | Document database | Mobile and web app data | Analytical queries |

Two splits explain most of this table. **Analytical vs transactional:** BigQuery scans huge amounts of data to answer questions; Cloud SQL, AlloyDB and Spanner handle many small reads and writes that must be correct immediately. **Relational vs key-based:** Spanner and Cloud SQL give you SQL and joins; Bigtable gives you speed and scale by giving up both.

Cloud Storage sits underneath everything. Even when the final destination is BigQuery, raw data usually lands in a bucket first, so it can be reprocessed if the pipeline logic changes.

<div class="callout callout-tip" markdown="1">
**Exam tip.** When a scenario describes *how* data will be read (by key, by SQL scan, by transaction), it's telling you which store to pick. Day 15 turns this into a full decision tree.
</div>

## Process: transforming data

Processing is where raw data becomes useful. Google Cloud offers several engines, and the choice depends mostly on what the team already has and how much infrastructure it wants to run.

| Engine | Model | Choose it when |
| --- | --- | --- |
| **BigQuery SQL** | SQL inside the warehouse (ELT) | Data is already in BigQuery and the logic fits in SQL |
| **Dataform** | Version-controlled SQL workflows on BigQuery | Many dependent SQL transformations that need testing and structure |
| **Dataflow** | Serverless Apache Beam, batch and streaming | New pipelines, streaming, or variable volume that needs autoscaling |
| **Dataproc** | Managed Spark and Hadoop | Existing Spark jobs or open-source tools that must keep running |
| **Data Fusion** | Visual pipeline builder | Teams that prefer configuring pipelines over writing code |

Around these engines sits **orchestration**: something has to decide what runs, in which order, and what happens when a step fails. **Cloud Composer** is managed Apache Airflow and handles complex dependency graphs across many services. **Workflows** is a lighter serverless option for chaining API calls and services.

A useful default: if data is already in BigQuery, transform it there with SQL. Reach for Dataflow or Dataproc when the work happens before data reaches the warehouse, when it's streaming, or when it needs code SQL can't express well.

## Analyze and serve

This is the stage people actually see, and it's mostly built on top of BigQuery.

| Service | Use it for | Step up to |
| --- | --- | --- |
| **BigQuery** | Ad hoc and scheduled analytical queries | BI Engine for faster dashboards |
| **Looker Studio** | Lightweight, self-service reports | Looker, for a governed semantic layer |
| **Looker** | Shared metrics: "revenue" means the same everywhere | Embedded analytics in your own apps |
| **BigQuery ML** | Training and running models with SQL, where the data lives | Vertex AI for custom code and serving |
| **Analytics Hub** | Sharing datasets with other teams or companies without copying | Data clean rooms for sensitive sharing |

## Govern and secure

Governance isn't a final step; it's a set of controls that apply everywhere data lives and moves.

| Concern | Main tools |
| --- | --- |
| Who can access what | **IAM** roles and service accounts, BigQuery row- and column-level security with **policy tags** |
| Finding and trusting data | **Dataplex** for discovery, cataloging, data quality and lineage across lakes and warehouses |
| Protecting sensitive data | Encryption by default, customer-managed keys with **Cloud KMS**, **Sensitive Data Protection** to find and mask personal data |
| Preventing data from leaving | **VPC Service Controls** perimeters around projects and services |

Getting these right early is far cheaper than retrofitting them. Days 19, 22 and 23 cover them in depth.

## Managed vs serverless

Across every stage, Google Cloud offers the same spectrum: run it yourself, let Google manage the infrastructure, or let Google remove the infrastructure entirely.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Self-managed</strong><span>Your software on VMs. Full control and full responsibility.</span></li>
<li class="step-2"><strong>Managed</strong><span>Google runs clusters you configure: Dataproc, Cloud SQL.</span></li>
<li class="step-3"><strong>Serverless</strong><span>Nothing to size: BigQuery, Dataflow, Pub/Sub.</span></li>
</ol>
<figcaption class="diagram-caption">Moving toward serverless trades control for less operational work.</figcaption>
</figure>

The closer you get to serverless, the less your team spends on patching, scaling and capacity planning. That's why, when two options both meet the requirements, the serverless or managed one is usually the better choice. The exceptions are real, though: existing Spark code favors Dataproc, a specific open-source tool may need a cluster, and a strict cost profile can justify more control.

<div class="callout callout-trap" markdown="1">
**Common trap.** Adding components that the requirements never asked for. A design with five services isn't more robust than one with two if both meet every requirement; it's just more to operate.
</div>

## An end-to-end example

Picture an online retailer that wants near-real-time sales dashboards, a nightly view of inventory from its operational database, and a governed place for analysts to explore data. Here's how the stages come together:

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Web and app events</span>
<span class="arch-box">Orders database</span>
<span class="arch-box">Partner files</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Pub/Sub</span>
<span class="arch-box">Datastream</span>
<span class="arch-box">Storage Transfer</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Store</p>
<span class="arch-box">Cloud Storage raw zone</span>
<span class="arch-box">BigQuery raw tables</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Process</p>
<span class="arch-box">Dataflow streaming</span>
<span class="arch-box">Dataform SQL models</span>
<span class="arch-box">Cloud Composer</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Analyze and serve</p>
<span class="arch-box">BigQuery curated tables</span>
<span class="arch-box">Looker dashboards</span>
<span class="arch-box">BigQuery ML</span>
</div>
</div>
<figcaption class="diagram-caption">Dataplex, IAM and policy tags govern every column of this picture.</figcaption>
</figure>

1. **Clickstream and order events** go to Pub/Sub. A Dataflow streaming job cleans them, handles late events, and writes them to BigQuery within seconds.
2. **The orders database** is replicated by Datastream into BigQuery, so analytics never touches production.
3. **Partner files** arrive in a Cloud Storage landing bucket, which also keeps a raw copy of everything for reprocessing.
4. **Dataform** turns raw tables into curated ones with SQL, and **Cloud Composer** schedules the nightly models and checks that each step succeeded.
5. **Looker** serves dashboards on top of the curated tables; **BigQuery ML** forecasts demand from the same data.
6. **IAM, policy tags and Dataplex** decide who sees customer data, track lineage, and flag quality problems.

Nothing here is exotic, and that's the point. Most real platforms are a careful combination of a few core services.

## How this maps to the PDE exam

The Professional Data Engineer exam is organized around five domains that follow the same lifecycle. At the time of writing they are:

| Exam domain | Lifecycle stage | Series days |
| --- | --- | --- |
| Designing data processing systems | The whole picture | 4, 15, 27, 28 |
| Ingesting and processing data | Ingest and process | 8 to 13 |
| Storing data | Store | 3, 5, 6, 16 to 19 |
| Preparing and using data for analysis | Analyze and serve | 18, 20, 26 |
| Maintaining and automating data workloads | Operations across stages | 13, 24, 25 |

The exam presents business scenarios and asks for the design that meets every requirement, usually with the least operational effort. Knowing *why* a service fits a stage matters much more than memorizing its features. Exam details change over time, so always check the official guide before booking.

## Key takeaways

- Data on Google Cloud moves through **ingest, store, process, and analyze and serve**, with **governance** across all of them.
- Pick storage by **access pattern**: files in Cloud Storage, analytics in BigQuery, key lookups in Bigtable, transactions in Cloud SQL, AlloyDB or Spanner.
- Transform in **BigQuery with SQL** when you can; use **Dataflow** for new and streaming pipelines and **Dataproc** for existing Spark.
- Prefer **managed and serverless** services unless the requirements give a reason not to.
- Build **security and governance** in from the start; they apply to every stage.

## Tomorrow

Day 2 covers the foundation everything else sits on: **resource hierarchy, IAM and billing**, seen from the point of view of a data team setting up its first Google Cloud environment.
