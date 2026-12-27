---
layout: post
title: "Ingestion and migration services: moving data onto Google Cloud"
description: "How data gets onto Google Cloud: bulk transfers, the BigQuery Data Transfer Service, change data capture with Datastream, Database Migration Service, and how to plan a migration."
date: 2026-12-27 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 12
domains: [Designing data processing systems, Ingesting and processing data]
tags: [gcp, data-engineering, certification]
---

Before any pipeline can run, the data has to arrive. Some of it lives in files on another cloud or in a data center, some in SaaS tools, and some in production databases that change every second. Google Cloud has a dedicated service for each of those shapes, and picking the wrong one is a classic way to waste weeks or put load on a system that can't take it.

This article covers bulk file transfers, the BigQuery Data Transfer Service, change data capture with Datastream, Database Migration Service, and how to plan a migration so the cutover is boring.

<!--more-->

## Bulk transfers

Bulk transfers move files: logs, exports, images, Parquet datasets, an old HDFS cluster. The question is never "can it be copied" but "how much, from where, over what link, and how often".

| Tool | Source | Best for |
| --- | --- | --- |
| **gcloud storage cp / rsync** | Local disk, a VM | Small, one-off copies |
| **Storage Transfer Service** | S3, Azure Blob, HTTP lists, other buckets | Scheduled or large cloud-to-cloud transfers |
| **Storage Transfer Service with agents** | On-premises file systems, HDFS | Large on-prem transfers over the network |
| **Transfer Appliance** | Data center storage | Very large volumes, slow or costly links |

**Storage Transfer Service** is managed: you describe a source, a destination bucket and a schedule, and Google runs the copy, retries failures and logs results. It can copy only new or changed objects on each run, filter by prefix, and optionally delete files at the source after copying.

For on-premises sources, you install **transfer agents** on machines that can read the file system. Agents are grouped into **agent pools**, and adding agents increases throughput. You can cap the bandwidth a pool uses so the transfer doesn't saturate the office link during business hours.

```bash
# Nightly copy of new files from S3
# into a landing bucket.
gcloud transfer jobs create \
  s3://partner-exports \
  gs://acme-landing \
  --source-creds-file=aws-creds.json \
  --include-prefixes=sales/ \
  --schedule-repeats-every=1d
```

Flag names evolve, so check `gcloud transfer jobs create --help` before scripting this.

**Transfer Appliance** is the offline option: Google ships a storage device, you copy data onto it in your data center, ship it back, and the data is uploaded to a bucket. Device capacities and availability by region change, so check the current offering.

The deciding factor is arithmetic. Divide the data size by the usable bandwidth:

| Data size | Over 100 Mbps | Over 1 Gbps | Over 10 Gbps |
| --- | --- | --- | --- |
| **10 TB** | About 9 days | About 22 hours | About 2 hours |
| **100 TB** | About 3 months | About 9 days | About 22 hours |
| **1 PB** | Years | About 3 months | About 9 days |

These are theoretical times at full link utilization; real transfers are slower once you account for shared links and protocol overhead.

<div class="callout callout-tip" markdown="1">
**Exam tip.** When the online transfer time runs into weeks or months, or the link can't be spared, the answer is Transfer Appliance. When the data is already in another cloud, it's Storage Transfer Service.
</div>

## BigQuery Data Transfer Service

Storage Transfer Service moves files into buckets. The **BigQuery Data Transfer Service** (BigQuery DTS) moves data into **BigQuery tables**, on a schedule, without code. You create a *transfer configuration* with a source, a destination dataset and a schedule, and BigQuery runs it.

| Source family | Examples | Typical use |
| --- | --- | --- |
| **Google SaaS** | Google Ads, YouTube, Merchant Center | Marketing and channel reporting |
| **Cloud storage** | Cloud Storage, Amazon S3, Azure Blob | Recurring file loads into tables |
| **Warehouses** | Teradata, Amazon Redshift | Migrating schema and data to BigQuery |
| **BigQuery itself** | Scheduled queries, dataset copies | Recurring SQL and cross-region copies |

A few things make DTS more than a cron job. Each run is tracked in the console with its status and logs. **Backfills** reload a past date range when a source corrects historical data. Runs use a service account, so permissions are explicit. Third-party connectors are also offered for other SaaS tools; check the current list of supported sources.

```bash
# Load new CSV files from a bucket
# into a table every day.
bq mk --transfer_config \
  --data_source=google_cloud_storage \
  --target_dataset=raw_sales \
  --display_name="daily store files" \
  --params="$(cat params.json)"
# params.json holds, among others:
#   data_path_template: gs://acme/*.csv
#   destination_table_name_template
#   file_format: CSV
#   write_disposition: APPEND
```

Parameter names differ by source, so look them up in the docs for the connector you use.

**Scheduled queries** run through the same service. That's why a recurring `INSERT ... SELECT` you set up in the BigQuery console shows up next to your other transfers.

<div class="callout callout-key" markdown="1">
**Key idea.** Before writing a pipeline to pull data from a SaaS tool or another warehouse into BigQuery, check whether DTS already has a connector. A managed connector you don't maintain beats a custom one almost every time.
</div>

## Change data capture with Datastream

Batch exports from a production database have two problems: the data is stale between runs, and the export query competes with the application. **Change data capture** (CDC) solves both by reading the database's own change log and streaming each insert, update and delete as it happens.

**Datastream** is Google's serverless CDC service. Supported sources include MySQL, PostgreSQL, Oracle and SQL Server (and the managed versions of them); the destinations are **BigQuery** and **Cloud Storage**. Check the docs for the current list of sources and versions.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="stage--ingest"><strong>Source database</strong><span>Writes every change to its log</span></li>
<li class="stage--ingest"><strong>Datastream</strong><span>Reads the log, no queries on tables</span></li>
<li class="stage--foundations"><strong>Backfill</strong><span>Copies existing rows once</span></li>
<li class="stage--storage"><strong>BigQuery or Cloud Storage</strong><span>Receives changes continuously</span></li>
</ol>
<figcaption class="diagram-caption">The backfill and the change stream run together, so the destination ends up with both history and new changes.</figcaption>
</figure>

A Datastream setup has three parts. **Connection profiles** describe how to reach the source and the destination. A **stream** links them and lists which schemas and tables to include. **Connectivity** is IP allowlisting, a forward SSH tunnel, or private connectivity through VPC peering; production setups usually use the private option.

The source needs to expose its log. Each engine does it differently: MySQL needs row-based binary logging, Oracle uses its redo logs, and PostgreSQL uses logical replication:

```sql
-- PostgreSQL source prep.
-- Requires wal_level = logical.
-- Tables Datastream may read:
CREATE PUBLICATION ds_pub
  FOR TABLE orders, customers;
-- Holds changes until they're read:
SELECT pg_create_logical_replication_slot(
  'ds_slot', 'pgoutput');
-- Then give a dedicated user
-- replication rights.
```

On the BigQuery side, Datastream offers two write modes:

| Mode | What the table holds | Good for |
| --- | --- | --- |
| **Merge** | The current state of each row | Dashboards that need "now" |
| **Append-only** | Every change as a new row | Audit trails, history, rebuilds |

In merge mode, a **staleness** setting on the table controls how often BigQuery applies pending changes. A lower value means fresher data and more processing cost; a higher value is cheaper. When you need transformations before BigQuery, write to Cloud Storage instead and process the files with Dataflow.

<div class="callout callout-trap" markdown="1">
**Common trap.** Forgetting the replication slot after a stream is deleted or paused. PostgreSQL keeps write-ahead log segments until the slot reads them, and the disk can fill up on the production database. Monitor slot lag and drop slots you no longer use.
</div>

## Database migration

Datastream replicates into analytics destinations. Moving an operational database to a new home, where the application will read and write it, is a different job, handled by **Database Migration Service** (DMS).

| Migration type | Example | What DMS does |
| --- | --- | --- |
| **Homogeneous** | MySQL on-prem to Cloud SQL for MySQL | Same engine; full dump, then continuous changes |
| **Homogeneous** | PostgreSQL to AlloyDB | Same engine family; same pattern |
| **Heterogeneous** | Oracle to Cloud SQL for PostgreSQL or AlloyDB | Converts schema and code, then replicates data |
| **SQL Server** | SQL Server to Cloud SQL for SQL Server | Restores from backups you upload |

Supported source and destination pairs change over time; check the DMS docs for the current matrix.

A continuous migration follows the same steps every time:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Profiles</strong><span>Connect source and destination</span></li>
<li class="step-2"><strong>Full dump</strong><span>Copy the initial data set</span></li>
<li class="step-2"><strong>CDC</strong><span>Replicate changes while the app runs</span></li>
<li class="step-3"><strong>Promote</strong><span>Stop writes, switch the app to the new database</span></li>
</ol>
<figcaption class="diagram-caption">Downtime is only the short window between stopping writes on the source and promoting the destination.</figcaption>
</figure>

For heterogeneous migrations, DMS uses **conversion workspaces**: it translates tables, views and stored procedures from Oracle to PostgreSQL, flags what it can't convert, and lets you fix those objects before data moves.

The warehouse side has its own tooling. The **BigQuery Migration Service** assesses an existing warehouse and translates SQL from dialects such as Teradata, Redshift or Hive into GoogleSQL, in batch or interactively. Data then moves with BigQuery DTS or bulk transfers.

<div class="callout callout-tip" markdown="1">
**Exam tip.** "Migrate an operational database to Cloud SQL with minimal downtime" points to Database Migration Service. "Replicate a database into BigQuery for analytics" points to Datastream. The destination tells you which.
</div>

## Planning a migration

Tools move bytes; plans move systems. Most failed migrations had working tools and no plan for validation, cutover or rollback. A useful way to organize the work is in four phases:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Assess</strong><span>Inventory sources, sizes, dependencies, owners</span></li>
<li class="step-2"><strong>Plan</strong><span>Pick tools, order of waves, success criteria</span></li>
<li class="step-2"><strong>Migrate</strong><span>Move data, validate, run in parallel</span></li>
<li class="step-3"><strong>Optimize</strong><span>Retire old systems, tune cost and design</span></li>
</ol>
<figcaption class="diagram-caption">Each phase produces something the next one needs: an inventory, a plan, a working system.</figcaption>
</figure>

There are also three broad strategies, and a real migration usually mixes them workload by workload:

| Strategy | What changes | When it fits |
| --- | --- | --- |
| **Lift and shift** | Location only | Tight deadline, stable workload |
| **Improve and move** | Some services swapped for managed ones | Clear wins, moderate time |
| **Rearchitect** | Design and tools | Workload that changes often or doesn't scale |

The choice of ingestion tool follows from the source and destination:

```mermaid
flowchart TD
  A{What is the source?} -->|Files| B{Online time OK?}
  B -->|Yes| C[Storage Transfer]
  B -->|No| D[Transfer Appliance]
  A -->|SaaS or warehouse| E[BigQuery DTS]
  A -->|Database| F{Destination?}
  F -->|Analytics| G[Datastream]
  F -->|Operational DB| H[DMS]
```
<p class="diagram-caption">Start from the shape of the source, then let the destination settle the database case.</p>

Three practices make cutovers uneventful. **Validate** row counts, checksums and key aggregates between source and target; the open-source Data Validation Tool automates these comparisons. **Run in parallel** for a period, comparing reports from the old and new systems. **Keep a rollback path** until the new system has run cleanly through at least one full business cycle, such as a month-end close.

## An end-to-end example

Ruta Sur is a fictional logistics company in Chile. It runs a PostgreSQL order database on-premises, an Oracle billing system, 80 TB of delivery photos and scan logs on a file server, and a marketing team that lives in Google Ads.

Reports come from a nightly export that finishes at 6 a.m. on good days. The goal: fresher analytics in BigQuery, and the order database moved to a managed service, within two quarters.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Orders (PostgreSQL)</span>
<span class="arch-box">Billing (Oracle)</span>
<span class="arch-box">File server</span>
<span class="arch-box">Google Ads</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Move</p>
<span class="arch-box">Database Migration Service</span>
<span class="arch-box">Datastream</span>
<span class="arch-box">Storage Transfer agents</span>
<span class="arch-box">BigQuery DTS</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Land</p>
<span class="arch-box">Cloud SQL for PostgreSQL</span>
<span class="arch-box">Cloud Storage archive</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Analyze</p>
<span class="arch-box">BigQuery raw and curated</span>
<span class="arch-box">Dashboards</span>
</div>
</div>
<figcaption class="diagram-caption">Each source gets the service built for its shape; all of them end in BigQuery for analysis.</figcaption>
</figure>

The team worked in waves, lowest risk first:

1. **Marketing data.** A Google Ads transfer in BigQuery DTS, with a backfill of the past year. Done in a day, and it gave the team an early win.
2. **Files.** Storage Transfer agents copy the file server to Cloud Storage. At 80 TB over a 1 Gbps link shared with the office, the team caps bandwidth during the day; the copy finishes in about two weeks, well within the plan, so no appliance is needed.
3. **Analytics on billing.** Datastream streams the Oracle billing tables into BigQuery in merge mode. Finance now sees invoices minutes after they're issued, and the nightly export query no longer runs against Oracle.
4. **Orders database.** DMS runs a continuous migration from PostgreSQL to Cloud SQL. After two weeks of replication and validation, the team stops writes on a Sunday night, promotes Cloud SQL and repoints the application. Datastream is then reconfigured to read from Cloud SQL.

| Concern | Decision | Reason |
| --- | --- | --- |
| **Order database** | DMS to Cloud SQL | Same engine, minimal downtime |
| **Billing analytics** | Datastream, merge mode | Fresh data without query load |
| **80 TB of files** | Storage Transfer agents | Fits the online window |
| **Ads data** | BigQuery DTS | Managed connector, no code |
| **Cutover safety** | Validation and rollback window | Old database kept for a month |

Billing stays on Oracle for now. Rewriting it is a separate project, and nothing in the analytics goal required it.

## How this maps to the PDE exam

Ingestion and migration questions are mostly about matching a source and a constraint to the right service. Read the scenario for the shape of the source, the destination, the data volume against the available bandwidth, and the tolerance for downtime.

| Scenario signal | What it points to |
| --- | --- |
| "Petabytes in a data center, limited bandwidth" | Transfer Appliance |
| "Recurring copy from Amazon S3" | Storage Transfer Service |
| "Load Google Ads or YouTube data into BigQuery" | BigQuery Data Transfer Service |
| "Near-real-time replication of a database to BigQuery" | Datastream |
| "Move MySQL to Cloud SQL with minimal downtime" | Database Migration Service |

Supported sources, connectors and product names change often; check the current docs and exam guide.

## Key takeaways

- Do the **size-over-bandwidth** math before choosing a transfer tool.
- **Storage Transfer Service** moves files; **Transfer Appliance** ships them.
- **BigQuery DTS** loads SaaS and warehouse data into tables.
- **Datastream** streams database changes into BigQuery or Cloud Storage.
- **Database Migration Service** moves operational databases.
- Plan **validation, parallel runs and rollback** before the cutover date.

## Tomorrow

Day 13 is about **orchestrating data pipelines**: Cloud Composer, Workflows and Cloud Scheduler, Dataform, Data Fusion, and how to choose between them.
