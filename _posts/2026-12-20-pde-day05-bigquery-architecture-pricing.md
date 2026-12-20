---
layout: post
title: "BigQuery architecture and pricing: storage, compute and slots"
description: "How BigQuery separates storage from compute, how datasets and tables are organized, the three ways data gets in, and how on-demand and capacity pricing turn into slots and bills."
date: 2026-12-20 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 5
domains: [Designing data processing systems, Storing the data, Maintaining and automating data workloads]
tags: [gcp, data-engineering, certification]
---

BigQuery is the center of most data platforms on Google Cloud, and it behaves differently from a database you run on your own servers. There are no instances to size and no indexes to tune, and the bill follows the data you read or the compute you reserve.

This article covers the architecture behind that, how datasets and tables are organized, the three ways data gets in, and the two pricing models, measured in slots.

<!--more-->

## Separation of storage and compute

In a traditional warehouse, the disks and the CPUs live in the same machines. To store more data you add nodes, and you pay for their CPUs even if nobody queries the extra data. BigQuery splits those two concerns into independent services connected by a very fast network.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Client</p>
<span class="arch-box">Console, bq CLI, BI tools</span>
<span class="arch-box">Client libraries and APIs</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Compute</p>
<span class="arch-box">Dremel query engine</span>
<span class="arch-box">Slots run each query stage</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Shuffle and network</p>
<span class="arch-box">In-memory shuffle between stages</span>
<span class="arch-box">Petabit-scale data center network</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Storage</p>
<span class="arch-box">Colossus distributed file system</span>
<span class="arch-box">Columnar, compressed format</span>
</div>
</div>
<figcaption class="diagram-caption">Compute and storage scale and bill independently; the network makes remote storage fast enough to scan.</figcaption>
</figure>

**Storage** lives in Colossus, Google's distributed file system, in a columnar format. Each column of a table is stored separately and compressed, so a query that touches three columns of a fifty-column table reads only those three. Data is replicated within the dataset's location for durability, and you never manage disks.

**Compute** is Dremel, the query engine. A query is broken into stages (read, filter, aggregate, join), each stage is split into many small units of work, and those units run on **slots**. Intermediate results move between stages through an in-memory **shuffle** layer, which is what lets thousands of workers cooperate on one query.

This separation has practical consequences you'll see in every later article:

| Consequence | What it means in practice |
| --- | --- |
| **Storage is cheap to keep** | Keeping years of history doesn't add compute cost |
| **Compute is elastic** | A query can use many slots for seconds, then release them |
| **Columns matter, rows less so** | Cost and speed follow the columns and partitions read |
| **No cluster to size** | Capacity is a pricing choice, not a hardware choice |

<div class="callout callout-key" markdown="1">
**Key idea.** In BigQuery you never pay for idle machines. You pay to **keep** data (storage) and to **read and process** it (compute), and the two are tuned separately.
</div>

## Datasets and tables

BigQuery resources sit in a three-level naming scheme: `project.dataset.table`. The project (Day 2) owns billing and quotas. The **dataset** is a container of tables and views, and it carries three decisions that are hard or impossible to change later.

| Dataset setting | Why it matters | Can you change it? |
| --- | --- | --- |
| **Location** | Region or multi-region where the data lives | No; copy to a new dataset |
| **Access control** | IAM roles granted on the dataset apply to its tables | Yes |
| **Default table expiration** | New tables are deleted after a set time | Yes, for new tables |
| **Storage billing model** | Logical or physical (compressed) bytes | Yes, with limits on how often |

Location deserves the most care. A query generally can only read datasets in one location, so a dataset in `EU` can't be joined with one in `us-central1` in the same query. Pick the location from where the data must reside and where it will be joined, not from where the team happens to sit.

Inside a dataset, you'll meet several kinds of objects:

| Object | What it is | Typical use |
| --- | --- | --- |
| **Native table** | Data stored and managed by BigQuery | Almost everything |
| **External table** | Schema over data stored elsewhere | Querying files in the lake |
| **View** | A saved query, run on every read | Hiding complexity, sharing subsets |
| **Materialized view** | A precomputed, auto-refreshed result | Repeated aggregations (Day 18) |
| **Snapshot and clone** | Point-in-time or writable copy | Backups, test environments |

Tables also keep their own history. **Time travel** lets you query or restore a table as it was a few days ago (the window is configurable per dataset, up to seven days at the time of writing), and a further **fail-safe** period lets Google recover data after that. Both are cheap insurance against a bad `DELETE`, and both affect storage cost under physical billing.

<div class="callout callout-trap" markdown="1">
**Common trap.** Creating one big dataset for everything. Datasets are the natural boundary for IAM and location, so split them by domain and sensitivity (for example `sales_raw`, `sales_curated`, `hr_restricted`) from the start.
</div>

## Loading vs streaming vs external tables

There are three ways to make data queryable in BigQuery, and they differ in latency, cost and performance.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="stage--ingest"><strong>Batch load</strong><span>Load jobs copy files into native tables</span></li>
<li class="stage--storage"><strong>Streaming</strong><span>Storage Write API adds rows within seconds</span></li>
<li class="stage--foundations"><strong>External tables</strong><span>Query files in place, without copying</span></li>
</ol>
<figcaption class="diagram-caption">Three entry points, from cheapest and most common to most flexible; many platforms use all three.</figcaption>
</figure>

**Batch loading** reads files from Cloud Storage (Avro, Parquet, ORC, CSV, JSON and others) into native tables. Load jobs use a shared pool of compute and, at the time of writing, have no charge for the load itself; you pay for the stored data. They're atomic: a load either fully succeeds or leaves the table unchanged, which pairs well with Day 4's partition overwrite.

**Streaming** writes rows continuously, so they're queryable within seconds. The **Storage Write API** is the recommended interface: it supports high throughput, a committed mode with exactly-once semantics per stream, and costs less per GB than the older `insertAll` streaming inserts. Dataflow's BigQuery connector can write through it, and so can Pub/Sub's BigQuery subscriptions.

**External tables** define a schema over data that stays outside BigQuery, most often Parquet or ORC files in Cloud Storage. Nothing is copied, so the data is always current, but queries are usually slower than on native tables and some features (like result caching) behave differently. **BigLake** tables (Day 19) add fine-grained security and better performance on top of the same idea.

| Method | Freshness | Cost driver | Best for |
| --- | --- | --- | --- |
| **Load jobs** | Minutes to hours | Storage only | Daily and hourly batches |
| **Storage Write API** | Seconds | Per GB ingested | Events, CDC, live dashboards |
| **External tables** | Always current | Query only | Lake files, occasional queries |

A batch load from the lake looks like this:

```bash
# Load one day of Parquet.
# Parquet carries its own schema.
bq load \
  --source_format=PARQUET \
  --replace \
  'web.views$20261219' \
  'gs://qm-raw/views/dt=2026-12-19/*'
```

<div class="callout callout-tip" markdown="1">
**Exam tip.** "Data must be queryable within seconds" points to streaming with the Storage Write API. "Avoid duplicating data that already lives in Cloud Storage" points to external or BigLake tables. Everything else is usually a load job.
</div>

## On-demand vs capacity pricing

BigQuery bills storage and compute separately. Storage is the simple part: you pay per GB per month, and a table or partition that hasn't been modified for 90 consecutive days automatically drops to a lower **long-term** rate, with no change in performance.

You can also choose per dataset whether storage is billed on **logical** (uncompressed) or **physical** (compressed) bytes; physical often wins for data that compresses well, but it also bills time travel and fail-safe bytes.

Compute has two models.

| Model | You pay for | Predictability | Fits |
| --- | --- | --- | --- |
| **On-demand** | Bytes scanned by each query | Varies with usage | Small teams, spiky or light use |
| **Capacity (editions)** | Slot-hours reserved or autoscaled | Controlled by limits | Steady or heavy workloads |

**On-demand** charges per TiB of data each query scans, with a monthly free allowance. At the time of writing, the US list price is around US$6.25 per TiB and the first 1 TiB per month is free, but prices differ by region and change over time, so always check the official pricing page.

Cached results (the same query on unchanged data within about 24 hours) are free, and a query reading a small table is billed a small minimum.

**Capacity pricing** uses **BigQuery editions** (Standard, Enterprise and Enterprise Plus). You create a **reservation** with a baseline of slots and an autoscaling maximum, then assign projects, folders or the organization to it. You pay per slot-hour, and one- or three-year **commitments** lower the rate for the baseline.

Higher editions add features such as stronger security controls and longer-term guarantees; the exact feature list per edition changes, so check the editions comparison page.

The cost guardrails are worth knowing in both models:

```sql
-- Scan and compute per user, last 24 hours
SELECT
  user_email,
  ROUND(SUM(total_bytes_billed)
    / POW(1024, 4), 2)
    AS tib_billed,
  ROUND(SUM(total_slot_ms)
    / 3600000, 1)
    AS slot_hours
FROM `region-us`.INFORMATION_SCHEMA.JOBS
WHERE creation_time >= TIMESTAMP_SUB(
        CURRENT_TIMESTAMP(), INTERVAL 1 DAY)
  AND job_type = 'QUERY'
GROUP BY user_email
ORDER BY tib_billed DESC;
```

Add a **dry run** before expensive queries to see bytes scanned without running them, set **maximum bytes billed** on a query so it fails instead of overspending, and set **custom quotas** per project or per user to cap daily scanned bytes.

<div class="callout callout-trap" markdown="1">
**Common trap.** Thinking `LIMIT 10` makes a query cheap. On-demand billing follows the columns and partitions read, not the rows returned. `SELECT *` with `LIMIT 10` on a 5 TiB table can still scan 5 TiB.
</div>

## Slots

A **slot** is a unit of compute capacity: roughly a share of CPU, memory and network that runs one unit of work in a query stage. Every query uses slots, whatever the pricing model. What changes is who decides how many are available.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Plan</strong><span>The query is split into stages</span></li>
<li class="step-2"><strong>Schedule</strong><span>Each stage gets work units, run on free slots</span></li>
<li class="step-3"><strong>Shuffle</strong><span>Results pass to the next stage in memory</span></li>
<li class="stage--exam"><strong>Release</strong><span>Slots go back to the pool when the stage ends</span></li>
</ol>
<figcaption class="diagram-caption">Slots are borrowed per stage, so a query's speed depends on how many are free while it runs.</figcaption>
</figure>

In **on-demand**, your project draws from a large shared pool, with a per-project ceiling on concurrent slots. You don't size anything, but you also can't guarantee capacity at a busy moment. In **capacity pricing**, the reservation defines the slots: the **baseline** is always available and always billed, and the **autoscaler** adds slots up to the maximum when queries need them, billed only while used.

BigQuery's scheduler shares slots fairly between the queries running in a reservation. If 2,000 slots are available and two queries are running, each can get about half. A third query doesn't wait for the others to finish; everyone gets a smaller share. That's why heavy workloads are often split into separate reservations.

| Reservation design | Baseline | Autoscale max | Why |
| --- | --- | --- | --- |
| **etl** | Medium | Medium | Nightly jobs must finish on time |
| **bi** | Small | High | Dashboards spike at 9 a.m. |
| **adhoc** | None | Low | Exploration can't starve the others |

Two more details matter in practice. Idle baseline slots in one reservation can be borrowed by others in the same admin project (this depends on edition; check the docs). And you can see how many slots a query actually used in its execution details or in `INFORMATION_SCHEMA.JOBS` (`total_slot_ms` divided by the run time gives the average).

<div class="callout callout-tip" markdown="1">
**Exam tip.** "Critical reports are slow when analysts run large queries" is a workload-isolation problem. The answer is separate reservations with their own baseline, not a bigger on-demand quota.
</div>

## An end-to-end example

Picture Quebrada Media, a Chilean news site with 40 journalists, a small data team and two kinds of BigQuery users: editors watching live dashboards of article traffic, and analysts running heavy ad hoc queries for monthly audience reports. The first invoice after launch surprised everyone, so the team redesigns.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Page-view events</span>
<span class="arch-box">Daily ad-server files</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Pub/Sub with BigQuery subscription</span>
<span class="arch-box">Nightly load jobs</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Store</p>
<span class="arch-box">raw and curated datasets</span>
<span class="arch-box">External table on old archive</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Compute</p>
<span class="arch-box">bi reservation</span>
<span class="arch-box">adhoc on-demand project</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">Live editor dashboards</span>
<span class="arch-box">Monthly audience reports</span>
</div>
</div>
<figcaption class="diagram-caption">Each workload gets the ingestion method and pricing model that fits its pattern.</figcaption>
</figure>

1. **Ingestion by freshness.** Page views stream through a Pub/Sub BigQuery subscription, because editors need traffic within seconds. Ad-server files arrive once a day, so they use free load jobs. Five years of old logs stay as Parquet in Cloud Storage behind an external table, since they're queried a few times a year.
2. **Datasets by boundary.** `traffic_raw` and `traffic_curated` live in `southamerica-west1` (Santiago), where the company wants its data. Advertiser contracts go in a separate `ads_restricted` dataset with narrower IAM.
3. **Pricing by workload.** Dashboards refresh all day with predictable load, so the project that runs them is assigned to a small Enterprise reservation with autoscaling. Analysts stay in a separate on-demand project, protected by a per-user daily custom quota and a habit of dry runs.
4. **Visibility.** A weekly scheduled query over `INFORMATION_SCHEMA.JOBS` lists the top queries by bytes billed and slot-hours, which surfaced two dashboards using `SELECT *`. Day 6's partitioning and clustering will cut those scans further.

The result isn't one pricing model for the company but one per workload. That's the normal shape of a mature BigQuery setup.

## How this maps to the PDE exam

BigQuery shows up across almost every domain of the exam, and today's topics are the foundation: choosing locations and dataset boundaries when designing storage, picking load, streaming or external tables when ingesting, and controlling cost and capacity when maintaining workloads.

Scenarios usually describe a symptom, such as a surprise bill or slow dashboards, and expect you to name the mechanism behind it.

| Scenario signal | What it points to |
| --- | --- |
| "Unpredictable monthly query costs" | Capacity pricing or custom quotas and maximum bytes billed |
| "Queries compete with each other" | Separate reservations and assignments |
| "Data must stay in a specific country" | Dataset location, set at creation |
| "Query files without loading them" | External or BigLake tables |

Editions, prices and quotas change regularly, so check the official BigQuery pricing pages and the current exam guide before relying on specific numbers.

## Key takeaways

- **Storage and compute** scale and bill separately in BigQuery.
- **Dataset location** is fixed at creation; choose it deliberately.
- **Load** for batches, **stream** for seconds, **external** for files in place.
- **On-demand** bills bytes scanned; **editions** bill slot-hours.
- **Slots** are shared fairly; isolate critical work with reservations.

## Tomorrow

Day 6 is about making BigQuery fast and cheap at the same time: **partitioning**, **clustering**, writing queries that scan less, and the cost controls that catch the ones that don't.
