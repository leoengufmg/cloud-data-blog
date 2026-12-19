---
layout: post
title: "Data processing patterns: batch, streaming, ETL and ELT"
description: "The core patterns behind every pipeline: batch vs streaming, ETL vs ELT, OLTP vs OLAP, and how idempotent design makes reprocessing safe. With a guide to choosing between them."
date: 2026-12-19 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 4
domains: [Designing data processing systems, Ingesting and processing data]
tags: [gcp, data-engineering, certification]
---

Before choosing between Dataflow, Dataproc or BigQuery, you have to decide what kind of pipeline you're building. Does data move in scheduled chunks or as a continuous flow? Is it cleaned before it reaches the warehouse, or after? This article covers those patterns, the OLTP and OLAP systems at each end, and idempotency: the property that decides whether a pipeline can be safely rerun.

<!--more-->

## Batch vs streaming

**Batch processing** works on a bounded set of data: yesterday's orders, last hour's log files, a full export of a table. A job starts, reads everything in the set, writes a result and stops. **Streaming processing** works on unbounded data: events that keep arriving with no natural end. The job runs continuously and emits results as data flows through it.

The real difference is **latency**: how long after something happens the result reflects it.

| Pattern | Typical latency | Unit of work | Google Cloud examples |
| --- | --- | --- | --- |
| **Batch** | Hours to a day | A file, a partition, a time range | BigQuery scheduled queries, Dataflow batch, Dataproc |
| **Micro-batch** | Minutes | Small batches on a short schedule | Spark Structured Streaming on Dataproc, frequent loads |
| **Streaming** | Seconds or less | One event or a small window | Pub/Sub into Dataflow streaming, BigQuery Storage Write API |

Batch is simpler. Inputs are complete when the job starts, so totals are final, retries are easy and debugging means rerunning the job. Streaming adds questions batch never asks. What if an event arrives ten minutes late? When is a "per minute" total complete? What happens to state if a worker restarts? Day 10 answers those with windows, watermarks and triggers.

Streaming also costs more to run, because something is always on. That's why the right question is not "can we stream this?" but "who acts on this data, and how fast do they need to act?" A fraud check at checkout needs seconds. A finance report read every Monday doesn't.

Older designs often ran two separate pipelines, one batch and one streaming, for the same data. Apache Beam avoids that: the same pipeline code runs in batch over historical files and in streaming over live events. You keep one codebase, and you can backfill by running it in batch mode.

<div class="callout callout-key" markdown="1">
**Key idea.** Batch is a special case of streaming in which the data happens to end. That's why Beam and Dataflow use one model for both, and why choosing streaming is a latency decision, not a technology one.
</div>

## ETL vs ELT

Both patterns extract data from sources and load it somewhere for analysis. They differ in **where the transformation happens**.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="stage--ingest"><strong>Extract</strong><span>Read from databases, files, APIs and event streams</span></li>
<li class="stage--storage"><strong>Transform (ETL)</strong><span>Clean and reshape in Dataflow or Dataproc first</span></li>
<li class="stage--foundations"><strong>Load</strong><span>Write the data into BigQuery or a lake</span></li>
<li class="stage--exam"><strong>Transform (ELT)</strong><span>Reshape with SQL after loading, in BigQuery</span></li>
</ol>
<figcaption class="diagram-caption">ETL transforms before the load, ELT after it; a pipeline uses one or the other, or both.</figcaption>
</figure>

**ETL** was the default when warehouses were expensive and had little compute to spare: you cleaned data on separate servers and loaded only the finished result. **ELT** became the default with serverless warehouses like BigQuery, which can transform terabytes with SQL. You load raw data first, then build clean tables from it inside the warehouse.

| Pattern | Transform runs in | Strengths | Watch out for |
| --- | --- | --- | --- |
| **ETL** | Dataflow, Dataproc, Data Fusion | Masks data before it lands | More moving parts |
| **ELT** | BigQuery SQL, Dataform | Simple; raw data kept | Raw data lands unmasked |
| **ETLT** | A light step, then SQL | Mask first, model later | Two places to debug |

In practice most platforms mix them. Personal data might be tokenized in Dataflow before landing (ETL, because the raw value must never be stored), while all business modeling happens in BigQuery with Dataform (ELT).

ELT has a quiet advantage: because the raw tables stay in the warehouse, fixing a bug in the transformation means rerunning SQL, not re-extracting from the source system.

<div class="callout callout-tip" markdown="1">
**Exam tip.** If a scenario says data is already in BigQuery, or that analysts who know SQL own the logic, ELT with BigQuery SQL or Dataform is usually the simplest design. If it says sensitive fields must be removed *before* storage, the transform has to happen first.
</div>

## OLTP vs OLAP

Processing patterns follow from the systems at each end of the pipeline. Those systems come in two kinds.

**OLTP** (online transaction processing) systems run the business: placing an order, updating a balance, booking a seat. They handle many small reads and writes per second, each touching a few rows, and each must be correct immediately.

**OLAP** (online analytical processing) systems explain the business: revenue by region last quarter, churn by cohort. They handle fewer queries, but each one scans millions or billions of rows.

| Trait | OLTP | OLAP |
| --- | --- | --- |
| **Typical query** | Read or update one order by ID | Sum sales by month across all orders |
| **Rows per query** | A few | Millions or more |
| **Storage layout** | Row-oriented, indexed | Columnar, compressed |
| **Schema style** | Normalized, many tables | Denormalized or star schema |
| **Google Cloud** | Cloud SQL, AlloyDB, Spanner | BigQuery |

The layouts explain the split. A row store keeps each record together, so fetching or updating one order is cheap. A columnar store keeps each column together, so summing one column over a billion rows reads only that column.

That's why the pipeline exists at all. Analytical queries on the production database slow down the application and still run poorly, because the row layout is wrong for scans. So data moves from OLTP to OLAP, by nightly exports in batch or by change data capture (Datastream) in near real time.

<div class="callout callout-trap" markdown="1">
**Common trap.** Pointing dashboards at a read replica of the production database and calling it analytics. It protects the primary for a while, but the queries still run on a row store, and history is limited to what the application keeps.
</div>

## Idempotency and reprocessing

Pipelines fail halfway, retry, receive duplicates and get rerun after bug fixes. The property that makes all of that safe is **idempotency**: running the same step twice on the same input produces the same result as running it once.

Consider a daily job that appends yesterday's orders to a table. If it fails after writing half the rows and the scheduler retries it, the table now holds those rows twice. The job wasn't idempotent. The common fixes:

| Technique | How it works | Fits |
| --- | --- | --- |
| **Partition overwrite** | Each run replaces a whole date partition | Batch jobs keyed by date |
| **MERGE on a key** | Insert new keys, update existing ones | Late or corrected records |
| **Deduplication by ID** | Keep one row per unique event ID | Streams with at-least-once delivery |
| **Deterministic outputs** | Same input always yields the same file names and values | Lake writes, reruns |

Partition overwrite is the simplest. The job writes exactly one partition, and rerunning it replaces that partition instead of adding to it:

```bash
# Rebuild one day of orders. Safe to rerun:
# --replace overwrites only the 2026-12-18 partition.
bq load --replace \
  --source_format=AVRO \
  'sales.orders$20261218' \
  'gs://acme-lake-raw-prod/orders/dt=2026-12-18/*.avro'
```

For streams, the starting point is that most messaging is **at-least-once**: Pub/Sub delivers each message one or more times by default. Dataflow deduplicates within its own processing, but a consumer that writes to an external system still needs a stable event ID, set by the producer, so duplicates can be removed downstream.

Pub/Sub and BigQuery's Storage Write API also offer exactly-once options under specific conditions; check the current docs, and treat them as a help rather than a reason to skip event IDs.

Idempotency is what makes **reprocessing** possible. If raw data is kept (Day 3's raw zone) and every step is idempotent, a bug fix becomes routine: correct the code, then rerun it over the affected dates. Without those two properties, a bug can mean days of manual cleanup.

One rule helps a lot: never generate IDs or timestamps at processing time if they end up in the output, because a rerun would produce new values. Derive them from the input.

## Choosing a pattern

Most choices come down to a few signals in the requirements. Read them in order: latency first, then where the logic should live, then what the source and target systems are.

| Requirement signal | Pattern | Likely services |
| --- | --- | --- |
| **Results needed in seconds** | Streaming | Pub/Sub, Dataflow, Storage Write API |
| **Daily or hourly reports** | Batch | Scheduled loads, BigQuery SQL, Dataform |
| **Logic in SQL, owned by analysts** | ELT | BigQuery, Dataform |
| **Data must be masked before storage** | ETL | Dataflow with Sensitive Data Protection |
| **Copy changes out of a production DB** | CDC into OLAP | Datastream to BigQuery |
| **Existing Spark jobs** | Batch or micro-batch ETL | Dataproc or Dataproc Serverless |

Two defaults help when the requirements are vague. Start with batch and ELT, because they're cheaper and easier to operate, and move to streaming only for the data that truly needs it. And design every step to be idempotent from the first version, because adding it later means rewriting the pipeline.

Mixed designs are normal. One company can stream the five event types that drive live operations and batch-load the other fifty sources overnight.

<div class="callout callout-trap" markdown="1">
**Common trap.** Streaming everything "to be future-proof". Each streaming job is a service to monitor around the clock. If nobody reads the result for hours, a batch job gives the same business value for a fraction of the effort.
</div>

## An end-to-end example

Picture Cordillera Freight, a trucking company running routes between Santiago and the northern mines. Its requirements:

- Dispatchers need each truck's position and status on a map, at most a minute old.
- Finance needs invoices per customer every night, computed from completed trips in the operational PostgreSQL database.
- Driver phone numbers must never reach the analytics platform.
- When the fuel-cost formula changes, the last 90 days of trip costs must be recomputed.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Truck GPS devices</span>
<span class="arch-box">Trips DB (Cloud SQL)</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Pub/Sub topic</span>
<span class="arch-box">Datastream CDC</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Process</p>
<span class="arch-box">Dataflow streaming (ETL)</span>
<span class="arch-box">Dataform SQL in BigQuery (ELT)</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Store</p>
<span class="arch-box">Raw files in Cloud Storage</span>
<span class="arch-box">BigQuery raw and curated</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">Live dispatch map</span>
<span class="arch-box">Invoices and reports</span>
</div>
</div>
<figcaption class="diagram-caption">One streaming path and one batch path; Dataform transforms trips after they land in BigQuery.</figcaption>
</figure>

1. **Streaming path.** GPS devices publish positions to Pub/Sub every few seconds, each with a device-generated event ID. A Dataflow job drops the driver's phone number (ETL, because it must never be stored), keeps the latest position per truck and writes to BigQuery. The map reads that table.
2. **Batch path.** Datastream replicates the trips database into BigQuery raw tables, so analytics never queries production (OLTP to OLAP). Each night, Dataform models turn raw trips into invoice tables with SQL (ELT).
3. **Idempotency.** Invoice tables are partitioned by trip date, and each night's run overwrites the affected partitions. Positions are deduplicated by event ID, so a Pub/Sub redelivery doesn't create a phantom stop on the map.
4. **Reprocessing.** When the fuel formula changes, the team updates one Dataform model and reruns it for 90 date partitions. Raw trips are untouched, so the recomputation is a routine run, not a migration.

Only the data that needs seconds is streamed. Everything else stays batch, which keeps the always-on part of the platform small.

## How this maps to the PDE exam

These patterns sit underneath the "Designing data processing systems" and "Ingesting and processing data" domains. Scenarios rarely name the pattern; they describe a latency target, a compliance constraint or a retry problem, and expect you to infer it. Recognizing the signal is most of the work.

| Scenario signal | What it points to |
| --- | --- |
| "Within seconds", "real-time alerting" | Streaming with Pub/Sub and Dataflow |
| "Analysts maintain the logic in SQL" | ELT in BigQuery, Dataform |
| "Duplicate rows after a job retry" | Idempotent writes: partition overwrite or MERGE |
| "Reports slow down the production database" | Move analytics to OLAP, CDC with Datastream |

Exam domains and wording change over time, so check the official exam guide before booking.

## Key takeaways

- Pick **batch or streaming** by how fast someone must act.
- **ELT** in BigQuery by default; **ETL** when data must change before landing.
- **OLTP** runs the business; **OLAP** analyzes it.
- Make every step **idempotent**: overwrite, MERGE or dedupe.
- **Raw data** plus idempotent steps makes reprocessing routine.

## Tomorrow

Day 5 opens up **BigQuery**: how it separates storage from compute, the difference between loading, streaming and external tables, and how on-demand and capacity pricing work.
