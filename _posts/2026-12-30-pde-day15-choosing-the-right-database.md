---
layout: post
title: "Choosing the right database on Google Cloud"
description: "How to pick between Cloud SQL, AlloyDB, Spanner, Firestore, Bigtable, Memorystore and BigQuery by starting from access patterns, consistency needs and scale, with a practical decision tree."
date: 2026-12-30 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 15
domains: [Designing data processing systems, Storing data]
tags: [gcp, data-engineering, certification]
---

Google Cloud offers more than half a dozen managed databases, and most of them can technically store any given dataset. The real question is which one will still fit when the data is a hundred times larger and someone asks for a report on top of it.

Picking the wrong store is one of the most expensive design mistakes on a data platform, because migrating later means rewriting both the application and its pipelines.

This article gives you a method instead of a catalog: start from the access pattern, decide between relational and non-relational, separate transactional from analytical work, and then walk a decision tree to the service.

<!--more-->

## Access patterns come first

An **access pattern** is a precise description of how data is written and read. It's the single most useful input for choosing a database, and it's what a good requirements conversation should produce before anyone names a product.

Five questions capture most of it:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Shape of reads</strong><span>One row by key, a range, or a scan of millions?</span></li>
<li class="step-1"><strong>Shape of writes</strong><span>Single-row updates, appends, or bulk loads?</span></li>
<li class="step-2"><strong>Consistency</strong><span>Must every reader see the latest write at once?</span></li>
<li class="step-2"><strong>Scale and latency</strong><span>Rows, requests/sec, latency target</span></li>
<li class="step-3"><strong>Geography</strong><span>One region, or users writing on several continents?</span></li>
</ol>
<figcaption class="diagram-caption">Answer these before naming any product; together they narrow the field to one or two services.</figcaption>
</figure>

Writing the answers down as concrete statements makes them testable. Compare "we need a fast database" with these:

| Workload | Read pattern | Write pattern | Latency target |
| --- | --- | --- | --- |
| **Shopping cart** | Get cart by user ID | Update a few items | Tens of ms |
| **Sensor history** | Last 24 h for one device | Append millions of points/min | Single-digit ms |
| **Monthly revenue** | Scan and aggregate a year | Nightly batch load | Seconds is fine |
| **Bank transfer** | Read two balances | Update both atomically | Tens of ms |
| **Session token** | Get by token | Set with expiry | Sub-millisecond |

Each row already points to a different family of database. The sensor history needs key-range scans at high write throughput; the revenue report needs columnar scans; the transfer needs multi-row transactions; the token needs an in-memory cache.

<div class="callout callout-key" markdown="1">
**Key idea.** The same data can deserve two stores. Orders live in a transactional database for the app and are replicated to an analytical one for reporting. One database serving both patterns well is the exception, not the rule.
</div>

## Relational vs non-relational

**Relational** databases store data in tables with a fixed schema, enforce relationships between them, and answer arbitrary questions with SQL and joins. On Google Cloud that means **Cloud SQL** (managed MySQL, PostgreSQL and SQL Server), **AlloyDB** (PostgreSQL-compatible, built for demanding workloads) and **Spanner** (relational, horizontally scalable, strongly consistent).

**Non-relational** (NoSQL) databases give up some of that generality in exchange for scale, flexible schemas or speed on a narrow access pattern:

| Service | Data model | Shines at | Gives up |
| --- | --- | --- | --- |
| **Firestore** | Documents in collections | App data, real-time sync, offline mobile | Joins, heavy aggregation |
| **Bigtable** | Wide-column, sorted by row key | Huge write rates, key and range reads | Multi-row transactions, ad hoc joins |
| **Memorystore** | In-memory key-value | Caching, sessions, leaderboards | Durability as primary store |

The trade-off is about *who does the work*. In a relational database you model the data once, normalized, and the query engine figures out how to answer each new question. In a NoSQL store you design the layout around the queries you already know, often duplicating data, and in return each of those queries is very fast at any scale. A new, unplanned question can mean a new table or a pipeline.

Firestore also runs in **Datastore mode** for server-side workloads that used the older Datastore API, and Google has added a MongoDB-compatible option. Product options here have moved quickly, so check the current Firestore docs before relying on a specific mode.

<div class="callout callout-trap" markdown="1">
**Common trap.** Choosing NoSQL because the schema "might change". Relational databases handle new columns fine. Pick a non-relational store for its scale or access pattern, not to avoid writing a schema.
</div>

## Analytical vs transactional

The second split is about the kind of work, and it's the one that most often decides between BigQuery and everything else.

**Transactional (OLTP)** workloads run many small operations: insert an order, update a balance, read one customer. They need low latency per operation and **ACID** guarantees, so concurrent updates never leave data half-written. **Analytical (OLAP)** workloads run few large queries that read millions or billions of rows, usually a handful of columns at a time, and aggregate them.

| Aspect | Transactional (OLTP) | Analytical (OLAP) |
| --- | --- | --- |
| **Typical query** | One order by ID | Revenue by region by month |
| **Rows touched** | A few | Millions to billions |
| **Storage layout** | Row-oriented | Column-oriented |
| **Concurrency** | Thousands of small writes | Fewer, heavier reads |
| **Google Cloud services** | Cloud SQL, AlloyDB, Spanner, Firestore | BigQuery |

Row storage keeps every column of a record together, which is ideal for fetching or updating one record. Columnar storage keeps each column together, so a query that sums one column reads only that column and compresses it well.

That's why BigQuery can scan terabytes quickly yet is the wrong home for an app that updates single rows thousands of times a second: DML in BigQuery has quotas and is designed for batches, not per-click updates.

The line has blurred in useful ways:

- **AlloyDB's columnar engine** speeds up analytical queries on operational data.
- **Data Boost** in Spanner and Bigtable runs analytical reads on separate compute, without slowing serving.
- **Federated queries** let BigQuery read Cloud SQL and Spanner directly.

These suit occasional or near-real-time questions. For a full analytics platform, the standard pattern is still to replicate into BigQuery with **Datastream** or a pipeline.

<div class="callout callout-tip" markdown="1">
**Exam tip.** When a scenario has an operational database struggling under reporting queries, the usual fix isn't a bigger instance. It's moving the analytics to BigQuery, often with Datastream, so each system does the work it's built for.
</div>

## A decision tree

With access pattern, data model and workload type settled, the choice follows a short tree. Start with the most decisive question, the kind of workload, then narrow down.

```mermaid
flowchart TD
  A{Large-scale analytics?} -->|Yes| B[BigQuery]
  A -->|No| C{Relational, needs joins?}
  C -->|Yes| D{Global scale or writes?}
  D -->|Yes| E[Spanner]
  D -->|No| F[Cloud SQL or AlloyDB]
  C -->|No| G[Bigtable, Firestore or Memorystore]
```
<p class="diagram-caption">Workload type settles BigQuery first; scale and data model separate the operational stores.</p>

The leaves of the tree still hide a choice or two. This table resolves them:

| Choose | Over | When |
| --- | --- | --- |
| **Cloud SQL** | AlloyDB | Standard app, MySQL or SQL Server, cost matters most |
| **AlloyDB** | Cloud SQL | Heavy PostgreSQL, mixed OLTP and analytics |
| **Spanner** | Cloud SQL | Outgrows one instance, or needs global consistency |
| **Bigtable** | Firestore | Very high write rates, key and range reads |
| **Firestore** | Memorystore | Durable app data, mobile sync, documents |
| **Memorystore** | Firestore | A cache or session store in front of another DB |

A few production details sharpen the picture:

- **Cloud SQL** scales up (bigger machine) and adds read replicas, but writes go to one primary. High availability uses a standby in another zone of the same region.
- **Spanner** scales out by adding compute capacity, keeps strong consistency across regions, and supports both GoogleSQL and PostgreSQL dialects. Smaller instance sizes now exist, so it's no longer only for huge deployments, but check current editions and pricing.
- **Bigtable** needs careful **row key design** to spread load, and it supports transactions only within a single row. Day 16 covers it in depth.
- **Memorystore** offers Redis, Valkey and Memcached engines; treat it as a cache that can be rebuilt, not as the system of record.

Exact limits, such as the maximum storage of a Cloud SQL instance or the smallest Spanner configuration, change over time. Use the official docs for numbers; use the tree for reasoning.

## An end-to-end example

**Ruta Austral** is a fictional intercity bus company selling tickets in Chile through a web app and a mobile app. Its current system keeps everything in one MySQL database on a VM, and every December it slows down just when sales peak. The team splits the workload by access pattern:

| Need | Access pattern | Store |
| --- | --- | --- |
| **Seat reservations** | Atomic multi-row updates, no double booking | Cloud SQL for MySQL, HA |
| **Seat map cache** | Very frequent reads, seconds-old is fine | Memorystore |
| **Bus GPS positions** | Append every few seconds, read by bus and time | Bigtable |
| **Traveler profiles** | Per-user documents, offline mobile app | Firestore |
| **Sales and route analytics** | Scans over years of trips | BigQuery |

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Web and mobile apps</span>
<span class="arch-box">Bus GPS devices</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Operational stores</p>
<span class="arch-box">Cloud SQL reservations</span>
<span class="arch-box">Memorystore seat cache</span>
<span class="arch-box">Firestore profiles</span>
<span class="arch-box">Bigtable positions</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Replicate</p>
<span class="arch-box">Datastream CDC</span>
<span class="arch-box">Dataflow batch export</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Analyze</p>
<span class="arch-box">BigQuery</span>
<span class="arch-box">Looker dashboards</span>
</div>
</div>
<figcaption class="diagram-caption">Each operational store serves one access pattern; BigQuery is the single place where they meet for analysis.</figcaption>
</figure>

1. **Reservations** stay relational. Booking seat 14 on the 08:30 bus to Puerto Montt must update the seat and create the ticket in one transaction. Cloud SQL with high availability covers this: the company sells in one country and one primary handles its peak write rate.
2. **The seat map** is read far more often than it changes. Memorystore caches it per trip and is refreshed on each booking, which takes most read load off Cloud SQL.
3. **GPS positions** arrive from hundreds of buses every few seconds and are read as "positions for bus X between two times". A row key like `bus_id#reversed_timestamp` keeps one bus's recent points together in Bigtable.
4. **Traveler profiles** fit Firestore: one document per user, readable offline in the app.
5. **Analytics** never touches production. Datastream replicates reservations into BigQuery; a daily Dataflow job exports trip summaries from Bigtable.

The team also writes down the trigger for revisiting the design: if Ruta Austral expands to Argentina and Peru and needs one shared seat inventory with writes in several regions, reservations move to **Spanner**. Naming that trigger now avoids both over-engineering today and a surprise migration later.

## How this maps to the PDE exam

Choosing a store is central to the *Designing data processing systems* and *Storing data* domains. Scenarios rarely name the access pattern; they hide it in clues like these:

| Scenario clue | Likely store |
| --- | --- |
| **SQL analytics over TB to PB** | BigQuery |
| **Global, strongly consistent transactions** | Spanner |
| **Lift-and-shift MySQL, PostgreSQL, SQL Server** | Cloud SQL |
| **Time series or IoT at very high write rates** | Bigtable |
| **Mobile app data with offline sync** | Firestore |

Map each clue to a pattern, then the pattern to a service, and prefer the most managed option that meets every requirement. Domain names and weights can change, so check the official exam guide.

## Key takeaways

- Start from the **access pattern**, not the product.
- **Relational** answers new questions; **NoSQL** serves known queries fast.
- Keep **OLTP and OLAP apart**: app databases vs BigQuery.
- Use **Spanner** when one relational instance isn't enough.
- One application often uses **several stores**, each matched to one pattern.
- Check official docs for **limits and pricing**; reason with the decision tree.

## Tomorrow

Day 16 goes deep on **Bigtable**: its data model, how to design row keys, why hotspotting happens, how replication works, and the workloads where it outperforms everything else.
