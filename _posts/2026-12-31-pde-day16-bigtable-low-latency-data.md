---
layout: post
title: "Bigtable: low-latency data at scale"
description: "How Bigtable stores data, how to design row keys that avoid hotspots, how replication and app profiles work, and the workloads where Bigtable is the right choice."
date: 2026-12-31 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 16
domains: [Designing data processing systems, Storing data]
tags: [gcp, data-engineering, certification]
---

Bigtable is Google Cloud's wide-column NoSQL database, built for one job: reading and writing huge volumes of data by key, in single-digit milliseconds, at any scale. It sits behind time series, IoT telemetry, ad tech and real-time features, workloads where a relational database runs out of write capacity and a warehouse is far too slow per request.

Bigtable is simple to start and easy to get wrong, because almost everything depends on one decision: the row key. This article covers the data model, row key design, hotspotting, replication and the use cases where Bigtable fits.

<!--more-->

## The data model

A Bigtable **table** is a sorted map. Every row has a single **row key**, and rows are stored in lexicographic order of that key. There are no secondary indexes: the row key is the only thing Bigtable can look up quickly.

Inside a row, data is grouped into **column families**, declared when you create the table. Within a family you can write any number of **column qualifiers** on the fly, and each intersection of row and column holds one or more **cells**, each with a timestamp. Empty columns take no space, so tables are naturally sparse.

| Concept | What it is | Example |
| --- | --- | --- |
| **Row key** | The only indexed value; rows sorted by it | `turbine-0042#20261231T0930` |
| **Column family** | Group of columns, declared upfront | `metrics`, `status` |
| **Column qualifier** | Column name, created by writes | `metrics:wind_speed` |
| **Cell** | Value at row and column, timestamped | `12.4` at 09:30:00 |
| **GC policy** | Per family: max versions or max age | Keep 1 version, 90 days |

Under the hood, a table is split into **tablets**, contiguous ranges of rows. Nodes serve tablets, but the data itself lives in Google's distributed storage, not on the nodes. That separation is why adding nodes takes minutes and moves no data: Bigtable just reassigns tablets to the new nodes.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Instance</strong><span>Container for clusters, plus SSD or HDD storage</span></li>
<li class="step-1"><strong>Cluster</strong><span>Nodes in one zone; one or more per instance</span></li>
<li class="step-2"><strong>Nodes</strong><span>Compute that serves reads and writes</span></li>
<li class="step-2"><strong>Tablets</strong><span>Contiguous row ranges, rebalanced across nodes</span></li>
<li class="step-3"><strong>Storage</strong><span>Durable files, separate from the nodes</span></li>
</ol>
<figcaption class="diagram-caption">A containment hierarchy, not a data flow: compute and storage are separate, so resizing a cluster moves no data.</figcaption>
</figure>

Two guarantees shape how you model data. Writes to a **single row are atomic**, even across several columns, but there are no multi-row transactions. And reads are fast for a **single key or a contiguous key range**; anything else is a full table scan.

Bigtable speaks the HBase API, has client libraries for common languages, and has added a GoogleSQL query interface. SQL support is recent and still evolving, so check the current docs for what it can do; it doesn't change the fact that efficient reads follow the row key.

<div class="callout callout-key" markdown="1">
**Key idea.** Design a Bigtable table from the queries backwards. Write down every read the application needs, then choose a row key that turns each one into a single-row lookup or a prefix scan.
</div>

## Row key design

A good row key does two things at once: it groups data that is read together into a contiguous range, and it spreads writes evenly across that key space. The common techniques:

| Technique | What it does | Example key |
| --- | --- | --- |
| **Field promotion** | Moves query fields into the key | `device#metric#time` |
| **Delimiters** | Separates fields so prefixes work | `user123#2026-12` |
| **Reversed timestamp** | Puts newest rows first in a range | `sensor9#(MAX - ts)` |
| **Reverse domain** | Groups related sites together | `com.example.shop` |
| **Salting** | Prefixes a hash bucket to spread writes | `07#device42#ts` |

Start with the identifier you filter by most, then add fields from least to most specific. For "readings for one device in a time window", a key like `device_id#yyyyMMddHHmm` turns the query into a scan between two keys. If the app usually wants the latest readings, a reversed timestamp makes the newest row the first one found.

A small helper makes the format explicit and consistent across writers:

```python
# Build a row key: device first, then newest-first time.
MAX_TS = 10**13  # larger than any epoch-millisecond timestamp we will see

def row_key(device_id: str, event_ms: int) -> bytes:
    reversed_ts = MAX_TS - event_ms            # newer events sort first
    return f"{device_id}#{reversed_ts:013d}".encode()

# Scan the latest hour for one device:
#   start = row_key("dev-0042", now_ms)
#   end   = row_key("dev-0042", now_ms - 3_600_000)
```

A few rules that save pain later:

- **Keep keys short.** The key is stored with every cell, so long keys waste space and memory.
- **Zero-pad numbers.** Keys sort as bytes, so `9` comes after `10` unless both are padded.
- **Avoid keys you'll need to update.** Changing a row key means writing a new row and deleting the old one.
- **Prefer tall over wide.** Many narrow rows are easier to manage than rows that grow forever; very large rows hurt performance and have size limits (see the docs for current values).

<div class="callout callout-tip" markdown="1">
**Exam tip.** When a scenario needs fast reads by more than one field, the answer is usually a row key that combines them in query order, or a second table with a different key. Bigtable has no secondary indexes to fall back on.
</div>

## Hotspotting

A **hotspot** happens when a large share of reads or writes lands on a narrow range of row keys. Because each tablet is served by one node at a time, that node becomes the bottleneck while the others sit idle. Adding nodes doesn't help much: the hot range is still served by one of them at a time.

The classic cause is a key that starts with something **monotonically increasing**, such as a timestamp or a sequence number. Every new write sorts at the end of the table, so all writers hit the last tablet.

| Key pattern | Problem | Better choice |
| --- | --- | --- |
| **`timestamp#device`** | All writes go to the newest range | `device#timestamp` |
| **`order_id` (sequential)** | New IDs land in the last tablet | Reverse or hash-prefix the ID |
| **`country#...`** | One big country dominates | Add a higher-cardinality field first |
| **Hashed full key** | Spreads load but kills range scans | Hash only a bucket prefix |

**Salting** adds a small, deterministic prefix, such as `hash(device_id) % 20`, so writes spread across 20 ranges. The cost is that a time-range query for all devices must now run 20 scans and merge them. Use it only when the natural key can't spread load by itself.

When a table is already in production, **Key Visualizer** shows access heat maps by key range over time, and is the standard way to find hot ranges. Bigtable also needs some time and volume to split tablets well, so short tests on tiny datasets give misleading performance results.

<div class="callout callout-trap" markdown="1">
**Common trap.** Starting a key with the timestamp "because queries are by time". Put the entity first and time second; to read every entity for a time window, export to BigQuery or use a separate index table.
</div>

## Replication

A Bigtable instance can have **several clusters**, each in a different zone or region. Bigtable replicates writes between them automatically. Replication is **eventually consistent** by default: a write made in one cluster shows up in the others shortly after, usually within seconds, but not instantly.

How an application uses those clusters is set by an **app profile**, a routing policy each client connects with:

| Routing policy | How it behaves | Use it when |
| --- | --- | --- |
| **Single-cluster** | All requests go to one chosen cluster | You need read-your-writes or single-row transactions |
| **Multi-cluster** | Routes to the nearest available cluster | You want automatic failover and lowest latency |

Multi-cluster routing gives high availability: if a zone fails, requests move to another cluster with no client change. The trade-off is consistency, since two requests may hit different clusters. Single-row transactions (read-modify-write and check-and-mutate) need single-cluster routing for exactly that reason.

Replication serves several distinct goals, and a common design uses separate app profiles for each:

```mermaid
flowchart TD
  A[Serving app] -->|multi-cluster| B[Cluster A]
  A -->|failover| C[Cluster B]
  D[Batch analytics] -->|single-cluster| E[Cluster C]
  B <--> C
  C <--> E
```
<p class="diagram-caption">The serving app fails over between two clusters, while batch jobs are isolated on a third cluster so they never slow serving.</p>

Isolating batch work is now also possible with **Data Boost**, which runs analytical reads on separate serverless compute instead of a dedicated cluster. The number of clusters per instance and the regions allowed have changed over time, so check the replication docs for current limits.

<div class="callout callout-tip" markdown="1">
**Exam tip.** Bigtable replication is not Spanner-style global consistency. When a scenario needs strongly consistent transactions across regions, the answer moves from Bigtable to Spanner.
</div>

## Typical use cases

Bigtable fits when three things are true: the data is large, the access is by key or key range, and latency or write throughput matters. That describes a recognizable set of workloads:

| Workload | Why Bigtable fits | Example row key |
| --- | --- | --- |
| **Time series and IoT** | Very high append rate, range reads | `sensor#reversed_ts` |
| **Financial market data** | Fast writes, latest-value reads | `symbol#reversed_ts` |
| **Ad tech and personalization** | Profile lookup in milliseconds | `user_id` |
| **Fraud and ML features** | Fresh features per entity at serving time | `account_id#feature_set` |
| **Graph and web data** | Huge sparse adjacency lists | `com.example/page` |

It's a poor fit for others, and recognizing those matters just as much:

- **Ad hoc SQL and joins:** use BigQuery.
- **Multi-row transactions:** use Cloud SQL, AlloyDB or Spanner.
- **Small datasets:** a cluster has a minimum size and cost; for little data, Firestore or Cloud SQL is usually simpler and cheaper.
- **Mobile apps with offline sync:** use Firestore.

Two storage options exist per instance: **SSD**, the default and the right choice for low-latency serving, and **HDD**, cheaper for large, rarely read archives that tolerate higher latency. You can't switch an existing cluster's storage type in place, so pick deliberately. Node autoscaling is available and is a sensible default for spiky traffic.

## An end-to-end example

**Viento Sur Energía** is a fictional wind energy company running a few hundred turbines across southern Chile. Each turbine sends wind speed, rotor speed, power output and temperatures every few seconds. Operators need a live dashboard per turbine; data scientists need years of history for maintenance models.

The team writes down the reads before touching Bigtable:

| Read | Pattern | Answered by |
| --- | --- | --- |
| **Latest reading for a turbine** | First row of a prefix | `turbine#reversed_ts` |
| **Last 6 hours for a turbine** | Prefix range scan | Same key, bounded range |
| **Current alarms for a site** | Small set of rows by site | Second table `site#turbine` |
| **Monthly output by region** | Full aggregation | BigQuery |

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Turbine sensors</span>
<span class="arch-box">Site controllers</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Pub/Sub</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Process</p>
<span class="arch-box">Dataflow streaming</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Serve</p>
<span class="arch-box">Bigtable readings</span>
<span class="arch-box">Bigtable site alarms</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Analyze</p>
<span class="arch-box">Operator dashboard</span>
<span class="arch-box">BigQuery history</span>
</div>
</div>
<figcaption class="diagram-caption">Dataflow writes each reading to Bigtable for live serving; history reaches BigQuery for aggregation and models.</figcaption>
</figure>

1. **Ingest.** Turbines publish to Pub/Sub. A streaming Dataflow job validates readings and writes them to the `readings` table with the key `turbine_id#reversed_ts`.
2. **Schema.** One column family, `m`, with short qualifiers (`ws`, `rpm`, `kw`, `temp`). The GC policy keeps one version and 90 days of data, since older history lives in BigQuery.
3. **Load spread.** Turbine IDs come first, so writes from hundreds of turbines spread across the key space. No salting needed.
4. **Alarms.** The same Dataflow job writes active alarms to a small `alarms` table keyed by `site#turbine`, so the site view is one prefix scan.
5. **Replication.** A second cluster in another region with a multi-cluster app profile keeps the dashboard up if a zone fails. A few seconds of replication lag is fine for a dashboard.
6. **History.** Dataflow also writes each reading to BigQuery, partitioned by day. Ad hoc questions never touch Bigtable.

Table setup with the `cbt` CLI is short:

```bash
# Create the table and its single column family
cbt -instance=vientosur createtable readings
cbt -instance=vientosur createfamily readings m

# Delete a cell if it is not the newest version OR older than 90 days
cbt -instance=vientosur setgcpolicy readings m "maxage=90d or maxversions=1"
```

If the company later wants operators to filter "all turbines above 80 °C right now", the team won't add a scan over `readings`. They'll add another small table keyed for that question, or answer it in BigQuery.

## How this maps to the PDE exam

Bigtable appears in the *Storing data* and *Designing data processing systems* domains, usually as the answer for high-throughput, low-latency key access, and often as a row key design problem. Watch for these clues:

| Scenario clue | What it points to |
| --- | --- |
| **Millions of writes per second, ms reads** | Bigtable |
| **Slow writes concentrated on recent data** | Hotspot; timestamp-first key |
| **Need failover across zones or regions** | Multiple clusters, multi-cluster routing |
| **Analytics slowing the serving cluster** | Separate cluster or Data Boost |
| **Joins, ad hoc SQL, global transactions** | Not Bigtable: BigQuery or Spanner |

Exam domain names and weights can change, so check the official exam guide before you study.

## Key takeaways

- Bigtable is a **sorted map by row key**; the key is the only index.
- Design the key from **queries backwards**: entity first, then time.
- Avoid **monotonically increasing prefixes**; they create hotspots.
- Replication is **eventually consistent**; app profiles choose routing.
- Use it for **large, key-based, low-latency** workloads, not ad hoc SQL.
- Nodes and storage are **separate**, so scaling moves no data.

## Tomorrow

Day 17 covers the relational side: **Cloud SQL, AlloyDB and Spanner**, how each one scales and handles consistency, and how to choose between them.
