---
layout: post
title: "BigQuery performance: partitioning, clustering and queries that scan less"
description: "How partitioning and clustering let BigQuery skip data it doesn't need, how to write queries that take advantage of them, and the table-level controls that keep scan costs in check."
date: 2026-12-21 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 6
domains: [Storing the data, Preparing and using data for analysis, Maintaining and automating data workloads]
tags: [gcp, data-engineering, certification]
---

Yesterday's article ended with a simple rule: in BigQuery, cost and speed follow the data a query reads. Today is about reading less. Partitioning splits a table into segments that a query can skip entirely, and clustering sorts data inside those segments so BigQuery can skip blocks too.

This article covers both, the query habits that make them work, and the controls that stop a careless query before it scans a whole table.

<!--more-->

## Partitioning options

A **partitioned table** is divided into segments, called partitions, based on the value of one column or on when the data arrived. When a query filters on that column, BigQuery reads only the matching partitions and ignores the rest. This is called **partition pruning**, and it reduces both the bytes billed and the time the query takes.

There are three ways to partition a table:

| Type | Partition key | Granularity | Typical use |
| --- | --- | --- | --- |
| **Time-unit column** | A `DATE`, `TIMESTAMP` or `DATETIME` column | Hour, day, month or year | Events with a business timestamp |
| **Ingestion time** | When BigQuery received the row | Hour, day, month or year | Sources with no reliable timestamp |
| **Integer range** | An `INT64` column | Start, end and interval you define | Customer or store IDs in buckets |

**Time-unit column partitioning** is the default choice for event data. The partition follows the business date, so late-arriving rows still land in the right partition. Daily fits most tables; go hourly for very large daily volumes, monthly or yearly for thin, long history.

**Ingestion-time partitioning** uses a pseudo-column, `_PARTITIONTIME` (or `_PARTITIONDATE` for daily tables), filled in when rows arrive. It's useful when the source has no trustworthy timestamp, but a row that arrives three days late lands in today's partition, which can surprise people filtering by business date.

**Integer-range partitioning** splits by a numeric column into fixed-size ranges, for example `store_id` from 0 to 10,000 in steps of 100. It's less common and fits tables queried mostly by an ID range rather than by time.

A daily partitioned table looks like this:

```sql
-- One partition per day of the event.
-- Old partitions are deleted after two years.
CREATE TABLE shop.orders (
  order_id    STRING NOT NULL,
  order_ts    TIMESTAMP NOT NULL,
  country     STRING,
  customer_id STRING,
  amount_clp  NUMERIC
)
PARTITION BY DATE(order_ts)
OPTIONS (
  partition_expiration_days = 730,
  require_partition_filter = TRUE
);
```

A few details matter in production:

- A table can have **only one** partitioning column.
- Rows with a `NULL` partition value go to a `__NULL__` partition; rows outside an integer range go to `__UNPARTITIONED__`.
- Each table has a maximum number of partitions (10,000 at the time of writing; check the quotas page), so hourly partitions over many years can hit it.

Partitions are also the natural unit for **overwrites**. A load or query can replace exactly one day through the partition decorator, such as `orders$20261220`, which makes Day 4's idempotent reprocessing practical.

<div class="callout callout-trap" markdown="1">
**Common trap.** Partitioning by a column queries never filter on. If dashboards filter by `order_ts` but the table is partitioned by `load_date`, every query still scans every partition. Partition by the column people actually put in the `WHERE` clause.
</div>

## Clustering

Partitioning cuts a table into large pieces. **Clustering** works inside each piece: BigQuery sorts the data by up to **four** columns you choose and stores it in blocks, keeping metadata about the range of values in each block. When a query filters or aggregates on those columns, BigQuery can skip blocks whose ranges can't match. This is called **block pruning**.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Whole table</strong><span>Every row, every day, every country</span></li>
<li class="step-2"><strong>Partition pruning</strong><span>Keep only partitions in the date filter</span></li>
<li class="step-3"><strong>Block pruning</strong><span>Inside them, keep only blocks for the filtered values</span></li>
<li class="step-3"><strong>Column read</strong><span>Read only the columns the query selects</span></li>
</ol>
<figcaption class="diagram-caption">Each layer narrows what BigQuery reads; the bytes billed are what survives every layer.</figcaption>
</figure>

**Column order matters.** Data is sorted by the first clustering column, then by the second within it, and so on. A filter on the first column prunes well; a filter only on the third column prunes much less. Put the column most often used in filters first, and generally go from coarser to finer: `country`, then `customer_id`.

| Feature | Partitioning | Clustering |
| --- | --- | --- |
| **Columns** | One | Up to four, in order |
| **Pruning unit** | Whole partitions | Storage blocks |
| **Cost known before running** | Yes, in the dry run | No; dry run shows an upper bound |
| **Best for** | Time filters, lifecycle, overwrites | High-cardinality filters and joins |
| **Maintenance** | None | Automatic reclustering, no charge |

Clustering keeps working as data arrives. New rows are written into blocks that may overlap older ones, and BigQuery reclusters in the background automatically, without charging you for it. You can add clustering to an existing table or change its columns, though only data written afterwards follows the new order until the table is rewritten.

Clustering also helps when partitioning doesn't fit. A table with little data per day gets tiny partitions that add overhead without saving much; clustering the same table by date and a second column often works better. And because clustering has no partition count limit, it suits high-cardinality columns such as `customer_id` or `device_id`, which could never be partitions.

<div class="callout callout-key" markdown="1">
**Key idea.** Partition by **time**, cluster by **what you filter on next**. Most large fact tables end up with both: `PARTITION BY` a date, `CLUSTER BY` two or three columns that appear in filters and joins.
</div>

## Writing efficient queries

A well-designed table only pays off if queries use it. The good news is that the habits are few and easy to check, because the console shows the estimated bytes before you run a query and the execution details afterwards.

**Filter on the partition column directly.** Pruning works reliably when the partition column is compared to constants or query parameters. Comparing it to the result of a subquery, or wrapping it in a function the planner can't reason about, can force a scan of every partition.

```sql
-- Prunes: direct filter on the partition column.
SELECT country, SUM(amount_clp) AS revenue
FROM shop.orders
WHERE order_ts >= TIMESTAMP('2026-12-01')
  AND order_ts <  TIMESTAMP('2026-12-08')
GROUP BY country;

-- May not prune: the date range comes from
-- another table. Compute it first, then pass
-- it in as a constant or a query parameter.
SELECT country, SUM(amount_clp) AS revenue
FROM shop.orders
WHERE DATE(order_ts) >= (
  SELECT MAX(report_start) FROM shop.calendar)
GROUP BY country;
```

The rest of the habits fit in a table:

| Habit | Why it saves | Instead of |
| --- | --- | --- |
| **Name the columns** | Columnar storage bills per column read | `SELECT *` |
| **Use the table preview** | Browsing rows in the console is free | `SELECT * ... LIMIT 10` |
| **Filter before joining** | Smaller inputs to the shuffle | Joining full tables, filtering after |
| **Approximate when exact isn't needed** | `APPROX_COUNT_DISTINCT` uses far less memory | `COUNT(DISTINCT ...)` on billions of rows |
| **Materialize reused results** | Compute once, read many times | Repeating the same heavy CTE in many queries |

Two more habits are worth knowing. `SELECT * EXCEPT (raw_payload)` keeps the convenience of `*` while dropping one heavy column. And for joins, filtering both sides on their partition and clustering columns before the join is the change that most reduces the data moved between stages.

When a query is still slow, open its **execution details**. The query plan shows each stage, how many rows it read and wrote, and how much time workers spent waiting, reading, computing and writing. A stage that reads far more rows than it outputs is usually a missing filter; a stage where one worker takes much longer than the average points to skewed data, such as one customer with most of the rows.

<div class="callout callout-tip" markdown="1">
**Exam tip.** When a scenario says queries "always filter by date" and costs are too high, the expected fix is partitioning by that date. When it adds "and by customer" or "by region", add clustering on those columns.
</div>

## Cost controls

Good table design and query habits reduce cost on average. Controls make sure the worst case is bounded, even when someone writes a bad query on a Friday afternoon. They work at three levels: the table, the query, and the project.

| Control | Level | What it does |
| --- | --- | --- |
| **Require partition filter** | Table | Rejects queries without a filter on the partition column |
| **Partition and table expiration** | Table or dataset | Deletes old partitions or tables automatically |
| **Maximum bytes billed** | Query | Fails the query if it would bill more than the limit |
| **Dry run** | Query | Returns the bytes a query would scan, without running it |
| **Custom quotas** | Project or user | Caps the bytes scanned per day |
| **Reservation max slots** | Reservation | Caps capacity spend under editions pricing |

**Require partition filter** is the cheapest insurance on large tables. With it set, a query against the table without a usable filter on the partition column fails with an error instead of scanning years of data. It's set per table and can be turned on for existing tables.

**Expiration** controls storage cost. `partition_expiration_days` deletes each partition once it is older than the limit, which fits data with a retention rule (for example, keep raw clicks for 13 months). A default table expiration on a scratch dataset cleans up forgotten temporary tables.

**Maximum bytes billed** is set per query, in the console's query settings, the `bq` tool or the client libraries. It's a good default for scheduled queries and service accounts:

```bash
# Fail instead of billing more than ~50 GB.
bq query \
  --use_legacy_sql=false \
  --maximum_bytes_billed=50000000000 \
  'SELECT country, SUM(amount_clp)
   FROM shop.orders
   WHERE DATE(order_ts) = "2026-12-20"
   GROUP BY country'
```

**Custom quotas** limit how many bytes a project, or each user in it, can scan per day under on-demand pricing; once the limit is reached, further queries fail until the next day. Under editions pricing, the reservation's autoscaling maximum plays the same role for compute. **Budgets and alerts** in Cloud Billing complete the picture, but remember from Day 2 that they notify rather than stop spending.

<div class="callout callout-trap" markdown="1">
**Common trap.** Trusting the dry run estimate on a clustered table as the exact cost. The estimate counts partition pruning but not block pruning, so the real bill is often lower. It's an upper bound, which is fine for guardrails but misleading for comparisons.
</div>

## An end-to-end example

Picture Cordillera Freight, a fictional logistics company in Chile with 1,200 trucks that each send a GPS and engine reading every few seconds. The readings land in one BigQuery table, `fleet.pings`, which has grown to about 18 months of history. Three workloads read it, and the monthly bill has been climbing.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Truck GPS and engine data</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Pub/Sub</span>
<span class="arch-box">BigQuery subscription</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Store</p>
<span class="arch-box">fleet.pings by day</span>
<span class="arch-box">Clustered by depot, truck</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">Depot dashboards</span>
<span class="arch-box">Truck history lookups</span>
<span class="arch-box">Monthly fuel report</span>
</div>
</div>
<figcaption class="diagram-caption">One table serves three workloads; its layout is chosen from the filters they share.</figcaption>
</figure>

The team starts by reading `INFORMATION_SCHEMA.JOBS` (Day 5) and listing what the heavy queries filter on:

| Workload | Filters on | Frequency |
| --- | --- | --- |
| **Depot dashboards** | Last 24 hours, one depot | Every few minutes |
| **Truck history** | One truck, last 30 days | Dozens per day |
| **Fuel report** | One month, all depots | Once a month |

Every workload filters by time, so the table is partitioned by `DATE(ping_ts)`. Two of three also filter by depot or truck, so it's clustered by `depot_id, truck_id`, with depot first because dashboards run most often and each depot holds many trucks.

```sql
-- Rebuild the table with the new layout,
-- then swap names in a maintenance window.
CREATE TABLE fleet.pings_v2
PARTITION BY DATE(ping_ts)
CLUSTER BY depot_id, truck_id
OPTIONS (
  partition_expiration_days = 1095,
  require_partition_filter = TRUE
)
AS SELECT * FROM fleet.pings;
```

With round, illustrative numbers (about 540 daily partitions of similar size), each workload now reads a small slice of the table:

| Workload | Partitions read | Blocks read inside them |
| --- | --- | --- |
| **Depot dashboards** | About 2 of 540 | Only that depot's blocks |
| **Truck history** | About 31 of 540 | Only that depot and truck |
| **Fuel report** | About 30 of 540 | All blocks in the month |

Three controls follow:

- **Require partition filter** stops anyone from scanning all 18 months by accident.
- **Three-year partition expiration** enforces the retention rule without a cleanup job.
- **Maximum bytes billed** on the dashboard service account makes a broken filter fail loudly.

The real savings depend on how the data is distributed, so the team compares bytes billed in `INFORMATION_SCHEMA.JOBS` for a week before and after the change.

## How this maps to the PDE exam

Partitioning and clustering appear whenever an exam scenario involves BigQuery cost or speed, which is often. They belong to designing storage, preparing data for analysis, and keeping workloads efficient once they run. Scenarios rarely name the feature; they describe the symptom and the filters.

| Scenario signal | What it points to |
| --- | --- |
| "Queries filter on a date column; cost is high" | Partition by that date |
| "Filters on high-cardinality IDs too" | Cluster by those columns |
| "Analysts forget to filter by date" | Require partition filter |
| "Delete data older than N days automatically" | Partition expiration |
| "Stop a single query from overspending" | Maximum bytes billed |

Quotas, limits and console features change over time, so check the BigQuery documentation on partitioned and clustered tables and the current exam guide.

## Key takeaways

- **Partitioning** skips whole partitions; **clustering** skips blocks inside them.
- Partition by the **time column queries filter on**; one column only.
- Cluster by up to **four** columns, most-filtered first.
- Filter the partition column **directly**, and name the columns you need.
- **Partition filters**, **expiration** and **byte limits** cap the worst case.

## Tomorrow

Day 7 is the first case study: a **first analytics platform on Google Cloud**, connecting the landing zone in Cloud Storage, modeling in BigQuery, access and cost into one design.
