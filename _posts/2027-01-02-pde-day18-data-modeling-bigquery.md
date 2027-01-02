---
layout: post
title: "Data modeling in BigQuery: star schemas, nested data and faster dashboards"
description: "How to shape tables for BigQuery: star schemas, denormalization, nested and repeated fields, materialized views and BI Engine, and when each one pays off."
date: 2027-01-02 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 18
domains: [Storing the data, Preparing and using data for analysis]
tags: [gcp, data-engineering, certification]
---

A well-modeled BigQuery dataset is fast, cheap to query and easy to understand. BigQuery bends some rules from row-based databases: storage is cheap, scans cost money, and joins work but aren't free. This article covers star schemas, denormalization, nested data, and the two features that speed up dashboards: materialized views and BI Engine.

<!--more-->

## Star schemas

A **star schema** splits data into two kinds of tables. **Fact tables** record events you measure, such as sales, clicks or payments, one row per event at a declared grain. **Dimension tables** describe the things involved in those events: customers, products, stores, dates.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col stage--storage">
<p class="arch-head">Fact table</p>
<span class="arch-box">fact_sales: amount, qty</span>
<span class="arch-box">Keys to each dimension</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Dimensions</p>
<span class="arch-box">dim_date</span>
<span class="arch-box">dim_product</span>
<span class="arch-box">dim_store</span>
<span class="arch-box">dim_customer</span>
</div>
</div>
<figcaption class="diagram-caption">One fact table holds the measures; each dimension adds descriptive attributes through a key.</figcaption>
</figure>

| Table | Rows represent | Typical size | Changes |
| --- | --- | --- | --- |
| **Fact** | One business event | Billions of rows | Append-mostly |
| **Dimension** | One entity | Thousands to millions | Updated occasionally |
| **Date dimension** | One calendar day | A few thousand | Built once |

The star schema still earns its place in BigQuery. It gives analysts and BI tools a shape they understand, it keeps descriptive attributes in one place, and it works naturally with semantic layers such as Looker. BigQuery handles joins between a large fact table and small dimensions well, because the small side can be broadcast to every worker.

Dimensions change over time, and the model has to decide how. A **Type 1** dimension overwrites the old value. A **Type 2** dimension keeps history by adding a new row with validity dates, so a sale from last year still joins to the customer's old region.

BigQuery also lets you declare **primary and foreign keys**. They are **not enforced**, so they won't stop duplicates, but the optimizer can use them to skip unnecessary joins. Your pipeline still has to guarantee uniqueness.

<div class="callout callout-key" markdown="1">
**Key idea.** Always declare the **grain** of a fact table in one sentence, such as "one row per order line". Most wrong numbers on dashboards come from joining tables at different grains.
</div>

## Denormalization

**Denormalization** means copying attributes into the table that is queried, so a query needs fewer joins. In a transactional database that is usually a mistake, because every copy must be updated. In BigQuery the trade-off tilts the other way: storage is cheap, tables are mostly appended, and the expensive part is scanning and shuffling data during large joins.

| Approach | Strengths | Costs |
| --- | --- | --- |
| **Normalized (3NF)** | One place to update, no duplication | Many joins per query |
| **Star schema** | Clear model, BI-friendly | Joins to dimensions |
| **Wide flat table** | Simplest queries, no joins | Repeated values, hard updates |
| **Nested table** | No joins, keeps parent-child shape | Needs UNNEST to query children |

Denormalizing doesn't mean one giant table for everything. A common pattern keeps a star schema as the governed core and builds wide, denormalized tables on top of it for the heaviest dashboards. Because BigQuery storage is columnar, queries only pay for the columns they read, so extra columns in a wide table cost little when they aren't selected.

The real cost of denormalization is **change**. If a product's category is copied into a billion sales rows and the category is renamed, you either rewrite those rows or accept that history shows the old name. Decide which behavior the business wants before copying the attribute.

<div class="callout callout-trap" markdown="1">
**Common trap.** Denormalizing attributes that change often, such as a customer's current status, into a huge fact table. Keep volatile attributes in a dimension and join to them; copy only attributes that are stable or should be frozen at event time.
</div>

## Nested and repeated fields

BigQuery can store a parent and its children in the same row. A **STRUCT** (also called a RECORD) groups related fields, and an **ARRAY** holds a list of values or structs. Together they let one order row carry its customer details and all its line items, with no join at query time.

```sql
-- One row per order; line items nested inside it
CREATE TABLE shop.orders (
  order_id  STRING NOT NULL,
  order_ts  TIMESTAMP NOT NULL,
  store_id  STRING,
  customer  STRUCT<id STRING, segment STRING>,
  items     ARRAY<STRUCT<
              sku STRING, qty INT64, unit_price NUMERIC>>
)
PARTITION BY DATE(order_ts)
CLUSTER BY store_id;
```

To query the children, **UNNEST** turns the array into rows. Fields inside a struct are reached with dot notation:

```sql
-- Revenue per SKU for one day
SELECT item.sku,
       SUM(item.qty * item.unit_price) AS revenue
FROM shop.orders, UNNEST(items) AS item
WHERE DATE(order_ts) = '2027-01-01'
GROUP BY item.sku;
```

Nested data fits best when the children **belong to one parent** and are usually read together with it: line items of an order, events of a session, addresses of a customer. It fits poorly when the child is a shared entity with its own life, such as a product, because then every copy has to be updated.

| Data shape | Good model | Why |
| --- | --- | --- |
| **Order and its lines** | Nested ARRAY of STRUCT | Lines never exist without the order |
| **Session and its events** | Nested ARRAY | Read together, written once |
| **Sale and its product** | Star schema join | Product is shared and changes |
| **JSON with unknown keys** | JSON column | Schema varies per row |

Nesting also interacts with other features. Clustering columns must be top-level, non-repeated fields, which is why `store_id` sits outside the struct above. Partitioning and clustering were covered on Day 6.

<div class="callout callout-tip" markdown="1">
**Exam tip.** When a scenario says data "arrives as JSON with parent-child records" and asks to avoid costly joins, nested and repeated fields are usually the intended design.
</div>

## Materialized views

A **materialized view** stores the precomputed result of a query and keeps it up to date as the base table changes. For aggregations that dashboards run over and over, it replaces a large scan with a small read.

```sql
-- Daily revenue per store, kept fresh automatically
CREATE MATERIALIZED VIEW mart.daily_store_sales
OPTIONS (
  enable_refresh = true,
  refresh_interval_minutes = 60)
AS
SELECT sale_date, store_id,
       SUM(amount) AS revenue, COUNT(*) AS line_count
FROM mart.fact_sales
GROUP BY sale_date, store_id;
```

Three behaviors make BigQuery materialized views different from a table you refresh yourself:

- **Incremental refresh.** BigQuery refreshes in the background and, where the query allows it, processes only what changed in the base table.
- **Fresh results.** When the view is behind, BigQuery can combine the stored result with the new base data, so queries still return current answers by default.
- **Automatic rewrite.** A query written against the base table can be rewritten by the optimizer to read the view instead, without the user changing any SQL.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Base table changes</strong><span>New rows land in fact_sales</span></li>
<li class="step-2"><strong>Background refresh</strong><span>Only the changed data is aggregated</span></li>
<li class="step-3"><strong>Query rewrite</strong><span>Dashboard query reads the small view</span></li>
</ol>
<figcaption class="diagram-caption">The view absorbs the cost of aggregation once, instead of every dashboard paying it on every load.</figcaption>
</figure>

The catch is the supported SQL. Incrementally maintained views accept a limited set of constructs: aggregations and some joins work, while many functions and clauses don't. The supported features have grown over time, so check the current limitations page before designing around them.

For SQL outside those limits, BigQuery also offers non-incremental materialized views with a `max_staleness` setting: broader SQL, in exchange for results up to a given age.

| Option | Best for | Trade-off |
| --- | --- | --- |
| **Logical view** | Reusable SQL, access control | Computed on every query |
| **Materialized view** | Repeated aggregations | Limited SQL, storage cost |
| **Non-incremental MV** | Broader SQL | Results up to max_staleness old |
| **Scheduled query table** | Any SQL, fixed schedule | Stale between runs |

## BI Engine

**BI Engine** is an in-memory analysis layer for BigQuery. You reserve a capacity in memory for a project and location, and BigQuery keeps the data that dashboards use most in that memory, so interactive queries return in sub-second to a few seconds instead of running as regular jobs.

| Aspect | What to know |
| --- | --- |
| **Capacity** | A memory reservation per project and location |
| **What it speeds up** | SQL from Looker Studio, Looker and other BI tools |
| **Preferred tables** | Optionally limit acceleration to chosen tables |
| **When data doesn't fit** | Queries fall back, fully or partly, to normal BigQuery |
| **Cost** | Billed for the reserved memory; check current pricing |

BI Engine works best on top of a good model, not as a replacement for one. It accelerates the tables dashboards read, so a compact fact table, a few small dimensions and materialized views for the heaviest aggregates fit in far less memory than a raw event table.

You can see whether it helped: job metadata in `INFORMATION_SCHEMA` reports whether each query was fully, partially or not accelerated, and the reason when it wasn't. Use that to size the reservation instead of guessing.

<div class="callout callout-tip" markdown="1">
**Exam tip.** "Dashboards are slow and users expect sub-second response on BigQuery data" points to BI Engine. "The same aggregation runs thousands of times a day" points to a materialized view. Many good designs use both.
</div>

## An end-to-end example

**Mercado Andino** is a fictional online grocery marketplace in Chile. Orders arrive as JSON from its app, land in BigQuery as one flat table per order line, and feed a Looker Studio dashboard that store managers open every morning. The dashboard takes many seconds to load, and query costs grow each month because every tile scans months of raw data.

The data team reshapes the model in layers:

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">App order events</span>
<span class="arch-box">Product catalog</span>
<span class="arch-box">Store list</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Raw</p>
<span class="arch-box">orders, nested lines</span>
<span class="arch-box">Catalog snapshots</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Model</p>
<span class="arch-box">fact_sales</span>
<span class="arch-box">dim_product, Type 2</span>
<span class="arch-box">dim_store, dim_date</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">Materialized views</span>
<span class="arch-box">BI Engine</span>
<span class="arch-box">Looker Studio</span>
</div>
</div>
<figcaption class="diagram-caption">Raw data stays nested and complete; the model layer gives analysts a star schema; the serve layer makes dashboards fast.</figcaption>
</figure>

1. **Raw layer, nested.** Each order is stored as one row with its lines in an `ARRAY<STRUCT>`, partitioned by order date and clustered by store. Reprocessing an order means rewriting one row, not dozens.
2. **Star schema core.** Dataform builds `fact_sales` at the grain "one row per order line", plus `dim_product` as a Type 2 dimension so old sales keep the category they had when sold.
3. **Selective denormalization.** Store region and product category are copied into `fact_sales` as they were at sale time, because managers filter by them on every tile and the values should be frozen.
4. **Materialized views** hold daily revenue per store and per category. Dashboard tiles hit these instead of the fact table.
5. **BI Engine** gets a small reservation with the views and dimensions as preferred tables. The team checks `INFORMATION_SCHEMA` weekly to confirm queries are fully accelerated.

The result is a model with clear responsibilities: the raw layer preserves what happened, the star schema defines the meaning of each metric, and the serving layer makes the common questions cheap. Measure speed and cost before and after any change like this; the gain depends on data volume and query patterns.

## How this maps to the PDE exam

Data modeling shows up in *Storing the data* and *Preparing and using data for analysis*. Scenarios describe a performance or cost problem, or a new data source, and ask which table design or feature fixes it with the least effort.

| Scenario clue | What it points to |
| --- | --- |
| **Parent-child JSON, avoid joins** | Nested and repeated fields |
| **Analysts need a clear, governed model** | Star schema, possibly with Looker |
| **Same aggregate queried constantly** | Materialized view |
| **Slow interactive dashboards** | BI Engine |
| **History must keep old attribute values** | Type 2 dimension |

Feature limits and pricing change, and exam domain names can change too, so confirm details in the official docs and exam guide.

## Key takeaways

- **Scans cost more than storage**: model to read less.
- **Star schemas** are the clear core; declare each fact's grain.
- **Denormalize** stable attributes; keep volatile ones in dimensions.
- **Nested fields** suit children that belong to one parent.
- **Materialized views** precompute repeated aggregates.
- **BI Engine** serves dashboards from memory.

## Tomorrow

Day 19 zooms out from single tables to the whole estate: **lakehouse and data governance** with BigLake, Dataplex, catalog and lineage, Analytics Hub and data mesh on Google Cloud.
