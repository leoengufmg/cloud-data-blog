---
layout: post
title: "Case study: a first analytics platform on Google Cloud"
description: "A fictional coffee retailer builds its first analytics platform: a Cloud Storage landing zone, layered BigQuery models, access by group and a bill with a ceiling, plus what changes as it grows."
date: 2026-12-22 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 7
domains: [Designing data processing systems, Ingesting and processing data, Storing the data, Maintaining and automating data workloads]
tags: [gcp, data-engineering, certification]
---

The first week of this series covered the foundations one at a time: projects and IAM, Cloud Storage, processing patterns, and BigQuery's pricing and table design. Today they come together in one design. We follow a fictional company from its requirements to a working platform, and every decision points back to the day that explained it.

The goal isn't the most impressive architecture. It's the smallest one that meets every requirement, that two engineers can run, and that can grow without a rewrite.

<!--more-->

## Requirements

**Pampa Coffee** is a fictional coffee roaster with 40 shops across Chile and an online store. Today, each shop manager emails a spreadsheet every Monday, and the finance team spends two days stitching them together. Leadership wants daily numbers instead, and has given the project two data engineers and a modest budget.

The team starts by writing down what the platform must do, and what each requirement means for the design:

| Requirement | Detail | Design consequence |
| --- | --- | --- |
| **Daily sales dashboards** | By 08:00, for yesterday | Nightly batch is enough (Day 4) |
| **Three sources** | Tills, web store, ads | One landing pattern per source |
| **Three years of history** | Raw kept to rebuild | Raw files kept, with lifecycle rules |
| **Customer privacy** | Few see emails, phones | Separate restricted dataset |
| **Store-level access** | Own shop only | Row-level filtering on one table |
| **Predictable cost** | Hard monthly ceiling | Quotas, byte limits and budgets |

Two things are just as important as what's on the list. Nobody asked for real-time data, so the design has no streaming. And the team is small, so every component must be serverless or fully managed.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Shop tills (CSV files)</span>
<span class="arch-box">Online store (Cloud SQL)</span>
<span class="arch-box">Google Ads</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Landing bucket</span>
<span class="arch-box">Federated query</span>
<span class="arch-box">Data Transfer Service</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Store</p>
<span class="arch-box">BigQuery raw dataset</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Process</p>
<span class="arch-box">Dataform models</span>
<span class="arch-box">Workflows and Scheduler</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">BigQuery marts</span>
<span class="arch-box">Looker Studio reports</span>
</div>
</div>
<figcaption class="diagram-caption">The whole platform: three sources, one warehouse, a handful of managed services.</figcaption>
</figure>

Everything lives in the `southamerica-west1` (Santiago) region, close to the users and the data. Day 2's hierarchy gives it a `data` folder with two projects, `pampa-data-dev` and `pampa-data-prod`, so experiments never touch the numbers leadership reads.

<div class="callout callout-key" markdown="1">
**Key idea.** Write the requirements as a table *before* choosing services. Each row should end in a design consequence; a service with no row pointing to it probably doesn't belong in the design.
</div>

## Landing zone in Cloud Storage

Every till exports the previous day's sales as a CSV file around midnight. A small agent at each shop uploads it to one bucket, `pampa-landing-prod`, with a predictable path:

```text
gs://pampa-landing-prod/
  pos/sales/dt=2026-12-21/store=017.csv
  pos/sales/dt=2026-12-21/store=018.csv
  pos/products/dt=2026-12-21/catalog.csv
```

The date in the path does real work. The nightly load reads exactly one prefix, and rerunning a day means pointing at the same prefix again (Day 4's idempotent reprocessing). The bucket sits in the same region as the BigQuery datasets, which load jobs require, and has **uniform bucket-level access** and **public access prevention** turned on (Day 3).

Access follows Day 3's roles. The shop agents share one service account with **Storage Object Creator** only: they can deliver files but can't read other shops' data or delete what they sent. The load pipeline's service account gets **Storage Object Viewer** on the bucket, since it only reads.

The files are tiny next to what BigQuery will hold, but they're the only copy of exactly what each till sent. They stay for three years, moving to a cheaper class once they're rarely read:

```json
{
  "rule": [
    {
      "action": {"type": "SetStorageClass",
                 "storageClass": "COLDLINE"},
      "condition": {"age": 90,
        "matchesStorageClass": ["STANDARD"]}
    },
    {
      "action": {"type": "Delete"},
      "condition": {"age": 1095}
    }
  ]
}
```

Coldline fits because a rebuild from files older than 90 days is rare, and its 90-day minimum storage duration is far shorter than the three-year retention, so early-deletion charges don't come into play. The online store and ad spend don't pass through the bucket at all, as the next section shows.

| Source | How it arrives | Lands in |
| --- | --- | --- |
| **Shop tills** | CSV upload per shop, nightly | Bucket, then BigQuery load job |
| **Online store** | Federated query to Cloud SQL, nightly | BigQuery raw table |
| **Google Ads** | BigQuery Data Transfer Service, daily | BigQuery raw tables |

<div class="callout callout-trap" markdown="1">
**Common trap.** Putting the bucket in a multi-region "to be safe" while the datasets live in one region. Load jobs need compatible locations, so the pipeline either fails or needs an extra copy step. Choose the region once and use it everywhere.
</div>

## Modeling in BigQuery

BigQuery holds three datasets, one per layer, so access and expiration can be set per layer rather than per table:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>raw</strong><span>Data as delivered, one table per source</span></li>
<li class="step-2"><strong>staging</strong><span>Typed, cleaned and deduplicated</span></li>
<li class="step-3"><strong>marts</strong><span>Facts and dimensions for reporting</span></li>
</ol>
<figcaption class="diagram-caption">Each layer reads only from the one before it, so a fix in staging flows into every mart.</figcaption>
</figure>

**raw** mirrors the sources. The till files are loaded with one `bq load` per day into a date partition with `--replace`, so a rerun replaces that day instead of adding duplicates. Load jobs have no charge for the load itself at the time of writing (Day 5).

The online store's orders are copied by a nightly query that uses `EXTERNAL_QUERY` through a BigQuery connection to Cloud SQL, reading only yesterday's rows. Ad spend arrives through the Data Transfer Service's Google Ads connector, with no code.

**staging** is where data gets trustworthy: casting text to dates and numbers, trimming store codes, dropping test transactions, and removing rows a till sent twice. Most staging models are views, since they're cheap to define and always current.

**marts** is what people query. The center is `fct_sales`, one row per line item across shops and the online store, partitioned by sale date and clustered by store and product, the filters every dashboard uses (Day 6). Around it sit small dimensions: `dim_store`, `dim_product` and `dim_date`. Day 18 goes deeper on star schemas and nested fields.

The transformations live in **Dataform**, as SQL files in a Git repository. Each model declares its dependencies with `ref()`, and Dataform runs them in order. The fact table is incremental, so each night only reprocesses recent days:

```sql
config {
  type: "incremental",
  schema: "marts",
  uniqueKey: ["sale_line_id"],
  bigqueryOptions: {
    partitionBy: "sale_date",
    clusterBy: ["store_id", "product_id"],
    // Merge scans only recent target partitions.
    updatePartitionFilter:
      "sale_date >= DATE_SUB(CURRENT_DATE(), INTERVAL 4 DAY)"
  },
  assertions: { nonNull: ["store_id"] }
}
-- Late files can still change the last 3 days.
SELECT * FROM ${ref("stg_sales_lines")}
${when(incremental(),
  `WHERE sale_date >= DATE_SUB(
     CURRENT_DATE(), INTERVAL 3 DAY)`)}
```

The three-day window catches files that arrive late, and the `uniqueKey` turns the write into a merge, so reprocessing a day updates rows rather than duplicating them.

`updatePartitionFilter` limits the merge to recent partitions of the target (one day wider than the source window, as a margin), which keeps it cheap and lets the table keep its required partition filter. The assertion fails the run if a sale has no store, before a broken number reaches a dashboard.

Orchestration stays light. **Cloud Scheduler** starts a **Workflows** execution at 05:00 that runs the till load for yesterday, waits for it, then starts the Dataform run. If any step fails, the execution fails, and a Cloud Monitoring alert on failed executions emails the team. Cloud Composer would work too, but one linear chain of four steps doesn't justify running Airflow (Day 13 compares them).

## Access and cost

Access is granted to **Google groups**, never to individuals, and at the dataset level, following Day 2. Pipelines use dedicated service accounts with only the roles their step needs.

| Principal | Role | Scope |
| --- | --- | --- |
| **data-engineers** group | BigQuery Data Editor | All datasets in dev; raw and staging in prod |
| **analysts** group | BigQuery Data Viewer | marts dataset only |
| **finance-leads** group | BigQuery Data Viewer | marts and restricted datasets |
| **Pipeline service account** | BigQuery Data Editor | raw, staging, marts in prod |
| **shop-NNN** groups | BigQuery Data Viewer | `fct_sales` and the dimensions only |
| **Everyone who queries** | BigQuery Job User | The project that runs and pays for queries |

Customer emails and phone numbers live in a separate **restricted** dataset, joined to the marts through a customer key. Most people never need them, and a separate dataset is the simplest boundary to audit. Day 22 shows the finer tools (authorized views and column-level policy tags) for when one dataset must serve both audiences.

Shop managers open one Looker Studio report that queries BigQuery with each viewer's own credentials. A filter hidden in a report isn't security, so the table itself carries a row access policy per shop:

```sql
-- Shop 017's manager sees only shop 017.
CREATE ROW ACCESS POLICY shop_017
ON marts.fct_sales
GRANT TO ("group:shop-017@pampa.example")
FILTER USING (store_id = "017");
```

Once a table has any row access policy, people outside every policy see no rows at all. So analysts, finance leads and the pipeline service account get one more policy with `FILTER USING (TRUE)`. Day 22 covers how policies combine.

Cost starts with **on-demand** pricing. The data is a few hundred gigabytes, the queries are predictable, and there's no steady load to fill a reservation (Day 5). The controls come from Day 6, one per way the bill can grow:

| Control | Where | Protects against |
| --- | --- | --- |
| **Require partition filter** | `fct_sales` and raw tables | Queries scanning three years by mistake |
| **Custom quota per user** | Prod project | One analyst's runaway day |
| **Maximum bytes billed** | Pipeline and report queries | A broken filter in a scheduled job |
| **Budget with alerts** | Billing account | Spend trending past the plan |
| **Labels and billing export** | Every resource | Not knowing which pipeline costs what |

Storage mostly takes care of itself: partitions not modified for 90 days drop to long-term storage pricing automatically, and the dev project's datasets have a default table expiration of 30 days, so forgotten experiments clean themselves up.

<div class="callout callout-tip" markdown="1">
**Exam tip.** When a scenario says users must see "only their own region" or "only their store" in a shared table, the answer is row-level security on the table, not separate copies of the data and not a filter in the BI tool.
</div>

## What we would change at scale

This design is deliberately small, and it says so. The useful question is which signal would make each piece change, so the team can grow the platform one part at a time instead of rebuilding it.

| Signal | Change | Series day |
| --- | --- | --- |
| **Ops want live shop stock** | Events through Pub/Sub, streamed by Dataflow | 8 to 10, 14 |
| **Nightly query slows the store database** | Change data capture with Datastream | 12 |
| **Dozens of pipelines with dependencies** | Cloud Composer for orchestration | 13 |
| **Query spend becomes steady and large** | Editions reservation with autoscaling | 5, 25 |
| **More teams publish their own data** | Dataplex catalog, quality and lineage | 19 |
| **Sensitive columns in shared tables** | Policy tags and authorized views | 22, 23 |

Two of these deserve a closer look.

The **federated query** is the first thing to outgrow. It reads straight from the production database, and as order volume grows it competes with customers checking out. Datastream reads the database's change log instead, replicating inserts, updates and deletes into BigQuery continuously, without querying the tables at all.

**Dataform plus Workflows** scales further than people expect, because Dataform already manages dependencies between SQL models. Composer earns its place when the graph spans many systems: file arrivals, Spark jobs, external APIs and SQL, with retries and backfills across all of them.

```mermaid
flowchart LR
  A[Nightly batch today] --> B{Need fresher data?}
  B -->|Shop events| C[Pub/Sub and Dataflow]
  B -->|Store database| D[Datastream CDC]
  B -->|No| E{Many pipelines?}
  E -->|Yes| F[Cloud Composer]
  E -->|No| G[Keep the design]
```
<p class="diagram-caption">Each change is triggered by a specific requirement, never by the platform simply getting older.</p>

What doesn't change is just as telling: the landing bucket, the region, the three BigQuery layers, partitioning and clustering, group-based access and the cost controls all carry over. A good first platform makes its foundations permanent and its edges replaceable.

<div class="callout callout-trap" markdown="1">
**Common trap.** Building the "at scale" version on day one. Streaming, CDC and Composer for a company with nightly reporting needs add cost and operational work for requirements nobody stated.
</div>

## How this maps to the PDE exam

Case studies are close to how the exam works. Scenarios describe a company, a few requirements and some constraints, then ask for the design that meets all of them, usually with the least operational overhead. Today's habits apply directly: turn each requirement into a design consequence, prefer managed and serverless services, and notice what the scenario *doesn't* ask for.

| Scenario signal | What it points to |
| --- | --- |
| "Daily reports", "small team" | Batch loads, SQL in BigQuery, light orchestration |
| "Keep raw data for reprocessing" | Landing bucket with lifecycle rules |
| "Users see only their region" | Row-level security |
| "Avoid load on the production database" | Datastream rather than direct queries |
| "Predictable or capped cost" | Quotas, byte limits, or a reservation |

The exam format and the official case studies change over time, so check the current exam guide on the Google Cloud certification site before booking.

## Key takeaways

- Write **requirements as a table**, each row a design consequence.
- Land raw files in a **dated, regional bucket** with lifecycle rules.
- Layer BigQuery into **raw, staging and marts**, built with **Dataform**.
- Grant access to **groups**; use **row-level security** per store.
- Cap cost with **filters, quotas, byte limits and budgets**.
- Grow **one signal at a time**: keep foundations, replace edges.

## Tomorrow

Day 8 opens the ingestion week with **Pub/Sub**: topics and subscriptions, push and pull delivery, ordering, exactly-once delivery and dead-letter topics, the building blocks for the streaming version of today's design.
