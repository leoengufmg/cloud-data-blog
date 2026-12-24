---
layout: post
title: "Dataflow and Apache Beam fundamentals"
description: "How Apache Beam describes a pipeline and how Dataflow runs it: PCollections and transforms, runners and autoscaling, classic and Flex templates, and production batch pipelines."
date: 2026-12-24 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 9
domains: [Designing data processing systems, Ingesting and processing data]
tags: [gcp, data-engineering, certification]
---

Yesterday's events landed in Pub/Sub, and the first week's files landed in Cloud Storage. Something now has to read them, clean them, join them and write the results somewhere useful. On Google Cloud, the managed answer for that work is **Dataflow**, which runs pipelines written with **Apache Beam**.

This article covers the Beam programming model, PCollections and transforms, how Dataflow runs and scales a job, templates for repeatable launches, and what a solid batch pipeline looks like.

<!--more-->

## The Beam programming model

Apache Beam is an open-source model for describing data pipelines. You write the pipeline once, with an SDK in Java, Python or Go, and a separate **runner** executes it. Dataflow is one runner; others run Beam on Apache Flink, Apache Spark or your laptop.

The model has four building blocks:

| Concept | What it is | Analogy |
| --- | --- | --- |
| **Pipeline** | The whole graph of steps, from reads to writes | A recipe |
| **PCollection** | A distributed dataset flowing between steps | The ingredients at each stage |
| **PTransform** | One processing step: read, map, group, write | A recipe step |
| **Runner** | The engine that executes the graph | The kitchen and its cooks |

When your program runs, it doesn't process data line by line. It builds a **graph** of transforms and hands that graph to the runner. The runner decides how many machines to use, how to split the input and how to recover from failures. Your code only describes *what* to compute.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Write</strong><span>Describe reads, transforms and writes with a Beam SDK</span></li>
<li class="step-2"><strong>Build the graph</strong><span>The SDK turns the code into a pipeline graph</span></li>
<li class="step-2"><strong>Submit</strong><span>The graph goes to a runner, such as Dataflow</span></li>
<li class="step-3"><strong>Execute</strong><span>The runner splits work across workers and retries failures</span></li>
</ol>
<figcaption class="diagram-caption">The same pipeline code can run locally for tests and on Dataflow in production.</figcaption>
</figure>

The other big idea is that Beam treats **batch and streaming as one model**. A file of last night's orders is a *bounded* dataset; a Pub/Sub subscription is an *unbounded* one. The same transforms apply to both, and the differences (windows, watermarks, triggers) are layered on top. That is tomorrow's topic.

<div class="callout callout-key" markdown="1">
**Key idea.** Beam is the *programming model*; Dataflow is a *managed service* that runs it. You can test a Beam pipeline on your laptop and run the identical code on Dataflow, Flink or Spark.
</div>

## PCollections and transforms

A **PCollection** is an immutable, distributed collection of elements. You never change one in place: each transform reads one or more PCollections and produces new ones. Every element also carries a **timestamp** and belongs to a **window**. In a simple batch pipeline, all elements sit in a single global window, so you can ignore both for now.

Transforms are where the work happens. A handful of core transforms cover most pipelines:

| Transform | What it does | Typical use |
| --- | --- | --- |
| **ParDo** | Runs your function on each element, emits zero or more outputs | Parse, filter, enrich, validate |
| **GroupByKey** | Gathers all values that share a key | Group orders by customer |
| **Combine** | Aggregates values, per key or globally | Sums, counts, averages |
| **CoGroupByKey** | Joins several keyed PCollections by key | Join orders with payments |
| **Flatten** | Merges PCollections of the same type | Combine files from several regions |
| **Partition** | Splits one PCollection into several | Route records by country |

**ParDo** deserves a closer look. It runs a **DoFn**, your function, on every element, in parallel across workers. A DoFn can emit several outputs, or none, which makes it the tool for filtering and for splitting good records from bad ones. It can also read a **side input**: a small dataset, such as a product catalog, that every worker gets a full copy of.

Here is a compact Python pipeline that reads order lines, totals revenue per store and writes the result:

```python
import apache_beam as beam

SRC = "gs://kiltro-raw/orders/*.csv"
DST = "gs://kiltro-curated/revenue"

def parse(line):
    # "store_id,sku,qty,unit_price"
    store, sku, qty, price = line.split(",")
    return store, int(qty) * float(price)

def fmt(store, total):
    return f"{store},{total:.2f}"

with beam.Pipeline() as p:
    (p
     | "Read" >> beam.io.ReadFromText(
         SRC, skip_header_lines=1)
     | "Parse" >> beam.Map(parse)
     | "Sum" >> beam.CombinePerKey(sum)
     | "Format" >> beam.MapTuple(fmt)
     | "Write" >> beam.io.WriteToText(DST))
```

Each `|` applies a transform and returns a new PCollection; the strings are step names that show up in the Dataflow job graph. **Composite transforms** bundle several steps under one name, so a 40-step pipeline can read as five clear stages in the monitoring UI.

<div class="callout callout-trap" markdown="1">
**Common trap.** Using `GroupByKey` and then summing in a ParDo. `Combine` does the same job but pre-aggregates on each worker before shuffling, so far less data crosses the network. Prefer `Combine` whenever the aggregation is associative and commutative, like sums and counts.
</div>

## Runners and autoscaling

The **DirectRunner** runs a pipeline on one machine. It's for unit tests and small samples, not production. The **DataflowRunner** submits the graph to the Dataflow service, which then manages everything else:

| Responsibility | What Dataflow does | You decide |
| --- | --- | --- |
| **Workers** | Creates and deletes Compute Engine VMs for the job | Machine type, max workers, region |
| **Work splitting** | Splits input and rebalances slow work | How the input is laid out |
| **Shuffle** | Moves grouped data through a managed shuffle service | Whether a group-by is needed |
| **Failures** | Retries failed bundles on healthy workers | Making writes safe to retry |
| **Monitoring** | Job graph, metrics and logs in the console | Alerts on job failure or lag |

Before execution, Dataflow optimizes the graph. **Fusion** merges consecutive steps, such as Read, Parse and Filter, into one stage so elements pass between them in memory instead of over the network. A group-by step breaks fusion, because data must be redistributed by key.

**Horizontal autoscaling** adds and removes workers during the job, based on how much work is left and how fast it's going, within the `max_num_workers` you set. **Dynamic work rebalancing** moves part of a slow worker's input to idle workers, which helps when one file or key is much larger than the rest.

**Dataflow Prime** adds vertical autoscaling, which adjusts worker memory, and right fitting, which gives different stages different resources. Check the Dataflow documentation for which features apply to your SDK and job type.

A Dataflow job runs as a **worker service account**, not as you. That account needs access to the job's sources, sinks and temporary bucket, plus the Dataflow Worker role. This follows Day 2's least-privilege idea: one service account per pipeline, with only the permissions that pipeline needs.

<div class="callout callout-tip" markdown="1">
**Exam tip.** "Minimal operational overhead", "autoscaling" and "unified batch and streaming" point to Dataflow. "Existing Spark or Hadoop jobs" points to Dataproc instead, which Day 11 covers.
</div>

## Templates

Running a pipeline from a developer's laptop works once. A production job needs to launch on a schedule, from an orchestrator, with different parameters each time, and without anyone installing the SDK. **Templates** solve that: the pipeline is packaged once and then launched by anyone with permission, from the console, `gcloud`, the REST API or a scheduler.

| Type | How it's packaged | Parameters | Use for |
| --- | --- | --- | --- |
| **Flex template** | Container image plus a spec file in Cloud Storage | Any, graph built at launch | New pipelines; the recommended option |
| **Classic template** | Pre-built job graph staged in Cloud Storage | Only runtime-aware ones | Maintaining existing templates |
| **Google-provided** | Ready-made Flex or classic templates | Fixed set per template | Common moves with no custom code |

The key difference is *when* the graph is built. A **classic template** freezes the graph at staging time, so parameters can only change values the pipeline reads at runtime. A **Flex template** builds the graph when the job launches, inside the container, so a parameter can even change which steps the pipeline has.

**Google-provided templates** cover common moves, such as Pub/Sub to BigQuery or text files in Cloud Storage to BigQuery. When one matches your need, it's often the fastest route to a working pipeline. The catalog changes over time, so browse it in the console or docs.

Launching a Flex template looks like this:

```bash
# Launch the nightly orders job.
B=gs://kiltro-templates
T=$B/orders.json
P=kiltro-prod.iam.gserviceaccount.com
SA=df-orders@$P

gcloud dataflow flex-template run \
  orders-2026-12-23 \
  --region=southamerica-west1 \
  --template-file-gcs-location=$T \
  --service-account-email=$SA \
  --parameters=run_date=2026-12-23
```

In practice an orchestrator calls this: Cloud Composer, Workflows or Cloud Scheduler.

## Batch pipelines

A batch pipeline reads a bounded input, processes all of it and finishes. Most follow the same shape:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Read</strong><span>Files from Cloud Storage or a table from BigQuery</span></li>
<li class="step-2"><strong>Validate</strong><span>Parse records; route bad ones to a dead-letter output</span></li>
<li class="step-2"><strong>Enrich and aggregate</strong><span>Join reference data, group and combine</span></li>
<li class="step-3"><strong>Write</strong><span>Load results into BigQuery or files</span></li>
</ol>
<figcaption class="diagram-caption">Bad records leave at the validate step instead of failing the whole job.</figcaption>
</figure>

**Reading.** Text, Avro and Parquet files in Cloud Storage split naturally across workers. Reading from BigQuery uses the Storage Read API, which streams table data to many workers in parallel. A large gzip file is a known trap: it can't be split, so a single worker reads it.

**Dead-letter outputs.** One malformed line shouldn't fail a job that processed millions of good ones, and it shouldn't vanish silently either. A DoFn with **multiple outputs** sends valid records down the main path and invalid ones, with the error message, to a separate table that someone reviews.

**Writing.** For batch writes to BigQuery, the connector usually uses load jobs: it stages files and loads them, which costs nothing for ingestion and is atomic per load. Write to a date-partitioned table and overwrite the day's partition, and a rerun replaces the data instead of duplicating it. This is Day 4's idempotency applied to a real pipeline.

**Cost.** Dataflow bills for worker resources (vCPU, memory and disk) and for data processed by the shuffle service, for as long as the job runs. Batch jobs that can wait can use **FlexRS**, which delays the start and uses a mix of VM types for a lower price. Pricing models change, so confirm current details on the Dataflow pricing page.

| Choice | Effect |
| --- | --- |
| **Splittable formats** | Parallel reads instead of one slow worker |
| **Combine instead of GroupByKey** | Less data shuffled, faster and cheaper |
| **Partition overwrite on write** | Safe reruns, no duplicates |
| **Max workers cap** | Bounded cost if input explodes |
| **FlexRS for non-urgent jobs** | Lower price for delayed start |

## An end-to-end example

Picture Kiltro Foods, a fictional online grocer in Valparaíso with 40 dark stores. Each store's system exports the day's order lines as CSV to a landing bucket shortly after midnight. Analysts want daily revenue and units per store and product category in BigQuery by 6 a.m., and finance needs to trust that a rerun never double-counts.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Store CSV exports</span>
<span class="arch-box">Product catalog table</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Store</p>
<span class="arch-box">Landing bucket</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Process</p>
<span class="arch-box">Dataflow Flex template</span>
<span class="arch-box">Catalog as side input</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">daily_sales table</span>
<span class="arch-box">rejected_lines table</span>
</div>
</div>
<figcaption class="diagram-caption">One nightly job reads the files, joins the catalog in memory and writes two BigQuery tables.</figcaption>
</figure>

The pipeline, packaged as a Flex template, takes `run_date` as its only parameter:

| Step | Transform | Detail |
| --- | --- | --- |
| **Read** | ReadFromText | All of that night's files under one date prefix |
| **Validate** | ParDo with two outputs | Bad lines go to `rejected_lines` with the reason |
| **Enrich** | ParDo with side input | Catalog (a few thousand SKUs) adds category |
| **Aggregate** | CombinePerKey | Key: store, date and category |
| **Write** | WriteToBigQuery, load jobs | Overwrites that date's partition |

Cloud Scheduler triggers the launch at 1 a.m. with the previous day's date. The worker service account can read the landing bucket and the catalog table, and write only to the two target tables. A max of 20 workers caps the worst-case cost if a store accidentally exports a year of history.

When a store's export arrives late, the team relaunches the template for that date. The partition is rebuilt from all files under the prefix, so revenue is correct and nothing is counted twice. When a firmware bug in one store's system writes prices with a comma decimal separator, those lines land in `rejected_lines` with a clear parse error. The rest of the stores' data is still on time.

## How this maps to the PDE exam

Dataflow is central to the processing domain, and Beam vocabulary appears directly in scenarios. Expect to recognize when Dataflow is the right tool, pick the right transform, and know how templates and service accounts make a pipeline repeatable and secure.

| Scenario signal | What it points to |
| --- | --- |
| "Serverless processing, batch and streaming, little ops" | Dataflow |
| "Reuse existing Spark code" | Dataproc, not Dataflow |
| "Non-developers launch with parameters" | Flex template |
| "Small lookup data joined to every record" | Side input |
| "Bad records must not stop the job" | Dead-letter output from a ParDo |

Product features and recommendations evolve, so check the current Dataflow documentation and exam guide.

## Key takeaways

- **Beam** describes the pipeline; **Dataflow** runs and scales it.
- **ParDo**, **GroupByKey** and **Combine** do most of the work.
- Dataflow handles workers, **fusion**, **autoscaling** and **shuffle**.
- **Flex templates** make launches repeatable and parameterized.
- Good batch jobs use **dead-letter outputs** and **idempotent writes**.

## Tomorrow

Day 10 takes the same model into unbounded data: **streaming with Dataflow**, covering event time versus processing time, windows, watermarks, triggers, late data and streaming into BigQuery.
