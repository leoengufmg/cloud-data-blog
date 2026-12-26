---
layout: post
title: "Dataproc: managed Spark and Hadoop on Google Cloud"
description: "How Dataproc runs Spark and Hadoop: cluster anatomy and lifecycle, ephemeral clusters, Dataproc Serverless, Cloud Storage instead of HDFS, and when to pick Dataproc over Dataflow."
date: 2026-12-26 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 11
domains: [Designing data processing systems, Ingesting and processing data, Maintaining and automating data workloads]
tags: [gcp, data-engineering, certification]
---

Many companies arrive on Google Cloud with years of Spark and Hadoop code, and rewriting it in Beam is rarely the first priority. Dataproc runs that code: open-source Spark, Hadoop and Hive on clusters that start in minutes and can be thrown away after each job.

This article covers how clusters work and live, the ephemeral cluster pattern, Dataproc Serverless, why Cloud Storage replaces HDFS, and how to choose between Dataproc and Dataflow.

<!--more-->

## Clusters and their lifecycle

A Dataproc cluster is a group of Compute Engine VMs with Hadoop, YARN and Spark installed and configured for you. Each VM plays one of three roles:

| Node type | What it does | Notes |
| --- | --- | --- |
| **Master** | Runs the YARN ResourceManager, HDFS NameNode and job drivers | One, or three in high-availability mode |
| **Primary worker** | Runs YARN containers and stores HDFS blocks | Standard VMs; the stable core |
| **Secondary worker** | Runs YARN containers only, no HDFS | Often Spot or preemptible VMs; cheap extra compute |

Clusters come in three shapes. **Standard** has one master and at least two workers. **High availability** has three masters, so a master failure doesn't kill running jobs. **Single node** puts everything on one VM, which is handy for development and small experiments.

What runs on the VMs is set by the **image version**. Each Dataproc image bundles specific versions of the OS, Spark, Hadoop and related libraries, so you pin the version your code was tested with instead of installing software yourself.

Beyond the defaults, you can add **optional components** (Jupyter or Flink, for example) and run **initialization actions**: scripts that execute on every node at creation time to install extra packages or set configuration.

A cluster moves through a simple lifecycle:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Create</strong><span>Pick image, machine types, components, init actions</span></li>
<li class="step-2"><strong>Run jobs</strong><span>Submit Spark, PySpark, Hive or SQL jobs</span></li>
<li class="step-2"><strong>Scale</strong><span>Autoscaling adds or removes workers as YARN load changes</span></li>
<li class="step-3"><strong>Stop or delete</strong><span>Manually or by idle, age or expiry rules</span></li>
</ol>
<figcaption class="diagram-caption">A cluster is cheap to create and delete, which is what makes the patterns in the next section practical.</figcaption>
</figure>

**Autoscaling policies** watch YARN memory metrics and add or remove workers within limits you set. The usual advice is to keep the primary worker count fixed and let autoscaling move the secondary workers.

Removing a primary worker means moving its HDFS blocks first, which is slow; removing a secondary worker only means draining its running containers, controlled by a graceful decommission timeout.

Clusters also support **scheduled deletion**: delete after a period of idleness, after a maximum age, or at a fixed time. It's the single most effective guard against a forgotten cluster quietly running all weekend.

```bash
# A small cluster that deletes itself
# after 30 idle minutes, or 8 hours at most.
gcloud dataproc clusters create etl-dev \
  --region=us-central1 \
  --image-version=2.2-debian12 \
  --num-workers=2 \
  --max-idle=30m \
  --max-age=8h
```

Image version names and supported releases change over time, so check the current list in the Dataproc docs before pinning one.

<div class="callout callout-trap" markdown="1">
**Common trap.** Putting Spot or preemptible VMs in the primary worker group to save money. Primary workers hold HDFS data; losing them can lose blocks and fail jobs. Use cheap VMs as secondary workers instead.
</div>

## Ephemeral clusters

On-premises, a Hadoop cluster is a long-lived asset: it's sized for peak load, shared by every team, and runs around the clock. Copying that model to the cloud keeps all its problems: idle capacity at night, noisy neighbors during the day, and one giant configuration nobody dares to touch.

The Dataproc way is the **ephemeral cluster**: create a cluster for a job (or a small group of related jobs), run it, and delete it. Because the data lives in Cloud Storage rather than on the cluster, nothing is lost when the VMs go away.

| Aspect | Long-lived shared cluster | Ephemeral per-job cluster |
| --- | --- | --- |
| **Cost** | Pays for idle hours | Pays only while jobs run |
| **Sizing** | One size for every workload | Sized for each job |
| **Isolation** | Jobs compete for YARN | Each job gets its own resources |
| **Configuration** | One set for everyone | Image and settings per job |
| **Startup** | Already running | A few minutes per run |

The startup time is the real cost of the pattern, so it suits batch work that runs for many minutes or hours, not interactive queries that need answers in seconds.

**Workflow templates** make the pattern repeatable. A template describes a *managed cluster* and a set of jobs with dependencies between them. When you instantiate it, Dataproc creates the cluster, runs the jobs in order, and deletes the cluster at the end, even when a job fails.

```yaml
# Simplified workflow template
placement:
  managedCluster:
    clusterName: nightly-sales
    config:
      workerConfig: {numInstances: 4}
jobs:
- stepId: clean
  pysparkJob:
    mainPythonFileUri: gs://acme/clean.py
- stepId: aggregate
  prerequisiteStepIds: [clean]
  pysparkJob:
    mainPythonFileUri: gs://acme/agg.py
```

Orchestrators fit the same pattern. Cloud Composer, covered on Day 13, has Dataproc operators that create a cluster, submit jobs and delete the cluster as separate tasks, or instantiate a workflow template in one step.

<div class="callout callout-key" markdown="1">
**Key idea.** Treat clusters as disposable compute, not as a place where data lives. Once code is in Cloud Storage, data is in Cloud Storage and metadata is in a shared metastore, any cluster can run any job.
</div>

## Dataproc Serverless

Ephemeral clusters still ask you to choose machine types, worker counts and autoscaling limits. **Dataproc Serverless for Spark** removes that step: you submit a Spark workload as a **batch**, and Google provisions, scales and releases the infrastructure for you.

Google has recently been presenting it under the name *Google Cloud Serverless for Apache Spark*; the concepts here are the same, but check the docs for current naming.

```bash
# No cluster: submit a PySpark batch.
gcloud dataproc batches submit pyspark \
  gs://acme-code/clean.py \
  --region=us-central1 \
  --deps-bucket=gs://acme-staging \
  -- --run-date=2026-12-25
```

What changes compared with a cluster:

| Aspect | **Dataproc cluster** | **Dataproc Serverless** |
| --- | --- | --- |
| **Engines** | Spark, Hadoop MapReduce, Hive, Flink and more | Spark (batches and interactive sessions) |
| **Sizing** | You choose VMs and autoscaling policy | Autoscaled for each workload |
| **Customization** | Init actions, optional components, SSH | Runtime version, custom container images |
| **Billing** | VMs plus a Dataproc fee, while the cluster exists | Resources the workload consumes |
| **Best for** | Many engines, fine control, steady load | Spark jobs with little tuning effort |

Serverless also offers **interactive sessions** for notebooks, so analysts can explore data with Spark without anyone creating a cluster. For job history after a batch finishes, you can point batches at a **Persistent History Server**, a small cluster that keeps the Spark UI for completed workloads.

The limits come from the model itself. If a job needs Hive on Tez, HBase, a custom daemon on every node, or SSH access to debug, it needs a cluster. Pricing is per unit of compute and shuffle storage consumed and differs from cluster pricing, so compare with the current pricing page for your workload.

<div class="callout callout-tip" markdown="1">
**Exam tip.** "Existing Spark jobs" plus "minimize operational overhead" or "don't manage clusters" points to Dataproc Serverless. "Existing Hadoop ecosystem tools" beyond Spark points to a Dataproc cluster.
</div>

## Storage with Cloud Storage

On-premises Hadoop keeps data in **HDFS**, on the disks of the same machines that compute. That coupling is exactly what prevents ephemeral clusters: delete the cluster and the data goes with it. Dataproc breaks the coupling with the **Cloud Storage connector**, preinstalled on every cluster, which lets Spark and Hadoop read and write `gs://` paths as if they were a file system.

```python
# Same Spark code; only paths change.
# Before: hdfs:///data/sales/2026/12/25/
SRC = "gs://acme-raw/sales/dt=2026-12-25/"
DST = "gs://acme-curated/sales_daily/"

df = spark.read.parquet(SRC)
(df.groupBy("store_id")
   .sum("amount")
   .write.mode("overwrite")
   .parquet(DST + "dt=2026-12-25/"))
```

| Store | Lives | Good for | Watch out for |
| --- | --- | --- | --- |
| **Cloud Storage** | Independently of any cluster | Inputs, outputs, the data lake | Object store semantics, not POSIX |
| **HDFS on workers** | Only while the cluster exists | Scratch data inside one job | Lost on delete; tied to primary workers |
| **Local SSD** | Only on its VM | Fast shuffle and spill | Size per VM; no durability |
| **BigQuery** | Independently, as tables | Results analysts will query with SQL | Read and write through the connector |

A few details matter in production. Cloud Storage is an object store: "renaming a directory" means copying and deleting objects, so jobs that commit output by renaming many files can be slower than on HDFS.

Modern Spark committers and partitioned output paths (like `dt=2026-12-25/` above) keep this manageable. Columnar formats such as Parquet or ORC, covered on Day 3, cut both read time and cost.

Table metadata needs a home that outlives clusters too. If jobs use Hive tables, keep the metastore outside the cluster, for example in **Dataproc Metastore**, Google's managed Hive metastore. Then every ephemeral cluster or Serverless batch sees the same table definitions.

For results that end in the warehouse, the **Spark BigQuery connector** reads and writes BigQuery tables directly.


## Dataproc vs Dataflow

Both services process data at scale, in batch and streaming, and both autoscale. The difference is mostly about *which code you bring* and *how much you want to operate*.

| Concern | **Dataproc** | **Dataflow** |
| --- | --- | --- |
| **Programming model** | Spark, Hadoop, Hive, Flink | Apache Beam |
| **Existing code** | Runs Spark and Hadoop jobs with few changes | Needs a Beam rewrite |
| **Operations** | Clusters to size, or Serverless for Spark | Fully managed workers |
| **Streaming** | Spark Structured Streaming | Event-time windows, watermarks, triggers built in |
| **Best fit** | Lift-and-shift, data science with Spark, open-source tools | New pipelines, unified batch and streaming |

A practical way to decide, asking in order; the first match usually settles it:

| Situation | Choose |
| --- | --- |
| **Hadoop tools beyond Spark** | A Dataproc cluster (Hive, HBase, daemons) |
| **Spark jobs, little ops time** | Dataproc Serverless batches |
| **Spark team, steady heavy load** | Dataproc clusters with autoscaling |
| **New batch or streaming pipeline** | Dataflow |
| **Data already in BigQuery** | BigQuery SQL, no cluster at all |

Neither answer is permanent. A common path is to move Spark jobs to Dataproc first, because it's fast and low-risk, and then rewrite the pipelines that change most often in Beam or in BigQuery SQL over time. Team skills count too: a team fluent in Spark will ship faster on Dataproc than on a framework it's learning.

<div class="callout callout-trap" markdown="1">
**Common trap.** Recommending a Beam rewrite when the requirement is to migrate quickly with minimal code changes. "Minimal changes to existing Spark jobs" is the strongest Dataproc signal there is.
</div>

## An end-to-end example

Mercado Austral is a fictional grocery chain with 120 stores in Chile. It runs an on-premises Hadoop cluster: nightly PySpark jobs clean point-of-sale files and compute sales per store and product, and a few Hive tables feed weekly reports. The cluster is old, full most nights and idle most days. The goal is to move to Google Cloud within a quarter, changing as little code as possible.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Store POS files</span>
<span class="arch-box">Historical HDFS data</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Storage Transfer Service</span>
<span class="arch-box">Landing bucket</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Store</p>
<span class="arch-box">Cloud Storage raw and curated</span>
<span class="arch-box">Dataproc Metastore</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Process</p>
<span class="arch-box">Ephemeral clusters</span>
<span class="arch-box">Serverless batches</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">BigQuery tables</span>
<span class="arch-box">Looker Studio reports</span>
</div>
</div>
<figcaption class="diagram-caption">Clusters appear only in the processing stage, and only while jobs run; everything else outlives them.</figcaption>
</figure>

The migration, in the order the team did it:

1. **Move the data.** Historical HDFS data is copied to Cloud Storage in Parquet, partitioned by date. New POS files land in a bucket instead of HDFS.
2. **Move the metadata.** Hive table definitions go to Dataproc Metastore, pointing at the new `gs://` locations.
3. **Change paths, not logic.** The PySpark jobs swap `hdfs://` paths for `gs://` paths and pin a Dataproc image close to the old Spark version.
4. **Go ephemeral.** A workflow template creates a cluster each night, runs clean and aggregate in order, and deletes it. Secondary workers on Spot VMs handle the heavy aggregation step.
5. **Serve from BigQuery.** The last job writes daily sales to BigQuery with the Spark BigQuery connector, and reports move to Looker Studio.

| Concern | Decision | Reason |
| --- | --- | --- |
| **Code changes** | Path changes only | Meets the "minimal changes" goal |
| **Cluster model** | Ephemeral, via workflow template | No idle cost; deleted even on failure |
| **Cheap capacity** | Spot VMs as secondary workers | Lower cost without risking HDFS data |
| **Ad hoc analysis** | Serverless batches and sessions | Analysts never create clusters |
| **Metadata** | Dataproc Metastore | Shared by every cluster and batch |

A month later, the team rewrites the one job that changes every sprint, the promotions logic, as BigQuery SQL in Dataform. The rest keep running on Dataproc unchanged, which was the point.

## How this maps to the PDE exam

Dataproc appears mostly in migration and processing-design scenarios. The questions usually hinge on a few signals: existing Spark or Hadoop code, a requirement to reduce operational effort or cost, or a cluster that sits idle. Knowing the ephemeral pattern, the HDFS-to-Cloud Storage move and where Serverless fits covers most of it.

| Scenario signal | What it points to |
| --- | --- |
| "Migrate Hadoop or Spark jobs with minimal changes" | Dataproc |
| "Cluster is idle most of the day" | Ephemeral clusters, scheduled deletion |
| "Spark jobs, no cluster management" | Dataproc Serverless |
| "Data must survive cluster deletion" | Cloud Storage instead of HDFS |
| "New unified batch and streaming pipeline" | Dataflow |

Product names, image versions and pricing change; check the current Dataproc documentation and exam guide.

## Key takeaways

- Dataproc runs **open-source Spark and Hadoop** on managed clusters.
- Keep primary workers stable; put **Spot VMs in secondary workers** only.
- Prefer **ephemeral clusters** and scheduled deletion.
- **Dataproc Serverless** runs Spark with no cluster to size or manage.
- Keep data in **Cloud Storage**, not HDFS, so clusters are disposable.
- Existing Spark code points to **Dataproc**; new pipelines lean to **Dataflow**.

## Tomorrow

Day 12 covers how data gets onto Google Cloud in the first place: **ingestion and migration services**, including change data capture with Datastream, bulk transfers, the BigQuery Data Transfer Service and planning a database migration.
