---
layout: post
title: "Orchestrating data pipelines: Composer, Workflows, Dataform and Data Fusion"
description: "How to schedule, sequence and recover data pipelines on Google Cloud with Cloud Composer, Workflows and Cloud Scheduler, Dataform and Data Fusion, and how to choose between them."
date: 2026-12-28 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 13
domains: [Ingesting and processing data, Maintaining and automating data workloads]
tags: [gcp, data-engineering, certification]
---

A pipeline is rarely one job. It's a file that has to arrive, a load that waits for it, transformations that depend on each other, a quality check, and someone who needs to know when it all breaks at 3 a.m. Orchestration is the layer that decides what runs, when, in what order, and what happens on failure. Google Cloud offers several tools for it, and they overlap enough to cause real confusion.

This article covers Cloud Composer, Workflows with Cloud Scheduler, Dataform, Data Fusion, and a practical way to choose between them.

<!--more-->

## Cloud Composer

**Cloud Composer** is managed **Apache Airflow**. You write pipelines as Python files called **DAGs** (directed acyclic graphs): each node is a task, each edge a dependency. Composer runs the Airflow scheduler, workers, web server and metadata database for you; you upload DAG files to a Cloud Storage bucket the environment watches.

Airflow's strength is its library of **operators**: prebuilt tasks for BigQuery, Dataflow, Dataproc, Cloud Storage, Dataform and many systems outside Google Cloud. **Sensors** are a special kind of operator that wait for a condition, such as a file landing in a bucket.

```python
# Nightly pipeline, Airflow 2 syntax.
with DAG("meters_nightly",
         schedule="0 2 * * *",
         start_date=datetime(2026, 1, 1),
         catchup=False,
         default_args={"retries": 2}) as dag:
    wait = GCSObjectExistenceSensor(
        task_id="wait_for_file",
        bucket="cumbre-landing",
        object="meters/{{ ds }}/_SUCCESS",
        mode="reschedule")  # frees the worker slot
    load = BigQueryInsertJobOperator(
        task_id="load_raw", configuration=LOAD_CFG)
    wait >> load  # load runs only after the file exists
```

A few Airflow ideas matter in production:

| Concept | What it does | Why you care |
| --- | --- | --- |
| **Logical date** (`{{ ds }}`) | The data interval a run processes | Makes reruns target the right day |
| **Retries** | Re-executes a failed task | Absorbs transient API errors |
| **Catchup and backfill** | Runs past intervals | Reprocesses history after a fix |
| **Deferrable operators** | Wait without holding a worker | Long waits stay cheap |
| **SLAs and callbacks** | Alert on lateness or failure | On-call hears about it first |

Composer environments come in generations (Composer 2 and Composer 3 at the time of writing) with different infrastructure models and pricing. An environment has a baseline cost even when no DAG is running, so check the current docs and pricing before sizing one.

<div class="callout callout-trap" markdown="1">
**Common trap.** Doing heavy data processing inside Airflow tasks, for example pandas on a worker. Airflow should *start and watch* work in BigQuery, Dataflow or Dataproc, not do it. Workers are sized for coordination, not for crunching data.
</div>

## Workflows and Cloud Scheduler

Not every pipeline needs Airflow. **Workflows** is a serverless orchestrator: you describe steps in YAML or JSON, and Google runs them with no environment to provision. You pay per step executed, and nothing while idle (check current pricing).

Workflows calls HTTP endpoints and Google Cloud APIs. **Connectors** wrap APIs such as BigQuery, Dataflow and Cloud Run, and they wait for long-running operations to finish, so you don't write polling loops. It supports variables, conditions, `try`/`retry`/`except` blocks, parallel branches and callbacks.

```yaml
# Refresh a reporting table, then notify.
main:
  steps:
    - init:
        assign:
          - project: ${sys.get_env("GOOGLE_CLOUD_PROJECT_ID")}
    - refresh:
        call: googleapis.bigquery.v2.jobs.insert
        args:
          projectId: ${project}
          body:
            configuration:
              query:
                query: "CALL ops.refresh_daily()"
                useLegacySql: false
    - notify:
        call: http.post
        args:
          url: https://hooks.example.com/data-ready
```

Workflows doesn't run on a schedule by itself. Something has to start an execution:

| Trigger | Starts a workflow when | Typical use |
| --- | --- | --- |
| **Cloud Scheduler** | A cron expression fires | Daily or hourly jobs |
| **Eventarc** | An event happens, such as a new object | File-driven processing |
| **API or client library** | Your code asks | Called from an app or another workflow |

**Cloud Scheduler** is managed cron. A job has a schedule, a time zone and a target: an HTTP endpoint, a Pub/Sub topic or an App Engine route. It authenticates with a service account, so it can call the Workflows API directly:

```bash
# Workflows Executions API for "refresh".
API="https://workflowexecutions.googleapis.com/v1"
WF="projects/$PROJECT/locations/$REGION"
URI="$API/$WF/workflows/refresh/executions"
SA="sched@$PROJECT.iam.gserviceaccount.com"

gcloud scheduler jobs create http refresh-daily \
  --schedule="30 6 * * *" \
  --time-zone="America/Santiago" \
  --http-method=POST --uri="$URI" \
  --oauth-service-account-email="$SA"
```

<div class="callout callout-key" markdown="1">
**Key idea.** Cloud Scheduler decides *when*; Workflows decides *what happens next*. Scheduler alone is enough for one call. Add Workflows once there are several steps, branches or retries.
</div>

## Dataform

**Dataform** orchestrates something narrower: SQL transformations inside BigQuery. You write each table or view as a `.sqlx` file. References between them use `ref()`, and Dataform builds the dependency graph from those references, so you never declare execution order by hand.

```sql
config {
  type: "incremental",
  uniqueKey: ["meter_id", "reading_date"],
  assertions: { nonNull: ["meter_id"] }
}
SELECT meter_id,
       DATE(read_at) AS reading_date,
       SUM(kwh) AS kwh
FROM ${ref("raw_readings")}
${when(incremental(),
  `WHERE DATE(read_at) >
     (SELECT MAX(reading_date) FROM ${self()})`)}
GROUP BY 1, 2
```

This one file declares a table, its dependency, how to update it incrementally and a data quality assertion. Dataform compiles it to plain BigQuery SQL and runs it.

| Feature | What it gives you |
| --- | --- |
| **`ref()` dependencies** | Correct execution order, automatically |
| **Table types** | Table, view, incremental or custom operations |
| **Assertions** | Tests for nulls, uniqueness and custom rules |
| **Git repositories** | Code review, branches and history for SQL |
| **Release and workflow configs** | Compile from a branch and run on a schedule |

Dataform can schedule itself with workflow configurations, which is enough when everything happens in BigQuery. When the SQL has to wait for something outside BigQuery, such as a Dataflow load, Composer or Workflows triggers Dataform runs through its API instead.

<div class="callout callout-tip" markdown="1">
**Exam tip.** A scenario about many dependent SQL transformations in BigQuery that need version control, testing and documentation points to Dataform, not to a pile of scheduled queries.
</div>

## Data Fusion

**Cloud Data Fusion** is a visual pipeline builder based on the open-source CDAP project. You drag sources, transformations and sinks onto a canvas, configure them, and deploy. A large plugin catalog covers databases, SaaS applications, files and Google Cloud services. At run time, Data Fusion executes the pipeline on a **Dataproc** cluster, usually an ephemeral one created for the run.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Design</strong><span>Drag plugins onto the Studio canvas</span></li>
<li class="step-2"><strong>Deploy</strong><span>Publish the pipeline to the instance</span></li>
<li class="step-3"><strong>Run</strong><span>Executes as Spark on a Dataproc cluster</span></li>
<li class="stage--exam"><strong>Monitor</strong><span>Run history, logs and lineage</span></li>
</ol>
<figcaption class="diagram-caption">You never write Spark code, but Spark on Dataproc still does the work.</figcaption>
</figure>

Data Fusion also orchestrates: pipelines run on schedules, and **triggers** start one pipeline when another finishes. **Wrangler** lets analysts explore and clean sample data interactively before turning the steps into a pipeline.

| Data Fusion fits | Data Fusion fits poorly |
| --- | --- |
| Teams that prefer configuring to coding | Teams fluent in SQL or Beam |
| Many sources with ready-made plugins | Low-latency streaming at scale |
| Visual lineage for business users | Small jobs where cluster start-up dominates |

There's an instance cost while the instance exists, separate from the Dataproc clusters it starts. Editions differ in features and price, and they change over time, so check the current docs.

## Choosing an orchestrator

The tools differ in scope more than in quality. Ask what the pipeline touches, how complex the dependencies are, and who will maintain it.

| Tool | Scope | Authoring | Idle cost |
| --- | --- | --- | --- |
| **Cloud Composer** | Many services, complex DAGs | Python | Yes, the environment |
| **Workflows** | Chains of API calls | YAML or JSON | None |
| **Cloud Scheduler** | One call on a cron | Config | None |
| **Dataform** | SQL inside BigQuery | SQLX | None |
| **Data Fusion** | Visual ETL plus scheduling | Canvas | Yes, the instance |

```mermaid
flowchart TD
  A{Only SQL in BigQuery?} -->|Yes| B[Dataform]
  A -->|No| C{Team wants no code?}
  C -->|Yes| D[Data Fusion]
  C -->|No| E{Many tasks, backfills?}
  E -->|Yes| F[Cloud Composer]
  E -->|No| G[Workflows + Scheduler]
```
<p class="diagram-caption">Start from what the pipeline touches; complexity and team skills settle the rest.</p>

These tools also combine. A common pattern is Composer as the top-level scheduler, Dataform for the SQL layer, and Dataflow or Dataproc for heavy processing. Composer then needs only a few tasks that start and watch those services.

<div class="callout callout-trap" markdown="1">
**Common trap.** Running a Composer environment for two daily jobs. If the pipeline is a short chain of calls with no backfills or cross-system dependencies, Workflows plus Cloud Scheduler does it with nothing to run between executions.
</div>

## An end-to-end example

Cumbre Energía is a fictional electricity retailer. Smart meters upload readings as files every night. By 7 a.m., analysts need daily consumption per customer, a fraud score for suspicious meters, and an export of billable usage for the billing system. Separately, operations wants a small table refreshed every hour.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Triggers</p>
<span class="arch-box">Cron at 02:00</span>
<span class="arch-box">Cron every hour</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Orchestrate</p>
<span class="arch-box">Cloud Composer DAG</span>
<span class="arch-box">Cloud Scheduler and Workflows</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Run</p>
<span class="arch-box">Dataflow batch load</span>
<span class="arch-box">Dataform SQL models</span>
<span class="arch-box">BigQuery ML scoring</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">BigQuery curated tables</span>
<span class="arch-box">Billing export in Cloud Storage</span>
</div>
</div>
<figcaption class="diagram-caption">Orchestrators only start and watch the work; the engines in the Run column do it.</figcaption>
</figure>

The nightly DAG in Composer has six tasks:

1. **Wait** for the `_SUCCESS` marker in the landing bucket, using a sensor in reschedule mode.
2. **Load** the files with a Dataflow batch job that validates and deduplicates readings into raw tables.
3. **Transform** by invoking a Dataform workflow that builds incremental daily consumption tables and runs their assertions.
4. **Score** meters with a BigQuery ML model, through a BigQuery job.
5. **Export** billable usage to Cloud Storage for the billing system.
6. **Alert** the on-call channel through a failure callback if any task exhausts its retries.

The hourly refresh is one stored procedure. Running it through Composer would work, but the team uses Cloud Scheduler calling a two-step workflow, so it doesn't depend on the Composer environment's health.

| Need | Choice | Reason |
| --- | --- | --- |
| **Nightly multi-service chain** | Cloud Composer | Sensors, retries, backfills |
| **SQL layer** | Dataform | Tested, versioned SQL |
| **Hourly refresh** | Scheduler and Workflows | Simple, no idle cost |
| **Reruns after a bug fix** | Airflow backfill | Logical dates target past days |

Every task is **idempotent**: rerunning a day overwrites that day's partition instead of appending duplicates. That's what makes retries and backfills safe.

## How this maps to the PDE exam

Orchestration shows up in both the ingestion and the maintenance domains. Scenarios describe dependencies, schedules, failure handling or team skills, and expect the lightest tool that satisfies them.

| Scenario signal | What it points to |
| --- | --- |
| "Complex dependencies across BigQuery, Dataflow and Dataproc" | Cloud Composer |
| "Serverless, chain a few API calls, no infrastructure" | Workflows |
| "Run a job every day at a fixed time" | Cloud Scheduler |
| "Manage dependent SQL transformations with tests" | Dataform |
| "Analysts build pipelines without writing code" | Data Fusion |

Product generations, editions and pricing change; check the current docs and exam guide.

## Key takeaways

- **Composer**: managed Airflow for complex, multi-service DAGs.
- **Workflows** chains API calls; **Cloud Scheduler** adds the cron.
- **Dataform** orchestrates tested SQL inside BigQuery.
- **Data Fusion** builds pipelines visually and runs them on Dataproc.
- Orchestrators **start and watch** work; engines do it.
- Make every task **idempotent** so retries and backfills are safe.

## Tomorrow

Day 14 is a case study: **a streaming pipeline from event to dashboard**, covering requirements, ingestion design, late data, serving and monitoring, and the trade-offs along the way.
