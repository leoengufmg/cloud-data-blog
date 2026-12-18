---
layout: post
title: "Cloud Storage as the foundation of a data lake"
description: "How buckets, locations, storage classes, lifecycle and retention rules, access control and file formats turn Cloud Storage into a data lake that is cheap, safe and fast to query."
date: 2026-12-18 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 3
domains: [Designing data processing systems, Storing the data]
tags: [gcp, data-engineering, certification]
---

Almost every data platform on Google Cloud has Cloud Storage underneath it: raw files land there, Spark and Beam jobs read from it, and BigQuery loads from it or queries it in place. The choices you make about locations, storage classes, retention and formats decide what the lake costs, how safe it is and how fast it can be queried. This article goes through those choices one by one and ends with a complete lake layout.

<!--more-->

## Buckets and locations

Cloud Storage keeps **objects** (files plus metadata) inside **buckets**. A bucket belongs to one project, and its name is globally unique across all of Google Cloud, so names such as `raw` or `data` are long gone. Use a convention that includes the company, the zone of the lake and the environment, such as `acme-lake-raw-prod`.

Inside a bucket the namespace is flat. A name like `sales/2026/12/18/orders.parquet` is a single object name; the slashes only look like folders in the console. That matters for tools that "rename a directory", which on a flat namespace means copying and deleting every object.

Buckets created with **hierarchical namespace** enabled have real folders with atomic renames, which suits Spark and Hadoop workloads; it has to be chosen at creation, so check the current docs for its requirements.

Objects are immutable. You can replace an object or delete it, but not append to it or edit it in place. Pipelines therefore write new files rather than updating old ones, which happens to be exactly what a lake wants.

Every bucket has a **location**, and it's chosen at creation. Treat it as permanent: moving a bucket has traditionally meant copying everything to a new bucket. Google has added a bucket relocation feature, but check the docs for its current status before planning around it.

| Location type | Example | Good for | Trade-off |
| --- | --- | --- | --- |
| **Region** | `southamerica-west1` | Data processed in one region; residency rules | No protection from a regional outage |
| **Dual-region** | Two regions you pick, or a predefined pair | Critical data that must survive a region loss | Higher storage cost; replication is asynchronous |
| **Multi-region** | `US`, `EU`, `ASIA` | Content served widely; broad geographic redundancy | Least control over exactly where data sits |

For a data lake the main rule is **co-location**: put the bucket in the same location as the BigQuery datasets and Dataflow or Dataproc jobs that use it. Reading across regions adds latency and network charges, and BigQuery can only load from or query buckets in compatible locations.

<div class="callout callout-tip" markdown="1">
**Exam tip.** When a scenario asks for a bucket that survives a regional outage with a **recovery point measured in minutes**, think dual-region with **turbo replication**, which has a 15-minute RPO target. Default dual-region replication is asynchronous and slower.
</div>

## Storage classes

A **storage class** sets the price of storing data against the price of reading it. All classes have the same API, the same durability design and millisecond first-byte latency. Archive data is not "on tape"; you can read it immediately, you just pay more to do so.

| Class | Min. duration | Retrieval fee | Typical lake use |
| --- | --- | --- | --- |
| **Standard** | None | None | Landing zone, curated data, anything read often |
| **Nearline** | 30 days | Yes | Data read about once a month or less |
| **Coldline** | 90 days | Yes, higher | Data read a few times a year |
| **Archive** | 365 days | Yes, highest | Compliance copies, raw history kept "just in case" |

The **minimum storage duration** is the part people forget. Delete or move a Coldline object after 30 days and you're still charged for 90. So colder classes only save money when the data truly sits still. Prices vary by location and change over time; use the official pricing page and calculator rather than remembered numbers.

The class is set per object. A bucket has a **default storage class** that new objects receive, and objects can be moved to other classes later, by a rewrite or by lifecycle rules.

When access patterns are hard to predict, **Autoclass** moves each object between classes based on how it's actually used: objects that aren't read drift toward colder classes, and an object that's read again returns to Standard. Autoclass charges a small per-object management fee instead of retrieval fees and early deletion charges, so it fits buckets with many large objects better than buckets full of tiny files.

<div class="callout callout-trap" markdown="1">
**Common trap.** Putting a dataset that a daily job scans into Nearline or Coldline "to save money". Every read pays a retrieval fee, and the bill ends up higher than Standard. Cold classes are for data that is rarely read, not data that is rarely written.
</div>

## Lifecycle and retention policies

A lake grows forever unless something prunes it. **Object Lifecycle Management** does that: rules on a bucket that act on objects when conditions match. The actions are deleting an object, changing its storage class, and aborting incomplete multipart uploads. Conditions include age, storage class, name prefix or suffix, whether a version is current, and a custom time you set on the object.

A typical tiering path for raw files looks like this:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Standard</strong><span>Days 0 to 30: reprocessing and debugging</span></li>
<li class="step-2"><strong>Nearline</strong><span>Days 30 to 90: occasional backfills</span></li>
<li class="step-3"><strong>Archive</strong><span>Day 90 onward: kept for audits only</span></li>
<li class="stage--exam"><strong>Delete</strong><span>After the legal retention period ends</span></li>
</ol>
<figcaption class="diagram-caption">Each step is one lifecycle rule keyed on object age.</figcaption>
</figure>

The same path as a lifecycle configuration for a bucket that holds only raw files, applied with `gcloud storage buckets update --lifecycle-file`. The delete age of 2557 days is seven years:

```json
{"rule": [
 {"action": {
   "type": "SetStorageClass",
   "storageClass": "NEARLINE"},
  "condition": {"age": 30}},
 {"action": {
   "type": "SetStorageClass",
   "storageClass": "ARCHIVE"},
  "condition": {"age": 90}},
 {"action": {"type": "Delete"},
  "condition": {"age": 2557}},
 {"action": {
   "type":
     "AbortIncompleteMultipartUpload"},
  "condition": {"age": 7}}
]}
```

Lifecycle rules are asynchronous; changes can take up to a day to apply, so don't use them for anything that needs exact timing.

Lifecycle deletes data. Several other features stop data from being deleted, and they answer different questions:

| Feature | What it protects against | Key behavior |
| --- | --- | --- |
| **Soft delete** | Accidental or malicious deletes | Deleted objects are restorable for a set window; on by default |
| **Object Versioning** | Overwrites and deletes | Keeps noncurrent versions; prune them with lifecycle rules |
| **Retention policy** | Deletion before a minimum age | Bucket-wide; lockable, then permanent |
| **Object holds** | Deletion while a case is open | Temporary or event-based, set per object |

A **locked retention policy** is the strongest of these: once locked, nobody, including project owners, can delete objects younger than the period, and the bucket can't be deleted while it holds such objects. That's what write-once, read-many requirements for regulated records call for. Locking is irreversible, so test the period on a non-locked bucket first.

<div class="callout callout-key" markdown="1">
**Key idea.** Lifecycle rules and retention policies work together. Retention says "not before", lifecycle says "after". A lifecycle delete on an object still under retention simply doesn't happen until the period has passed.
</div>

## Access control

Cloud Storage offers two ways to grant access: **IAM** (on the project, the bucket or a managed folder) and legacy **ACLs** on individual objects. For a data lake, turn on **uniform bucket-level access**. It disables ACLs so IAM alone decides who can read what, which makes access auditable in one place. It's the default in many setups and is required by newer features such as managed folders and hierarchical namespace.

The predefined roles map cleanly onto lake personas:

| Role | Grants | Typical holder |
| --- | --- | --- |
| **Storage Object Viewer** | List and read objects | Analysts, BigQuery or Spark readers of curated data |
| **Storage Object Creator** | Create objects, but not read or overwrite | A partner or source system dropping files |
| **Storage Object User** | Read, create, overwrite and delete objects | A pipeline that owns a zone of the lake |
| **Storage Object Admin** | Full control of objects, including their IAM | The team that owns the bucket |
| **Storage Admin** | Full control of buckets and objects | Platform administrators only |

Object Creator deserves attention: a source system with only that role can deliver files but can't read what other sources sent, or delete what it already uploaded.

Grants at the bucket level cover every object in it. When different teams need different prefixes of the same bucket, use **managed folders**, which can hold their own IAM policies, or split the data into separate buckets. Splitting by zone and sensitivity is usually the cleaner answer.

A few more controls round this out:

- **Public access prevention** blocks any grant to `allUsers` or `allAuthenticatedUsers`. Enforce it with the organization policy so no one can make a lake bucket public by mistake.
- **Signed URLs** give time-limited access to one object without an IAM grant, useful for sharing a single export with an outside party.
- **Encryption** is on by default with Google-managed keys; customer-managed keys in Cloud KMS are covered on Day 23, along with VPC Service Controls.

```bash
# Ingestion pipeline owns raw zone
SA="sa-ingest@lake-prod.iam"
SA="$SA.gserviceaccount.com"
gcloud storage buckets \
  add-iam-policy-binding \
  gs://acme-lake-raw-prod \
  --member="serviceAccount:$SA" \
  --role="roles/storage.objectUser"
```

<div class="callout callout-trap" markdown="1">
**Common trap.** Granting Storage Admin to a pipeline because Object User "didn't work". Usually the job also needed to list or create buckets, or read bucket metadata. Find the specific missing permission instead; Storage Admin lets a compromised job delete the whole bucket.
</div>

## File formats for analytics

The format of the files decides how fast and how cheaply engines can read them. The main options split into row-oriented and columnar:

| Format | Layout | Schema | Best for |
| --- | --- | --- | --- |
| **CSV** | Row, text | None | Exchange with outside systems; avoid inside the lake |
| **JSON (newline-delimited)** | Row, text | None, self-describing keys | Semi-structured events, API dumps |
| **Avro** | Row, binary | Embedded | Loading into BigQuery; streaming and record-at-a-time writes |
| **Parquet** | Columnar, binary | Embedded | Analytics in place: BigQuery external tables, Spark |
| **ORC** | Columnar, binary | Embedded | Hive-centric workloads; similar strengths to Parquet |

**Columnar formats** store each column together, so a query that needs three columns out of fifty reads only those three. They also compress well and keep min and max statistics that let engines skip whole blocks. That's why the curated zone of a lake is usually Parquet.

**Avro** is the usual choice for moving data *into* BigQuery: its blocks can be read in parallel even when compressed, and the schema travels with the data, so types aren't guessed. CSV and JSON are the slowest and most fragile: types are inferred, quoting breaks, and a single gzip-compressed text file can't be split, so BigQuery reads it on one worker.

How files are laid out matters as much as their format:

- **Hive-style partition folders**, such as `sales/dt=2026-12-18/part-0001.parquet`, let BigQuery external tables and Spark skip folders that a query's filter excludes.
- **File size**: aim for files of roughly a hundred megabytes up to a few gigabytes. Millions of tiny files slow every engine down and add per-operation costs.
- **Open table formats**: Apache Iceberg adds transactions, schema evolution and time travel on top of Parquet files. BigQuery works with Iceberg through BigLake, covered on Day 19.

## An end-to-end example

Picture Altiplano Solar, an operator of solar parks in northern Chile. Every park uploads inverter telemetry each hour as gzipped CSV, the ERP exports a nightly JSON file, and the energy regulator requires meter readings to be kept unchanged for seven years. Analysts want dashboards in BigQuery and data scientists want to train models in Spark. Here's a lake that serves both:

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Park telemetry, hourly CSV</span>
<span class="arch-box">ERP export, nightly JSON</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Raw zone</p>
<span class="arch-box">Bucket: lake-raw</span>
<span class="arch-box">Files kept as delivered</span>
<span class="arch-box">Lifecycle to Archive</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Curated zone</p>
<span class="arch-box">Bucket: lake-curated</span>
<span class="arch-box">Parquet, partitioned by day</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Compliance</p>
<span class="arch-box">Bucket: meter-records</span>
<span class="arch-box">Locked 7-year retention</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Consumers</p>
<span class="arch-box">BigQuery tables</span>
<span class="arch-box">Spark on Dataproc</span>
</div>
</div>
<figcaption class="diagram-caption">Each bucket has one job, so each gets its own class, rules and access.</figcaption>
</figure>

1. **Location.** All buckets are regional in `southamerica-west1`, next to the BigQuery datasets and Dataproc clusters. That keeps data in Chile and avoids cross-region reads.
2. **Raw zone.** Parks write with Storage Object Creator only, under `telemetry/park=<id>/dt=<date>/`. Files stay exactly as delivered so any bug can be fixed by reprocessing. Lifecycle moves them to Nearline at 30 days and Archive at 90; soft delete guards against accidents.
3. **Curated zone.** A Dataflow job converts each hour's CSV to Parquet with proper types and writes one file per park per day. Analysts query it through BigQuery tables; data scientists read the same files from Spark. Both have Storage Object Viewer here and nothing on the raw zone.
4. **Compliance copy.** Meter readings are also written to a separate bucket with a seven-year retention policy, locked after a month of testing. Its lifecycle rule deletes objects once they pass that age, and the class is Archive from day one because it's read only for audits.
5. **Guardrails.** Uniform bucket-level access and public access prevention on every bucket, labels for `team` and `zone`, and a budget alert on the project from Day 2.

The result is a lake where each bucket's settings follow directly from what its data is for, with no exceptions to remember.

## How this maps to the PDE exam

Cloud Storage appears all over the exam, usually as the supporting actor: the landing zone for a migration, the source for a BigQuery load, the archive with a compliance requirement, or the shared storage that replaces HDFS for Dataproc. Scenarios test whether you match the storage class to the access frequency, the location type to the availability need, and the protection feature to the risk.

| Scenario signal | What it points to |
| --- | --- |
| "Read about once a year, kept for years" | Archive class, lifecycle rules to move and delete |
| "Must not be deleted or changed for N years" | Retention policy, locked |
| "Recover from accidental deletes" | Soft delete or Object Versioning |
| "Survive a regional outage, low RPO" | Dual-region with turbo replication |
| "Unpredictable access, minimal management" | Autoclass |

Check the official exam guide for current wording, and the Cloud Storage docs for current prices and feature status.

## Key takeaways

- Pick the bucket **location** once, next to the services that read it.
- Match **storage class** to read frequency; respect minimum durations.
- **Lifecycle** prunes data; **locked retention** guarantees it stays.
- Use **uniform bucket-level access** and narrow predefined roles.
- Keep curated data as **partitioned Parquet**; load BigQuery from Avro.

## Tomorrow

Day 4 steps back to **data processing patterns**: batch versus streaming, ETL versus ELT, OLTP versus OLAP, and why idempotency decides whether you can safely reprocess data.
