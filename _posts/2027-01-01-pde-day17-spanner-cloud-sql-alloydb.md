---
layout: post
title: "Spanner, Cloud SQL and AlloyDB: relational databases on Google Cloud"
description: "How Cloud SQL, AlloyDB and Spanner work, how each one scales and stays consistent, and a practical way to choose between them for a transactional workload."
date: 2027-01-01 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 17
domains: [Designing data processing systems, Storing data]
tags: [gcp, data-engineering, certification]
---

Most data platforms start in a relational database: orders, payments and accounts live in tables with keys and transactions, and pipelines read from them every day. Google Cloud offers three managed relational services: **Cloud SQL**, **AlloyDB** and **Spanner**. They all speak SQL, but they scale and fail differently; this article explains each one, compares consistency and growth, and ends with a decision guide and a worked example.

<!--more-->

## Cloud SQL

**Cloud SQL** is managed MySQL, PostgreSQL and SQL Server. You pick an engine version and a machine size, and Google handles provisioning, patching, backups, replication and failover. To the application it looks like the database it already knows, which makes Cloud SQL the default home for lift-and-shift migrations and standard web or line-of-business apps.

An instance has **one primary** that accepts all writes. Everything else is built around it:

| Feature | What it gives you | Notes |
| --- | --- | --- |
| **High availability** | Standby in another zone, automatic failover | Synchronous replication, same region |
| **Read replicas** | Extra read capacity | Asynchronous; can lag the primary |
| **Cross-region replica** | Disaster recovery copy | Can be promoted if the region fails |
| **Backups and PITR** | Restore to a point in time | Uses transaction logs |
| **Editions** | Enterprise or Enterprise Plus | Plus adds faster maintenance and caching |

High availability and read replicas solve different problems, and mixing them up is common. The **HA standby** exists only for failover: it doesn't serve reads, and it protects you from a zone outage. **Read replicas** serve reads, but they are asynchronous copies, so a query on a replica may not see a write that just committed on the primary.

Connectivity matters as much as sizing. Production instances usually use **private IP** inside a VPC, and clients connect through the **Cloud SQL Auth Proxy** or the language connectors, which handle TLS and IAM-based authorization without managing IP allowlists.

<div class="callout callout-trap" markdown="1">
**Common trap.** Adding read replicas to fix slow writes. Replicas only add read capacity; every write still goes to the single primary. When the write rate is the bottleneck, the options are a bigger machine, a different design, or a database that scales writes horizontally.
</div>

Cloud SQL scales **vertically**: more vCPUs, more memory, bigger disks. That goes a long way, but there is a ceiling per instance. Storage and machine limits change over time, so check the current quotas page rather than memorizing numbers.

## AlloyDB

**AlloyDB for PostgreSQL** is a PostgreSQL-compatible database that Google rebuilt underneath for demanding workloads. Applications use standard PostgreSQL drivers and extensions; the difference is in the architecture.

AlloyDB **separates compute from storage**. The database nodes handle queries and keep hot data in memory, while a distributed, regional storage layer stores the data and processes the write-ahead log. Because storage is shared, adding a read node doesn't require copying the whole database.

```mermaid
flowchart TD
  P[Primary + HA standby] --> S[(Regional storage)]
  R[Read pool nodes] --> S
  A[Apps: writes] --> P
  B[Apps: reads] --> R
```
<p class="diagram-caption">Inside one AlloyDB cluster, the primary and the read pool both work on the same replicated storage, so adding read nodes copies no data.</p>

Three features set AlloyDB apart from self-managed or Cloud SQL PostgreSQL:

- **Columnar engine.** AlloyDB can keep selected columns in an in-memory columnar format, which speeds up analytical queries (scans, aggregations) on the same operational data.
- **Read pools.** A read pool is a group of read-only nodes behind one endpoint, scaled by changing the node count.
- **AI and vector search.** AlloyDB supports the `pgvector` extension plus Google's own vector indexing, so embeddings can live next to transactional rows. This area evolves quickly; check the docs for current index types.

There is also **AlloyDB Omni**, a downloadable edition that runs the same engine on-premises or on other clouds.

Like Cloud SQL, AlloyDB still has **one primary for writes**. It scales reads out and handles mixed transactional and analytical work better, but it is not a horizontally scalable write engine. Google publishes performance comparisons with standard PostgreSQL; treat vendor benchmarks as a starting point and test with your own workload.

<div class="callout callout-tip" markdown="1">
**Exam tip.** When a scenario says "PostgreSQL", "high performance" and "analytics on live transactional data without a separate pipeline", AlloyDB is usually the intended answer over Cloud SQL.
</div>

## Spanner

**Spanner** is a relational database that scales horizontally. It has schemas, SQL, secondary indexes and ACID transactions, and it spreads data and load across many servers and, if you choose, across regions, while keeping strong consistency.

Spanner divides each table into **splits**, contiguous ranges of rows ordered by primary key, and moves splits between servers as load changes. Each split is replicated using a consensus protocol, and Google's **TrueTime** clock system lets Spanner assign commit timestamps that respect real time. The result is *external consistency*: if transaction A commits before B starts, every reader sees A before B, in any region.

You size Spanner by **compute capacity**, in nodes or smaller processing units, and pick an instance configuration:

| Configuration | Replicas | Typical use |
| --- | --- | --- |
| **Regional** | Several zones in one region | Most apps; lowest write latency |
| **Dual-region** | Two regions in one country | Data residency plus regional failover |
| **Multi-region** | Several regions, one continent or more | Global users, highest availability |

Multi-region setups pay for their resilience with higher write latency, because a commit needs agreement from replicas in more than one region. Spanner also offers editions with different feature sets, and its SLA figures depend on the configuration; check the current pricing and SLA pages.

Schema design follows rules familiar from Bigtable. The **primary key decides data placement**, so monotonically increasing keys (timestamps, sequences) send all inserts to one split. Use UUIDv4 keys, bit-reversed sequences, or a well-distributed leading column. Related tables can be **interleaved** so child rows are stored with their parent:

```sql
-- Orders stored physically next to their customer
CREATE TABLE Customers (
  -- UUIDv4 key spreads writes across splits
  CustomerId STRING(36) NOT NULL,
  Name       STRING(MAX)
) PRIMARY KEY (CustomerId);

CREATE TABLE Orders (
  CustomerId STRING(36) NOT NULL,
  OrderId    STRING(36) NOT NULL,
  Total      NUMERIC
) PRIMARY KEY (CustomerId, OrderId),
  INTERLEAVE IN PARENT Customers ON DELETE CASCADE;
```

Spanner supports two SQL dialects, **GoogleSQL** and **PostgreSQL**, chosen per database. It also has **change streams**, which publish row changes for pipelines such as Dataflow, and **Data Boost** for analytical reads on separate compute.

<div class="callout callout-key" markdown="1">
**Key idea.** Spanner isn't "a bigger Cloud SQL". It trades some single-row latency and PostgreSQL or MySQL compatibility for writes that scale out and strong consistency across regions. Choose it for those two properties, not for size alone.
</div>

## Consistency and scaling

The three services make different promises about what a reader sees and how the system grows. This is where most design decisions, and most exam scenarios, are decided.

| Service | Write scaling | Read scaling | Consistency of reads |
| --- | --- | --- | --- |
| **Cloud SQL** | Vertical, one primary | Async read replicas | Strong on primary; replicas lag |
| **AlloyDB** | Vertical, one primary | Read pools on shared storage | Strong on primary; read pools lag slightly |
| **Spanner** | Horizontal, add compute | Horizontal, add compute | Strong by default; stale reads optional |

Two kinds of replication appear in that table, and they behave differently:

- **Synchronous** replication (Cloud SQL HA, AlloyDB storage, Spanner consensus) waits for a copy to confirm before the commit returns. It protects committed data from a failure, at some cost in write latency.
- **Asynchronous** replication (read replicas, read pools) copies changes after the commit. Reads scale cheaply, but a replica can return slightly old data.

Spanner makes the trade-off explicit per read. A **strong read** always sees the latest committed data. A **stale read**, at a fixed timestamp or a bounded staleness such as "up to 10 seconds old", can be served by the nearest replica without coordination, which lowers latency in multi-region setups.

```mermaid
flowchart TD
  A[Write] --> B{Service}
  B -->|Single-primary| C[Primary commits]
  C -->|async| D[Read replicas]
  B -->|Spanner| E[Replica consensus]
  E --> F[Strong reads anywhere]
```
<p class="diagram-caption">Single-primary systems copy writes out after commit; Spanner agrees on each write before it returns, so any replica can serve a strong read.</p>

Downtime during maintenance is another dimension. Cloud SQL and AlloyDB schedule maintenance windows, with short interruptions that Google has been reducing (Cloud SQL Enterprise Plus targets near-zero downtime). Spanner applies maintenance without a planned outage. Check current behavior in each service's maintenance docs.

## Choosing between them

Start from the workload, not the product. Four questions settle most cases:

1. **Does the app need MySQL or SQL Server compatibility?** Then Cloud SQL.
2. **Does one primary handle the peak write rate, now and in the foreseeable future?** If not, Spanner.
3. **Do users or regulations require writes in several regions with one consistent view?** Then Spanner.
4. **Is it PostgreSQL with heavy load or analytics on live data?** Then AlloyDB; otherwise Cloud SQL is simpler and usually cheaper.

| Service | Choose it when | Avoid it when |
| --- | --- | --- |
| **Cloud SQL** | Standard app, migration, tight budget | Writes outgrow one machine |
| **AlloyDB** | Demanding PostgreSQL, mixed OLTP and analytics | You need MySQL or SQL Server |
| **Spanner** | Horizontal writes, global consistency, 24/7 uptime | App relies on engine-specific features |

Cost shapes the answer too. Small Spanner instances have become much cheaper than they once were, so Spanner is no longer reserved for huge deployments. It still requires schema and key design work, and migrating an existing MySQL or PostgreSQL app may need code changes. Google provides migration tooling for moving into Spanner; check the current options in the docs.

<div class="callout callout-tip" markdown="1">
**Exam tip.** Read the scenario for the word that rules options out: "global", "horizontally scalable" and "strong consistency across regions" point to Spanner; "minimal changes" to an existing MySQL or SQL Server app points to Cloud SQL.
</div>

## An end-to-end example

**Cuota Fácil** is a fictional payments startup in Santiago. It processes card installments for online stores in Chile and plans to expand to Colombia and Mexico within two years. It has three relational workloads, and the team gives each one a different home.

| Workload | Need | Choice |
| --- | --- | --- |
| **Payment ledger** | Strong consistency, writes growing fast, multi-country | Spanner, regional to start |
| **Merchant back office** | Existing PostgreSQL app, reports on live data | AlloyDB with a read pool |
| **Internal support tool** | Small vendor app that requires MySQL | Cloud SQL for MySQL, HA |
| **Analytics** | History, ad hoc SQL | BigQuery |

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Apps</p>
<span class="arch-box">Checkout API</span>
<span class="arch-box">Merchant portal</span>
<span class="arch-box">Support tool</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Operational</p>
<span class="arch-box">Spanner ledger</span>
<span class="arch-box">AlloyDB back office</span>
<span class="arch-box">Cloud SQL MySQL</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Replicate</p>
<span class="arch-box">Spanner change streams</span>
<span class="arch-box">Datastream</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Analyze</p>
<span class="arch-box">BigQuery</span>
</div>
</div>
<figcaption class="diagram-caption">Each app writes to the database that fits it; changes flow into BigQuery so reporting never loads the ledger.</figcaption>
</figure>

1. **Ledger on Spanner.** Every installment is a transaction that debits one account and credits another. The primary key uses UUIDv4 so inserts spread evenly. The team starts with a small regional instance close to its users and enables autoscaling of compute capacity.
2. **Growth path.** When Colombia and Mexico launch, the ledger needs one consistent view across countries. The plan is to move to a multi-region configuration, accepting higher commit latency in exchange for regional failover. Moving an instance to a new configuration is supported but has conditions, so the team checks the current docs before committing to a date.
3. **Back office on AlloyDB.** The merchant portal is an existing PostgreSQL app with heavy reporting screens. AlloyDB runs it unchanged; the columnar engine accelerates the monthly settlement reports, and a read pool takes the portal's read traffic.
4. **Support tool on Cloud SQL.** A purchased app that only supports MySQL runs on a Cloud SQL HA instance with private IP, reached through the Auth Proxy.
5. **Analytics.** Spanner change streams feed a Dataflow job that writes ledger events to BigQuery. Datastream replicates the AlloyDB and Cloud SQL tables. No analyst query ever touches an operational database.

Three databases sounds like a lot for a startup. The team accepts it because each choice removes a risk: the ledger can grow across countries, the portal keeps its PostgreSQL code, and the vendor app stays supported.

## How this maps to the PDE exam

Relational choices appear in the *Storing data* and *Designing data processing systems* domains. Questions usually describe a workload's scale, consistency and compatibility needs and expect you to pick the service, or to fix a design that uses the wrong one.

| Scenario clue | What it points to |
| --- | --- |
| **Lift-and-shift MySQL or SQL Server** | Cloud SQL |
| **Zone failure must not stop the app** | Cloud SQL or AlloyDB HA |
| **Replica returns outdated rows** | Async replication lag; read from primary |
| **PostgreSQL plus analytics on live data** | AlloyDB, columnar engine |
| **Global writes, strong consistency** | Spanner multi-region |

Exam domain names and weights can change, so check the official exam guide before you study.

## Key takeaways

- **Cloud SQL**: managed MySQL, PostgreSQL, SQL Server; one primary.
- **AlloyDB**: fast PostgreSQL, shared storage, columnar engine.
- **Spanner**: horizontal writes, strong consistency across regions.
- **HA standbys** protect against failure; **read replicas** add read capacity.
- Asynchronous replicas can **lag**; Spanner strong reads never do.
- Choose by **compatibility, write scale and geography**, in that order.

## Tomorrow

Day 18 returns to analytics with **data modeling in BigQuery**: denormalization, nested and repeated fields, star schemas, materialized views and BI Engine.
