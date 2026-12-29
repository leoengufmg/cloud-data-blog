---
layout: post
title: "Case study: a streaming pipeline from event to dashboard"
description: "A fictional grocery delivery app builds a live operations dashboard: Pub/Sub fan-out, a Dataflow pipeline that handles late and duplicate events, BigQuery serving, monitoring and the trade-offs."
date: 2026-12-29 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 14
domains: [Designing data processing systems, Ingesting and processing data, Preparing and using data for analysis, Maintaining and automating data workloads]
tags: [gcp, data-engineering, certification]
---

The second week of this series covered how data moves: Pub/Sub for events, Dataflow for batch and streaming, Dataproc, the migration services and the orchestrators that tie them together. Today we use them in one design. A fictional company needs a dashboard that shows what is happening *right now*, and the numbers on it also have to be right the next morning.

Streaming designs fail in quiet ways: a phone that reconnects two hours late, a retry that counts an order twice, a pipeline that falls behind while the dashboard still looks fine. This case study shows where each of those problems is handled.

<!--more-->

## Requirements

**Mercadito Sur** is a fictional grocery delivery app operating in Santiago and Valparaíso. Customers order in the app, a partner store picks the items, and a courier delivers them. The operations team runs a control room, and today it watches a report that refreshes every hour. By the time it shows a zone with a backlog of unassigned orders, customers have already cancelled.

The team writes down what the new platform must do, and what each requirement means for the design, the same habit as Day 7:

| Requirement | Detail | Design consequence |
| --- | --- | --- |
| **Live ops dashboard** | Per zone, < 2 min old | Streaming, not nightly batch |
| **Offline couriers** | Hours-late events | Event time, watermarks, allowed lateness |
| **No double counting** | Apps retry on bad signal | Deduplicate on an event ID |
| **Exact daily totals** | Finance close | A batch path that recomputes from raw |
| **Replay after a bug** | Recent days | Keep every raw event |
| **Small team** | Three data engineers | Managed, autoscaling services only |

The requirements also say what the platform *doesn't* need. Nobody asked for per-order lookups in milliseconds, so there is no serving database beside BigQuery. And the dashboard is for people, not machines, so "under two minutes" is the bar, not "under one second".

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Customer app</span>
<span class="arch-box">Courier app</span>
<span class="arch-box">Store tablets</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Event gateway (Cloud Run)</span>
<span class="arch-box">Pub/Sub topic</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Process</p>
<span class="arch-box">Dataflow streaming job</span>
<span class="arch-box">Dead-letter topic</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Store</p>
<span class="arch-box">BigQuery raw events</span>
<span class="arch-box">BigQuery zone metrics</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">Looker Studio ops wall</span>
<span class="arch-box">Nightly finance tables</span>
</div>
</div>
<figcaption class="diagram-caption">One topic feeds two paths: a fast one for the control room and a complete one for finance.</figcaption>
</figure>

Everything runs in `southamerica-west1` (Santiago), in a `mercadito-stream-prod` project with a matching dev project (Day 2).

<div class="callout callout-key" markdown="1">
**Key idea.** A streaming requirement usually hides two: a *fast* answer and a *correct* answer. Name both up front, because they often end up on different paths.
</div>

## Ingestion design

The apps don't publish to Pub/Sub directly. They send events to a small **event gateway** on Cloud Run, which checks the app's token, stamps a server receive time and publishes to one topic, `ops-events`. Keeping Pub/Sub credentials off millions of phones is reason enough, and the gateway gives the team one place to reject malformed payloads early.

Every event follows one envelope, whatever its type:

```json
{
  "event_id": "c7d1e0a2-6b1f-4f7e-9a51-2f0c3e8d9b14",
  "event_type": "order_delivered",
  "event_ts": "2026-12-29T13:42:07.120Z",
  "zone": "stgo-providencia",
  "order_id": "ord-884210",
  "courier_id": "cr-1931",
  "payload": {"minutes_late": 6}
}
```

Three fields carry the design. `event_id` is generated once on the device, so a retry sends the same ID again. `event_ts` is the device's clock at the moment it happened, the event time Day 10 insisted on. The gateway copies both into Pub/Sub message **attributes**, so the pipeline can use them without parsing the body first.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Device</strong><span>Creates event_id and event_ts, buffers offline</span></li>
<li class="step-2"><strong>Gateway</strong><span>Authenticates, validates, sets attributes</span></li>
<li class="step-3"><strong>Topic</strong><span>ops-events, one per domain, not per app</span></li>
<li class="step-3"><strong>Subscriptions</strong><span>One per consumer, each with its own copy</span></li>
</ol>
<figcaption class="diagram-caption">The IDs are created at the very first step, so every later retry carries them along.</figcaption>
</figure>

The topic has two subscriptions, and this fan-out is what Day 8's model makes cheap:

| Subscription | Type | Consumer | Purpose |
| --- | --- | --- | --- |
| **ops-events-raw** | BigQuery subscription | BigQuery `raw.events` | Every event, as received |
| **ops-events-dataflow** | Pull | Dataflow job | Live per-zone metrics |

The **BigQuery subscription** writes each message straight into a table, with no pipeline code to run. The subscription also writes Pub/Sub metadata such as the publish time, the raw table is partitioned on it, and it keeps duplicates and late arrivals exactly as they came. It's the record finance rebuilds from and the source for any replay.

Pub/Sub's own retention is the second safety net. The topic has message retention turned on, so it keeps messages for days even after they're acknowledged. After a pipeline bug, the team can **seek** the Dataflow subscription back to a timestamp and reprocess. Retention limits change, so check the current values in the Pub/Sub docs.

<div class="callout callout-trap" markdown="1">
**Common trap.** Relying on the Pub/Sub publish time as the event time. A courier who was offline for an hour publishes all their events at once, and every one of them lands in the wrong minute. Send the real event time from the device.
</div>

## Processing and late data

The Dataflow job turns events into one row per zone per minute: orders placed, orders delivered, average minutes late and couriers active. It's written in Apache Beam's Python SDK and runs with Streaming Engine and autoscaling (Day 9).

**Duplicates** are handled at the source. Dataflow's Pub/Sub reader removes redeliveries of the same message, but a phone that retries publishes a *new* message with a new message ID. Pointing the reader at the `event_id` attribute makes it deduplicate on the application's ID instead, within a limited time window documented by Dataflow:

```python
events = (p
  | "Read" >> beam.io.ReadFromPubSub(
      subscription=SUB,
      id_label="event_id",          # app-level dedup
      timestamp_attribute="event_ts", # event time
      with_attributes=True)
  | "Parse" >> beam.ParDo(ParseEvent()).with_outputs(
      "invalid", main="valid"))
```

Messages that fail parsing go to the `invalid` output and on to a **dead-letter topic** with the error attached, rather than crashing the job or vanishing.

**Late data** is the harder part. Most events arrive within seconds, but a courier in a parking garage may reconnect an hour later. The windowing makes the trade-off explicit:

```python
from apache_beam.transforms import trigger as t

per_zone = (valid
  | "Window" >> beam.WindowInto(
      beam.window.FixedWindows(60),
      trigger=t.AfterWatermark(
          early=t.AfterProcessingTime(15),
          late=t.AfterProcessingTime(60)),
      accumulation_mode=t.AccumulationMode.ACCUMULATING,
      allowed_lateness=3 * 60 * 60)   # 3 hours
  | "Metrics" >> beam.CombinePerKey(ZoneMetrics()))
```

Read it as a timeline for each one-minute window. **Early firings** every 15 seconds give the control room a provisional number before the minute is complete. The **on-time firing** comes when the watermark passes the end of the window.

**Late firings** update the same window as stragglers arrive, at most once a minute, for three hours. **Accumulating** mode means each firing carries the full total so far, so the latest row is always the answer.

```mermaid
flowchart TD
  A[Event arrives] --> B{Window still open?}
  B -->|Before watermark| C[Early or on-time result]
  B -->|Within 3 hours late| D[Late update to window]
  B -->|Older than 3 hours| E[Dropped from live path]
  E --> F[Still in raw table]
```
<p class="diagram-caption">Nothing is lost: events too late for the live path are still counted by the nightly rebuild.</p>

Three hours was a deliberate choice. Each open window holds state in Dataflow, so longer lateness costs memory and money, and after three hours the control room no longer cares about that minute. Finance does, which is why the raw table matters.

<div class="callout callout-tip" markdown="1">
**Exam tip.** When a scenario says data "may arrive hours late" and results must still be correct, look for event-time windows with allowed lateness and late triggers, not processing-time windows and not a larger machine type.
</div>

## Serving and monitoring

The job writes each firing to `metrics.zone_minute` through the **BigQuery Storage Write API** in exactly-once mode (Day 10). Every row carries the window start, the zone, the metrics and a `computed_at` timestamp, so later firings add rows instead of rewriting old ones. The table is partitioned by window date and clustered by zone. A view keeps only the newest firing of each window:

```sql
CREATE OR REPLACE VIEW metrics.zone_minute_latest AS
SELECT * EXCEPT (rn)
FROM (
  SELECT *, ROW_NUMBER() OVER (
    PARTITION BY zone, window_start
    ORDER BY computed_at DESC) AS rn
  FROM metrics.zone_minute
  -- the wall shows the last 6 hours only
  WHERE window_start >= TIMESTAMP_SUB(
    CURRENT_TIMESTAMP(), INTERVAL 6 HOUR))
WHERE rn = 1;
```

The **ops wall** is a Looker Studio report on that view, with the data freshness and auto-refresh settings at their shortest practical interval; check the Looker Studio docs for the current minimums. Because each refresh scans only six hours of a small, clustered table, frequent refreshes stay cheap. If the wall grows to many viewers and charts, **BI Engine** can cache the hot data in memory.

**Finance** never reads the streaming table. A nightly Dataform run (Day 13) rebuilds `finance.daily_orders` from `raw.events`, deduplicating on `event_id` with all of the previous day's events, including those that arrived after the three-hour cutoff. The live numbers and the finance numbers can differ slightly during the day, and the team documents that on the wall itself.

A streaming pipeline that silently falls behind is worse than one that crashes, so monitoring targets *freshness*, not only errors:

| Signal | Source | Alert when |
| --- | --- | --- |
| **Oldest unacked message age** | Pub/Sub subscription | Over 5 minutes |
| **Data freshness and system lag** | Dataflow job metrics | Over 3 minutes |
| **Dead-letter messages** | Dead-letter subscription | Any in 15 minutes |
| **Newest row on the wall** | Scheduled query on the view | Older than 5 minutes |
| **Job state** | Dataflow job | Failed or cancelled |

Alerts go to the on-call engineer through Cloud Monitoring. The last check is end to end on purpose: it catches problems that every component's own metrics miss, such as a gateway that stopped publishing.

<div class="callout callout-trap" markdown="1">
**Common trap.** Alerting only on job failures. A streaming job can run "successfully" for hours while its backlog grows and the dashboard shows stale numbers. Alert on lag and freshness.
</div>

## Trade-offs

Every choice above had a reasonable alternative. Writing them down is what lets the team revisit a decision when a requirement changes.

| Decision | Chosen | Alternative | When the alternative wins |
| --- | --- | --- | --- |
| **Live processing** | Dataflow | Scheduled queries on the raw table | Freshness of 10+ minutes is enough |
| **Raw capture** | BigQuery subscription | Writing raw from Dataflow | Raw rows need enrichment first |
| **Write semantics** | Exactly-once Storage Write | At-least-once mode | Lower cost, duplicates tolerated |
| **Allowed lateness** | 3 hours | Longer or none | Live path must be complete, or cheaper |
| **Serving store** | BigQuery and a view | Bigtable | Apps need per-key reads in milliseconds |

Two of these deserve a closer look.

**Dataflow versus SQL only.** If the control room could live with numbers five or ten minutes old, the raw table plus a scheduled query or a Dataform job every few minutes would do the job with no streaming code at all. Dataflow earns its place here because of the early firings, the late-data handling and the sub-two-minute target.

BigQuery also offers **continuous queries**, which run SQL over rows as they arrive. Check their current status and limits before relying on them.

**The two-path design** costs something too: two definitions of "orders delivered", one in Beam and one in SQL. The team keeps the risk small by giving both the same tests in a shared fixture of sample events, and by comparing yesterday's live total with the finance total every morning. A gap above a set threshold opens a ticket.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="stage--ingest"><strong>Fast path</strong><span>Seconds old, provisional, may miss very late events</span></li>
<li class="stage--storage"><strong>Daily check</strong><span>Live total compared with the rebuilt total</span></li>
<li class="stage--exam"><strong>Correct path</strong><span>Next morning, complete, deduplicated, signed off</span></li>
</ol>
<figcaption class="diagram-caption">The reconciliation step is what lets people trust the live numbers.</figcaption>
</figure>

## How this maps to the PDE exam

Streaming scenarios are a staple of the exam. They usually combine a freshness target, unreliable producers and a cost or operations constraint, and the right answer handles all three with managed services. Today's design touches each of them.

| Scenario signal | What it points to |
| --- | --- |
| "Near real-time dashboard" | Pub/Sub, Dataflow streaming, BigQuery |
| "Devices go offline", "late data" | Event time, watermarks, allowed lateness |
| "Avoid duplicates" | Dedup on an ID, exactly-once writes |
| "Keep raw data to reprocess" | Raw table or bucket, Pub/Sub seek |
| "Minimal code to land messages" | Pub/Sub BigQuery subscription |
| "Detect pipeline delays" | Alerts on backlog age and system lag |

The exam guide and product features change over time, so check the current version on the Google Cloud certification site.

## Key takeaways

- Split **fast and correct** answers into two paths from one topic.
- Create the **event ID and event time on the device**.
- Use **fan-out**: a BigQuery subscription for raw, a pull one for Dataflow.
- Bound late data with **allowed lateness** and rebuild from raw at night.
- Alert on **freshness and backlog**, not only on failures.
- Record each **trade-off** with the signal that would change it.

## Tomorrow

Day 15 opens the storage week with **choosing the right database on Google Cloud**: access patterns, relational versus non-relational, analytical versus transactional, and a decision tree to tie them together.
