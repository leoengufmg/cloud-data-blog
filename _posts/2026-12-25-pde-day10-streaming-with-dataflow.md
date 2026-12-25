---
layout: post
title: "Streaming with Dataflow: windows, watermarks and late data"
description: "How Dataflow handles unbounded data: event time versus processing time, windows, watermarks and triggers, late data, and the options for streaming results into BigQuery."
date: 2026-12-25 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 10
domains: [Designing data processing systems, Ingesting and processing data]
tags: [gcp, data-engineering, certification]
---

Yesterday's batch pipeline had an end; a streaming pipeline never does. Events keep arriving from Pub/Sub, some of them minutes or hours late, and the pipeline still has to give answers that are timely *and* correct. Apache Beam provides the tools for that trade-off, and Dataflow runs them as a managed service. This article covers event time, windows, watermarks and triggers, late data, and streaming into BigQuery.

<!--more-->

## Event time vs processing time

Every event in a stream has two clocks attached to it:

| Clock | What it measures | Example |
| --- | --- | --- |
| **Event time** | When the thing actually happened | A bike was docked at 08:03:12 |
| **Processing time** | When the pipeline sees the event | The dock's message reached Dataflow at 08:09:40 |

In a perfect world the two would be equal. In practice the gap, called **skew** or **lag**, varies all the time: a phone loses signal in a tunnel, a device buffers readings until it reconnects, a producer retries after an error, or Pub/Sub redelivers a message. Events also arrive **out of order**: something that happened at 08:05 can show up before something that happened at 08:03.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Happens</strong><span>The event occurs and gets its event timestamp</span></li>
<li class="step-2"><strong>Travels</strong><span>Network, buffering and retries add a variable delay</span></li>
<li class="step-2"><strong>Published</strong><span>The message reaches a Pub/Sub topic</span></li>
<li class="step-3"><strong>Processed</strong><span>Dataflow reads it: this is processing time</span></li>
</ol>
<figcaption class="diagram-caption">Every step between "happens" and "processed" adds delay that differs from event to event.</figcaption>
</figure>

If you group by processing time, a burst of delayed events from 08:03 gets counted in the 08:09 bucket, and your dashboard shows a spike that never happened. Business questions are almost always about event time: "how many trips started between 8:00 and 8:05?", not "how many messages did we read in that span?"

In Beam, each element carries a timestamp. When you read from Pub/Sub, that timestamp defaults to the message's **publish time**. If the producer puts the real event time in a message attribute, you can tell the source to use it instead:

```python
import apache_beam as beam

events = (p
  | "Read" >> beam.io.ReadFromPubSub(
      subscription=SUB,
      # Producer-set attribute with the
      # event time (RFC 3339 or epoch ms).
      timestamp_attribute="event_ts")
  | "Parse" >> beam.Map(parse_event))
```

<div class="callout callout-key" markdown="1">
**Key idea.** Decide which clock your metric means before you write any code. For anything a business user reads, that is nearly always event time, and the producer must send it.
</div>

## Windows

An unbounded stream has no end, so "total trips" is never finished. **Windows** cut the stream into finite chunks by event time, and aggregations like counts and sums run per window. Beam offers four kinds:

| Window | How it slices time | Typical use |
| --- | --- | --- |
| **Fixed (tumbling)** | Equal, non-overlapping intervals | Trips per station every 5 minutes |
| **Sliding (hopping)** | Fixed length, starting every period; they overlap | 1-hour moving average, updated every 5 minutes |
| **Session** | Per key, closes after a gap with no activity | One user's app session |
| **Global** | One window for all time | Batch jobs, or custom triggers on a stream |

**Fixed windows** are the default choice for dashboards. Every element belongs to exactly one window.

**Sliding windows** have a size and a period. With a size of 60 minutes and a period of 5 minutes, each element lands in 12 windows, which is how you get smooth moving metrics. It also means 12 times the aggregation state, so keep the ratio reasonable.

**Session windows** are different: their boundaries depend on the data. Each key (a user, a device) gets its own windows, and a session ends when no event arrives for the configured gap. If a late event fills a gap, Beam merges two sessions into one.

```python
from apache_beam import window

# 5-minute tumbling windows
fixed = window.FixedWindows(5 * 60)

# 1-hour windows, a new one every 5 minutes
HOUR, FIVE_MIN = 60 * 60, 5 * 60
sliding = window.SlidingWindows(
    HOUR, FIVE_MIN)

# A session ends after 30 minutes of silence
sessions = window.Sessions(30 * 60)

counts = (events
  | beam.WindowInto(fixed)
  | beam.Map(lambda e: (e["station"], 1))
  | beam.CombinePerKey(sum))
```

<div class="callout callout-tip" markdown="1">
**Exam tip.** Match the wording to the window: "every N minutes" means fixed, "rolling" or "moving average" means sliding, and "activity separated by inactivity" means session.
</div>

## Watermarks and triggers

A window from 08:00 to 08:05 is ready to emit when all its events have arrived. But in an unbounded stream, how does the pipeline know that? It never knows for sure. It uses a **watermark**: the runner's estimate that all events with event time up to a given point have arrived.

When the watermark passes the end of a window, Beam considers the window complete and, by default, emits its result. Dataflow computes the watermark for you. For a Pub/Sub source it is based on the timestamps of messages still waiting in the subscription, so a growing backlog of old messages holds the watermark back.

The watermark is a heuristic, not a guarantee. If it moves too fast, some events arrive after their window has already fired. If something holds it back, such as a stuck step or a backlog, results are delayed. **Data freshness** in the Dataflow monitoring UI is effectively how far the watermark trails real time, and it's one of the first metrics to alert on.

**Triggers** decide *when* a window emits results. The default trigger fires once, when the watermark passes the end of the window. You can add more firings:

| Trigger | Fires when | Why use it |
| --- | --- | --- |
| **AfterWatermark** | The watermark passes the window end | The "on-time" result; the default |
| **Early (AfterProcessingTime)** | A set processing-time delay passes | Speculative results before the window closes |
| **Late (AfterCount)** | Late elements arrive after the on-time firing | Corrections after the fact |
| **Repeatedly / AfterAny / AfterAll** | Compositions of other triggers | Custom rules on a global window |

Each firing produces a **pane**. When a window fires more than once, the **accumulation mode** says what each pane contains:

| Mode | Each pane contains | Downstream must |
| --- | --- | --- |
| **Discarding** | Only elements since the last firing | Add panes together |
| **Accumulating** | Everything seen so far in the window | Replace the earlier value |

Accumulating mode suits a sink that overwrites a row per window. Discarding mode suits a sink that sums deltas. Mixing them up double-counts.

## Late data

An element is **late** when it arrives after the watermark has passed the end of its window. Beam gives you two decisions to make about it.

**How late is still acceptable?** That's **allowed lateness**. The pipeline keeps a window's state for that long after the watermark passes its end. Elements that arrive within the allowance update the window and, with a late trigger, emit a corrected pane. Elements that arrive later than that are **dropped**. The default allowed lateness is zero, so with default settings every late element is discarded.

**What do you emit when they arrive?** That's the late trigger and the accumulation mode from the previous section.

```python
from apache_beam.transforms.trigger import (
    AfterWatermark, AfterProcessingTime,
    AfterCount, AccumulationMode)

ACC = AccumulationMode.ACCUMULATING

windowed = events | beam.WindowInto(
    window.FixedWindows(5 * 60),
    trigger=AfterWatermark(
        # preview every minute
        early=AfterProcessingTime(60),
        # one fix-up pane per late event
        late=AfterCount(1)),
    accumulation_mode=ACC,
    # keep window state for 2 hours
    allowed_lateness=2 * 60 * 60)
```

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Early panes</strong><span>Before the watermark: fast, partial previews</span></li>
<li class="step-2"><strong>On-time pane</strong><span>The watermark passes the window end</span></li>
<li class="step-2"><strong>Late panes</strong><span>Late events within allowed lateness update the result</span></li>
<li class="step-3"><strong>Window closed</strong><span>State is freed; anything later is dropped</span></li>
</ol>
<figcaption class="diagram-caption">One window's life with the trigger above: several panes, then the window closes for good.</figcaption>
</figure>

Allowed lateness is a cost trade-off. Every open window holds state in the workers or in Streaming Engine. Two hours of lateness on 5-minute windows keeps around 24 windows per key alive at once. A week of lateness on a high-cardinality key is expensive and rarely needed.

For data that is later still, don't simply let it vanish. A common pattern is to keep the raw events too: write them to Cloud Storage or a raw BigQuery table as they arrive, and let a batch job rebuild the affected aggregates. The stream gives you fast answers, and the batch rebuild gives you complete ones.

<div class="callout callout-trap" markdown="1">
**Common trap.** Assuming a streaming pipeline keeps late events by default. Unless you set allowed lateness, events that arrive after the watermark passes their window are silently dropped from windowed aggregations.
</div>

## Streaming into BigQuery

Most streaming pipelines on Google Cloud end in BigQuery. There is more than one way in, and they differ in semantics and cost:

| Method | How it writes | Delivery | Good for |
| --- | --- | --- | --- |
| **Storage Write API** | Streams rows over gRPC to BigQuery storage | Exactly-once or at-least-once modes | The default choice for new pipelines |
| **Legacy streaming inserts** | Row-by-row `insertAll` calls | Best-effort dedup only | Existing pipelines |
| **File loads on a schedule** | Stages files, runs load jobs every N minutes | Atomic per load job | Minutes of latency is acceptable |
| **Pub/Sub BigQuery subscription** | Pub/Sub writes messages directly, no Dataflow | Can contain duplicates | Raw events, no transformation |

In the Beam Python SDK, the method is a parameter of the BigQuery sink:

```python
BQ = beam.io.WriteToBigQuery
TABLE = "rutabici-prod:ops.station_5min"

# Defaults: create if needed, append rows.
rows | "Write" >> BQ(
    TABLE,
    method=BQ.Method.STORAGE_WRITE_API)
```

The **Storage Write API** is what Google recommends for new streaming writes. It's cheaper per GB than legacy streaming inserts, and in its exactly-once mode Dataflow and BigQuery coordinate so that retried bundles don't create duplicate rows. An at-least-once mode trades that guarantee for lower latency and cost; downstream queries then need to tolerate or remove duplicates.

**Pub/Sub BigQuery subscriptions** skip Dataflow entirely. When you only need raw events in a table, with no windows, joins or enrichment, that's one less service to run. As soon as you need event-time aggregation, Dataflow comes back.

Two production habits matter regardless of method. First, partition the target table by event date and cluster it by the keys dashboards filter on, as on Day 6. Second, decide how late panes land: with accumulating mode, either write to a table keyed by window and key and `MERGE` the latest pane, or append all panes and have a view pick the last one per window.

## An end-to-end example

Ruta Bici is a fictional bike-sharing operator in Santiago with about 300 stations. Each dock sends an event when a bike is taken or returned. Docks on cellular links sometimes buffer events for several minutes, and a few stations in underground parking lots can go silent for over an hour.

Operations wants a dashboard of trips started and ended per station every 5 minutes, refreshed often, and the finance team wants daily totals that match the billing system exactly.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Dock events with event_ts</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Pub/Sub topic</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Process</p>
<span class="arch-box">Dataflow streaming job</span>
<span class="arch-box">5-minute fixed windows</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">station_5min table</span>
<span class="arch-box">raw_events table</span>
<span class="arch-box">Looker Studio dashboard</span>
</div>
</div>
<figcaption class="diagram-caption">One streaming job writes both a fast aggregate and the raw events that a nightly batch job can rebuild from.</figcaption>
</figure>

The design decisions, one per concept from this article:

| Concern | Decision | Reason |
| --- | --- | --- |
| **Event time** | Docks set an `event_ts` attribute; the source reads it | Buffered events land in the right window |
| **Windows** | Fixed, 5 minutes, keyed by station | Matches the dashboard's grain |
| **Triggers** | Early pane every minute, on-time pane, late pane per event | Fresh tiles, then corrections |
| **Late data** | Allowed lateness of 2 hours, accumulating mode | Covers almost all buffering; bounded state |
| **Sink** | Storage Write API, exactly-once; view picks latest pane | No duplicates, simple queries |

Every pane carries the window start, the station and a pane index, so the `station_5min_latest` view keeps only the newest row per window and station.

For finance, the exact numbers come from a nightly rebuild:

1. Raw events stream into `raw_events`, partitioned by event date.
2. At 03:00, a batch job recomputes the previous day from `raw_events`.
3. It overwrites that day's partition in a `station_daily` table.

Events from underground stations that arrived more than two hours late are included there, so finance's numbers match billing even though the live dashboard missed them.

Operations sets alerts on data freshness and on the Pub/Sub subscription's oldest unacknowledged message age. When a dock firmware update briefly sends timestamps in the wrong time zone, freshness looks normal but the late-pane rate jumps, which is the clue that leads to the fix.

## How this maps to the PDE exam

Streaming design is a core part of the processing domain. Expect scenarios that describe delayed or out-of-order events, ask for the right window type, or require correct results despite late data. The vocabulary matters: event time, watermark, trigger, allowed lateness and accumulation mode.

| Scenario signal | What it points to |
| --- | --- |
| "Events arrive out of order or delayed" | Event-time windows with a watermark |
| "Show partial results before the window closes" | Early-firing trigger |
| "Include data that arrives up to N hours late" | Allowed lateness plus a late trigger |
| "Raw events into BigQuery, no transformation" | Pub/Sub BigQuery subscription |
| "Exactly-once streaming writes to BigQuery" | Storage Write API from Dataflow |

Product features, pricing, quotas and recommendations evolve, so check the current Dataflow and BigQuery documentation and the exam guide.

## Key takeaways

- Aggregate by **event time**; make producers send it.
- **Fixed**, **sliding** and **session** windows fit different questions.
- The **watermark** estimates completeness; **triggers** decide when to emit.
- Late data is **dropped by default**; set allowed lateness deliberately.
- Prefer the **Storage Write API** for streaming into BigQuery.
- Keep **raw events** so a batch job can rebuild complete numbers.

## Tomorrow

Day 11 moves from Beam to the Hadoop ecosystem: **Dataproc**, Google Cloud's managed Spark and Hadoop, covering cluster lifecycle, ephemeral clusters, Dataproc Serverless and when to choose it over Dataflow.
