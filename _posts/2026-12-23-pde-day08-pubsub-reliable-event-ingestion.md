---
layout: post
title: "Pub/Sub: reliable event ingestion on Google Cloud"
description: "How Pub/Sub moves events from producers to consumers: topics and subscriptions, push and pull, ordering, exactly-once delivery, dead-letter topics, retention, and when another service fits better."
date: 2026-12-23 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 8
domains: [Designing data processing systems, Ingesting and processing data]
tags: [gcp, data-engineering, certification]
---

The first week built a batch platform, but many workloads can't wait for tomorrow. Clicks, payments and sensor readings happen continuously, and something has to receive them reliably and absorb spikes. On Google Cloud, that is almost always **Pub/Sub**. This article covers topics and subscriptions, push and pull, ordering and exactly-once, dead letters and retention, and the alternatives.

<!--more-->

## Topics and subscriptions

Pub/Sub has two core resources. A **topic** is a named channel that producers publish messages to. A **subscription** is attached to one topic and represents one consumer's view of it: every message published to the topic after the subscription exists is delivered to that subscription, independently of every other subscription.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="stage--foundations"><strong>Publisher</strong><span>An app or service sends a message to a topic</span></li>
<li class="stage--ingest"><strong>Topic</strong><span>Stores the message and fans it out</span></li>
<li class="stage--storage"><strong>Subscription</strong><span>Keeps a copy until this consumer acknowledges it</span></li>
<li class="stage--exam"><strong>Subscriber</strong><span>Processes the message, then sends an ack</span></li>
</ol>
<figcaption class="diagram-caption">Each subscription gets its own copy of every message; consumers never compete across subscriptions.</figcaption>
</figure>

That last point drives most designs. **Fan-out** means several subscriptions on one topic: billing, analytics and alerting each get every event. **Load sharing** means several workers pulling from the *same* subscription: each message goes to one of them, so you scale a consumer by adding workers.

A message is a payload (bytes, up to 10 MB at the time of writing) plus optional **attributes**, which are string key-value pairs. Pub/Sub assigns each message a unique message ID and a publish time.

The delivery contract is simple: Pub/Sub keeps sending a message to a subscription until a subscriber **acknowledges** it. Each delivery has an **ack deadline** (10 seconds by default, configurable up to 10 minutes); if no ack arrives in time, the message is delivered again. The client libraries extend the deadline automatically while your code is still working on a message.

A few subscription features are worth knowing from the start:

| Feature | What it does | Typical use |
| --- | --- | --- |
| **Filters** | Deliver only messages whose attributes match | One topic, consumers per event type |
| **Schemas** | Validate messages against Avro or Protocol Buffers | Contracts between teams |
| **Seek** | Replay from a timestamp or a snapshot | Reprocess after a bad deploy |
| **Expiration** | Delete subscriptions inactive for a period | Cleaning up forgotten consumers |

<div class="callout callout-trap" markdown="1">
**Common trap.** Publishing before any subscription exists. A topic delivers only to subscriptions that already exist, so messages published earlier are not delivered to a subscription created later, unless the topic has its own message retention configured and you seek back.
</div>

## Push vs pull

A subscription delivers messages in one of several ways. The two classic ones are **pull**, where your code asks Pub/Sub for messages, and **push**, where Pub/Sub sends each message to an HTTPS endpoint you own. There are also **export subscriptions** that write straight into a destination with no code at all.

| Type | Who initiates | Ack happens when | Fits best |
| --- | --- | --- | --- |
| **Pull** | Your subscriber | Your code calls ack | High throughput, Dataflow, long-running workers |
| **Push** | Pub/Sub | Endpoint returns a success status | Cloud Run and other HTTPS services |
| **BigQuery** | Pub/Sub | Row is written to the table | Landing raw events in BigQuery |
| **Cloud Storage** | Pub/Sub | Message is written to a file | Archiving events as files |

**Pull** is the default for heavy workloads. The client libraries use *streaming pull*, a long-lived connection that delivers messages as soon as they arrive, and they apply **flow control** so a subscriber never holds more messages than it can process. Dataflow reads Pub/Sub this way. Pull needs a running process, though: a VM, a GKE pod or a pipeline.

**Push** turns Pub/Sub into the caller. Each message is an HTTP POST to your endpoint; a success status acknowledges it, and an error or timeout means Pub/Sub retries. Pub/Sub can attach an OIDC token from a service account, so the endpoint, for example a Cloud Run service that requires authentication, can verify the caller.

Push suits event-driven services that scale to zero, but your endpoint must keep up, because Pub/Sub adapts its sending rate to how quickly your endpoint succeeds.

**Export subscriptions** remove the consumer entirely. A **BigQuery subscription** writes each message as a row, using the table's schema or the topic's schema, and a **Cloud Storage subscription** batches messages into files in a bucket. When the only goal is "land the events", no Dataflow job is needed.

<div class="callout callout-tip" markdown="1">
**Exam tip.** If a scenario needs events in BigQuery with **no transformation** and the least operational effort, a BigQuery subscription is usually the answer. Add Dataflow only when the events need parsing, enrichment, windowing or deduplication.
</div>

## Ordering and exactly-once delivery

By default Pub/Sub gives **at-least-once** delivery with **no ordering guarantee**. Messages can arrive out of order and, occasionally, more than once. Both defaults exist for throughput, and both can be changed when a workload needs it.

**Ordering keys.** If a publisher sets an ordering key on messages and the subscription has message ordering enabled, messages with the same key that were published in the same region are delivered in the order they were published. Ordering is per key, not per topic: events for ride `R-1042` stay in order, while events for other rides flow in parallel.

```python
# Publisher with ordering enabled.
from google.cloud import pubsub_v1

opts = pubsub_v1.types.PublisherOptions(
    enable_message_ordering=True)
pub = pubsub_v1.PublisherClient(
    publisher_options=opts)
topic = pub.topic_path(
    "ruta-prod", "ride-events")

# Same key: delivered in publish order.
pub.publish(topic, b'{"event":"unlock"}',
    ordering_key="ride-R-1042")
pub.publish(topic, b'{"event":"end"}',
    ordering_key="ride-R-1042")
```

Ordering has costs. If a publish fails for a key, the client pauses that key until your code resumes it, so later messages don't overtake the failed one. A key also behaves like a single lane: one very busy key limits its own throughput. Pick keys with many distinct values, such as a ride or account ID, never a constant.

**Exactly-once delivery** is a subscription setting. With it on, Pub/Sub doesn't redeliver a message after it has been successfully acknowledged, and the ack call tells your code whether it succeeded. It applies to pull subscriptions, works within a single region, and adds some latency.

| Guarantee | Default | When enabled | What it does not cover |
| --- | --- | --- | --- |
| **Ordering** | None | Per ordering key, same region | Order across different keys |
| **Exactly-once** | At-least-once | No redelivery after a successful ack | Duplicates published by the producer |

<div class="callout callout-key" markdown="1">
**Key idea.** Exactly-once delivery stops Pub/Sub from redelivering, but a publisher that retries after a timeout can still publish the same event twice. Design consumers to be **idempotent** (Day 4): carry a business ID in each message and deduplicate or merge on it downstream.
</div>

Dataflow is a special case worth knowing: it tracks message IDs and deduplicates Pub/Sub input itself within its processing guarantees, so pipelines usually don't need exactly-once on the subscription.

## Dead-letter topics and retention

Some messages will never succeed: a malformed payload, a reference to a customer that doesn't exist, a bug for one edge case. Without a plan, such a message is redelivered over and over, wasting resources and, with ordering, blocking its key.

A **dead-letter topic** solves this. You set a maximum number of delivery attempts on the subscription (between 5 and 100); once a message reaches it, Pub/Sub forwards the message to the dead-letter topic instead of trying again. Its own subscription keeps it for inspection and replay.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Delivered</strong><span>The subscriber gets the message</span></li>
<li class="step-2"><strong>No ack</strong><span>Pub/Sub retries after the backoff delay</span></li>
<li class="step-2"><strong>Max attempts reached</strong><span>The subscription stops retrying this message</span></li>
<li class="step-3"><strong>Dead-letter topic</strong><span>The message is kept for inspection and replay</span></li>
</ol>
<figcaption class="diagram-caption">A message acknowledged at any step is done; only repeated failures reach the dead-letter topic.</figcaption>
</figure>

Two details trip people up in production. The **Pub/Sub service agent** of the project needs permission to publish to the dead-letter topic and to subscribe to the source subscription; without those grants, messages are not forwarded. And a dead-letter topic with no subscription loses whatever it receives, for the same reason as any other topic.

A **retry policy** decides how quickly a failed message comes back: immediately, or with **exponential backoff** between a minimum and maximum delay. Backoff gives a struggling downstream service room to recover instead of hammering it.

**Retention** decides how long data survives:

| Setting | Default | What it enables |
| --- | --- | --- |
| **Subscription retention** | 7 days for unacked messages | Consumers can be down for days without loss |
| **Retain acked messages** | Off | Seek back over already processed messages |
| **Topic retention** | Off, up to 31 days | Replay into new subscriptions too |
| **Snapshots** | Created on demand | Save a subscription's ack state before a risky deploy |

Retention and seek turn Pub/Sub from a pipe into a short-term replay log. Before deploying a new consumer version, take a snapshot; if the release mishandles messages, seek the subscription back to the snapshot and process them again. Limits and defaults change over time, so confirm them in the Pub/Sub documentation.

## Pub/Sub vs alternatives

Pub/Sub is the default for event ingestion on Google Cloud, but not every message-shaped problem is a Pub/Sub problem.

| Service | Model | Choose it when |
| --- | --- | --- |
| **Pub/Sub** | Serverless, global messaging | Event ingestion and fan-out with no capacity planning |
| **Managed Service for Apache Kafka** | Managed Kafka clusters | Existing Kafka clients, Kafka Connect or Kafka semantics |
| **Cloud Tasks** | Task queue with explicit targets | Calling one service at a controlled rate, with scheduling |
| **Eventarc** | Event routing to services | Reacting to Google Cloud events, such as a new object in a bucket |
| **Datastream** | Change data capture | Replicating database changes, not application events |

**Pub/Sub vs Kafka** is the classic comparison. Pub/Sub has no partitions, brokers or clusters to size, and it scales automatically. Kafka offers partitions, consumer offsets and an ecosystem many teams already depend on. Moving existing Kafka workloads usually means the managed Kafka service; a new design with no Kafka dependency usually means Pub/Sub.

The older **Pub/Sub Lite** has been deprecated, so new designs should not use it; check the documentation for its current status.

**Pub/Sub vs Cloud Tasks** comes down to who decides the receiver. With Pub/Sub, the publisher doesn't know who consumes; with Cloud Tasks, the producer explicitly targets one handler and controls the dispatch rate, which fits work like "call this API, at most 10 times per second".

<div class="callout callout-tip" markdown="1">
**Exam tip.** Phrases like "decouple", "absorb spikes", "multiple downstream consumers" and "global ingestion" point to Pub/Sub. "Existing Kafka applications" points to managed Kafka, and "replicate a database" points to Datastream.
</div>

## An end-to-end example

Picture Ruta Bikes, a fictional bike-sharing company in Santiago with a few thousand electric bikes. Each bike sends events: unlock, location every 30 seconds during a ride, ride end, battery low. Three teams need those events: **billing** must charge each ride correctly, **operations** needs a live map of available bikes, and **analytics** wants every raw event in BigQuery.

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Bike telemetry gateway</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Topic ride-events</span>
<span class="arch-box">Dead-letter topic</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Consume</p>
<span class="arch-box">Billing push to Cloud Run</span>
<span class="arch-box">Ops pull by Dataflow</span>
<span class="arch-box">BigQuery subscription</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Serve</p>
<span class="arch-box">Charges and invoices</span>
<span class="arch-box">Live availability map</span>
<span class="arch-box">Raw events for analysts</span>
</div>
</div>
<figcaption class="diagram-caption">One topic, three subscriptions: each team gets every event and fails independently.</figcaption>
</figure>

The design follows each team's requirement:

| Subscription | Type | Settings | Why |
| --- | --- | --- | --- |
| **billing-sub** | Push to Cloud Run | Ordering, filter on ride events, dead letter after 10 attempts | Ride end must follow unlock; bad events must not block |
| **ops-sub** | Pull by Dataflow | Default delivery | Dataflow deduplicates and windows by location |
| **raw-bq-sub** | BigQuery | Topic schema, write metadata | No code to land every event |

The gateway publishes with `ordering_key` set to the ride ID, so billing sees each ride's events in order while thousands of rides run in parallel. The billing service writes charges keyed by ride ID with a merge, so a duplicate "ride end" never charges twice. A filter on the `event_type` attribute keeps location pings away from billing, which only needs unlock and end events.

When a firmware update sends malformed payloads, billing rejects them; after 10 attempts each lands in `ride-events-dlq`, where an alert fires on the subscription's backlog. The team fixes the parser, deploys and replays the dead-lettered messages. Operations and analytics never noticed, because their subscriptions were unaffected.

Before each billing release, the team takes a snapshot of `billing-sub`. If a release miscalculates charges, they roll back the service and seek the subscription to the snapshot, reprocessing the affected rides from Pub/Sub's retention instead of from backups.

## How this maps to the PDE exam

Pub/Sub appears in almost every streaming scenario, usually as the first box after the source. The exam tests whether you can pick the right delivery mode, know what the guarantees really cover, and handle failures without losing data. It sits in the ingesting and processing domain and comes back in designing systems and operating workloads.

| Scenario signal | What it points to |
| --- | --- |
| "Several systems need the same events" | One topic, one subscription each |
| "Events for the same entity must stay in order" | Ordering keys |
| "Avoid reprocessing acknowledged messages" | Exactly-once delivery, plus idempotent consumers |
| "Some messages keep failing" | Dead-letter topic with max attempts |
| "Replay after a bad deploy" | Snapshots and seek |

Limits, defaults and feature availability change, so check the current Pub/Sub documentation and exam guide.

## Key takeaways

- A **topic** fans out; each **subscription** gets every message independently.
- **Pull** for throughput, **push** for HTTPS, **export** to land data.
- **Ordering** is per key; **exactly-once** doesn't stop publisher duplicates.
- **Dead letters**, **backoff** and **retention** prevent data loss.
- **Kafka** for Kafka apps, **Cloud Tasks** for targeted calls, **Datastream** for CDC.

## Tomorrow

Day 9 moves from receiving events to processing them: **Dataflow and Apache Beam fundamentals**, including the programming model, PCollections and transforms, runners and templates.
