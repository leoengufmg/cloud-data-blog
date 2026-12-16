---
layout: post
title: "Day 01 · Practice: 10 questions to find your gaps"
description: "A quick self-assessment across all five PDE exam domains, so you know where to focus over the next 30 days."
date: 2026-12-16 15:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 1
post_type: practice
tags: [gcp, data-engineering, certification]
---

Before learning anything new, find out what you already know. These 10 original questions touch every domain of the exam. Don't worry about your score: the goal is to see which topics need the most attention.

<!--more-->

Answer all ten first, then scroll down to the answers.

## Questions

**1.** A startup stores raw JSON event files that analysts read often in the first week, rarely after a month, and almost never after a year. They want to keep costs low without managing anything manually. What should they do?

- A. Store everything in Standard storage and delete files older than a year
- B. Use Object Lifecycle Management to move objects to colder storage classes as they age
- C. Copy files to a new bucket every month with a scheduled script
- D. Load all files into BigQuery and drop the bucket

**2.** A team needs to process sensor events as they arrive and update a dashboard within seconds. Events can arrive several minutes late. Which combination fits best?

- A. Cloud Storage + a nightly Dataproc job
- B. Pub/Sub + Dataflow streaming with windowing and allowed lateness
- C. Cloud SQL + a cron job every minute
- D. BigQuery Data Transfer Service every hour

**3.** An analyst complains that a BigQuery query on a 5 TB table filtering by `event_date` scans the whole table every time. What is the most effective fix?

- A. Add more slots
- B. Partition the table by `event_date`
- C. Export the table to Cloud Storage
- D. Create a view with the same filter

**4.** An application needs single-digit millisecond reads and writes for billions of rows of time-series data keyed by device ID and time. No joins or SQL transactions are needed. Which service fits?

- A. Cloud SQL
- B. BigQuery
- C. Bigtable
- D. Firestore

**5.** A company runs hundreds of existing Spark jobs on-premises and wants to move them to Google Cloud quickly with minimal code changes. What should they use?

- A. Rewrite them in Apache Beam for Dataflow
- B. Dataproc
- C. BigQuery scheduled queries
- D. Cloud Run jobs

**6.** A pipeline has five dependent steps across BigQuery, Dataproc and Cloud Storage, with retries and a daily schedule. The team already knows Apache Airflow. What should they use to orchestrate it?

- A. Cloud Scheduler calling each step independently
- B. Cloud Composer
- C. A cron job on a Compute Engine VM
- D. Pub/Sub notifications between steps

**7.** A BigQuery dataset contains customer emails. Analysts should query the table but must not see the email column, while the support team should. What is the cleanest approach?

- A. Create two copies of the table
- B. Use column-level security with policy tags
- C. Ask analysts not to select the column
- D. Encrypt the column with a customer-managed key

**8.** A global banking app needs a relational database with strong consistency and horizontal scaling across regions. What fits best?

- A. Cloud SQL with read replicas
- B. Spanner
- C. Bigtable
- D. BigQuery

**9.** A Dataflow streaming job occasionally receives malformed messages that make it fail. The team wants the pipeline to keep running and inspect bad messages later. What should they do?

- A. Increase the number of workers
- B. Catch parsing errors and write bad records to a dead-letter destination
- C. Restart the job every time it fails
- D. Switch to batch processing

**10.** A team wants to train a simple churn prediction model on data that already lives in BigQuery, using SQL and without moving data. What is the fastest path?

- A. Export data to Cloud Storage and train on a VM
- B. BigQuery ML
- C. Build a custom model in Dataproc
- D. Use Cloud SQL stored procedures

---

## Answers

**1. B.** Lifecycle rules move objects to cheaper classes (Nearline, Coldline, Archive) automatically as they age. A deletes data they still need. C adds manual work. D removes the raw data lake. *Topic: Day 3.*

**2. B.** Pub/Sub handles ingestion, and Dataflow streaming handles low latency with windows and late data. A and D are batch. C doesn't scale and isn't built for streams. *Topics: Days 8 and 10.*

**3. B.** Partitioning lets BigQuery prune partitions so the query only reads the dates it needs. More slots (A) make it faster but don't reduce bytes scanned. A view (D) doesn't change what gets scanned. *Topic: Day 6.*

**4. C.** Bigtable is built for high-throughput, low-latency key-based access at massive scale, such as time series. BigQuery is analytical, Cloud SQL won't scale to billions of rows comfortably, and Firestore targets app documents. *Topic: Day 16.*

**5. B.** Dataproc runs Spark with minimal changes. Rewriting in Beam (A) is the opposite of "quickly with minimal changes." *Topic: Day 11.*

**6. B.** Cloud Composer is managed Airflow: dependencies, retries and schedules, with a team that already knows the tool. A and C can't handle dependencies well; D is not an orchestrator. *Topic: Day 13.*

**7. B.** Policy tags enforce column-level access in one table. A duplicates data and creates drift. C is not security. D protects data at rest but doesn't control who sees the column in queries. *Topic: Day 22.*

**8. B.** Spanner offers relational semantics, strong consistency and horizontal scaling across regions. Cloud SQL read replicas don't scale writes globally. *Topic: Day 17.*

**9. B.** A dead-letter pattern keeps the pipeline healthy and saves bad records for inspection. More workers (A) or restarts (C) don't fix bad input. *Topics: Days 9 and 24.*

**10. B.** BigQuery ML trains models with SQL where the data already lives. *Topic: Day 26.*

## How did you do?

- **8 to 10 correct:** solid base. Focus on the practice posts and the advanced weeks.
- **5 to 7 correct:** typical starting point. Follow the series day by day.
- **0 to 4 correct:** no problem, that's what the 30 days are for. Don't skip Week 1.

Write down the topic numbers of the questions you missed. Those are the days to read twice.

Tomorrow: **GCP fundamentals for data**. See the full plan on the [series page]({{ '/gcp-pde-30-days/' | relative_url }}).
