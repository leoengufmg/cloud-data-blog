A live dashboard that's fast but wrong is worse than a slow one. The hard part of streaming isn't speed; it's the courier who reconnects two hours late and the app that sends the same order twice.

Day 14 of my 30-day series on the GCP Professional Data Engineer certification: a case study, a streaming pipeline from event to dashboard.

→ Split the "fast" answer from the "correct" one: one Pub/Sub topic, two paths, one for the control room and one for finance
→ Create the event ID and event time on the device, so retries can be deduplicated and late events land in the right minute
→ Fan out with a BigQuery subscription for raw events and a pull subscription for Dataflow
→ Bound late data with allowed lateness, and let a nightly rebuild from raw catch everything older
→ Alert on freshness and backlog, not only on job failures

The article follows a fictional grocery delivery app through requirements, ingestion design, late data, serving, monitoring and the trade-offs behind each choice.

How does your team reconcile real-time numbers with the official daily totals?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #Streaming #Dataflow #BigQuery
