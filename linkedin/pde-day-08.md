Most streaming bugs aren't in the processing. They're in what the messaging layer was assumed to guarantee.

Day 8 of my 30-day series on the GCP Professional Data Engineer certification: Pub/Sub, the entry point for events on Google Cloud.

→ A topic fans out: every subscription gets every message, so each team can consume and fail independently
→ Pull for throughput, push for HTTPS services, and BigQuery or Cloud Storage subscriptions when you just need to land the data
→ Ordering is per key, not per topic. Pick keys with many values, like a ride or account ID
→ Exactly-once delivery stops redelivery, but a retrying publisher can still send duplicates. Keep consumers idempotent
→ Dead-letter topics, retry backoff, snapshots and seek turn failures into something you can replay

The article follows a fictional bike-sharing company in Santiago where billing, operations and analytics all read the same event stream.

What's the hardest Pub/Sub or messaging incident you've had to debug?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #PubSub #GCP #Certification
