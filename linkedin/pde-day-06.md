The cheapest BigQuery query is the one that never reads the data it doesn't need.

Day 6 of my 30-day series on the GCP Professional Data Engineer certification: partitioning, clustering and queries that scan less.

→ Partitioning skips whole partitions; clustering skips storage blocks inside them. Most big fact tables need both
→ Partition by the time column your queries actually filter on, not by the load date
→ Cluster by up to four columns, most-filtered first. Order changes how much gets pruned
→ Filter the partition column directly. A date range computed in a subquery may scan every partition
→ require_partition_filter, partition expiration and maximum bytes billed put a ceiling on the worst case

The article ends with a fictional Chilean logistics company that redesigns one 18-month GPS table around the filters its three workloads share.

What does your biggest BigQuery table use: partitioning, clustering, both, or neither yet?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #BigQuery #GCP #Certification
