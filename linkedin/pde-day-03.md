A data lake on Google Cloud is "just a bucket" right up until the first surprise bill, the first accidental delete, or the first slow query.

Day 3 of my 30-day series on the GCP Professional Data Engineer certification: Cloud Storage as the foundation of a data lake.

→ Choose the bucket location once, next to the BigQuery datasets and jobs that read it. Moving it later is painful
→ Match the storage class to how often data is read, not how often it's written, and remember the minimum storage durations
→ Lifecycle rules prune the lake; a locked retention policy guarantees records can't be deleted early
→ Turn on uniform bucket-level access and give each persona a narrow role. A source system often needs only Object Creator
→ Keep curated data as partitioned Parquet for querying in place, and use Avro to load BigQuery quickly with the schema intact

The article ends with a complete lake layout for a fictional solar operator: raw, curated and compliance buckets, each with its own rules.

How does your team split its lake: one bucket per zone, per domain, or per source?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #GCP #DataLake #Certification
