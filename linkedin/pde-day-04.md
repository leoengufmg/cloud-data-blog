Most pipeline incidents aren't caused by the wrong service. They're caused by the wrong pattern, or by a job that can't be safely rerun.

Day 4 of my 30-day series on the GCP Professional Data Engineer certification: data processing patterns.

→ Batch or streaming is a latency decision: who acts on the result, and how fast do they need it?
→ ELT in BigQuery is the simple default; use ETL when data must be masked or reshaped before it lands
→ OLTP runs the business, OLAP explains it. Pipelines exist because one database can't do both well
→ Make every step idempotent: overwrite partitions, MERGE on keys, deduplicate by event ID
→ Keep raw data plus idempotent steps, and a bug fix becomes a routine rerun instead of a cleanup project

The article ends with a fictional trucking company that streams only truck positions and batches everything else.

What's the most expensive non-idempotent job you've had to clean up after?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #GCP #DataPipelines #Certification
