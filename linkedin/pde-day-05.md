Most BigQuery bill surprises aren't caused by too much data. They're caused by not knowing what you're actually paying for.

Day 5 of my 30-day series on the GCP Professional Data Engineer certification: BigQuery architecture and pricing.

→ Storage and compute are separate services, so keeping years of history doesn't make queries cost more
→ Dataset location is fixed at creation. Choose it from residency and join needs, not habit
→ Load jobs for batches, the Storage Write API for seconds-fresh data, external tables for files you don't want to copy
→ On-demand bills bytes scanned; editions bill slot-hours. LIMIT 10 doesn't make a full scan cheap
→ Slots are shared fairly between running queries, so isolate critical dashboards with their own reservation

The article ends with a fictional Chilean news site that uses one pricing model per workload instead of one for the whole company.

Which pricing model does your team run on, and would you switch it today?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #BigQuery #GCP #Certification
