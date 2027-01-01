Three relational databases on Google Cloud, and they are not three sizes of the same thing.

Day 17 of my 30-day series on the GCP Professional Data Engineer certification: Spanner, Cloud SQL and AlloyDB.

→ Cloud SQL is managed MySQL, PostgreSQL and SQL Server. One primary takes every write, so read replicas won't fix a write bottleneck
→ AlloyDB is PostgreSQL rebuilt on shared regional storage, with read pools and a columnar engine for analytics on live data
→ Spanner scales writes horizontally and keeps strong consistency across regions, but the primary key design decides where your data lands
→ HA standbys protect you from a zone failure. Read replicas add read capacity. They are not the same feature
→ Choose by compatibility first, then write scale, then geography

The article ends with a fictional payments startup in Santiago that runs its ledger on Spanner, its merchant portal on AlloyDB and a vendor tool on Cloud SQL, with everything replicated into BigQuery for analytics.

Which of the three runs your most critical workload, and would you choose it again?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #Spanner #AlloyDB #CloudArchitecture
