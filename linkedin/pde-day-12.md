Before picking a tool to move data onto Google Cloud, divide the size by the bandwidth. 100 TB over a 1 Gbps link is roughly nine days at full speed, and real links are slower.

Day 12 of my 30-day series on the GCP Professional Data Engineer certification: ingestion and migration services.

→ Files from another cloud or a data center go through Storage Transfer Service; when the online math runs into months, Transfer Appliance ships the data instead
→ The BigQuery Data Transfer Service loads SaaS, file and warehouse data into tables on a schedule, with backfills and no code
→ Datastream reads a database's change log and streams inserts, updates and deletes into BigQuery, without querying the production tables
→ Database Migration Service moves an operational database to Cloud SQL or AlloyDB with downtime measured in minutes
→ The cutover is safe only with validation, a parallel run and a rollback window

The article follows a fictional logistics company in Chile moving four very different sources in waves, lowest risk first.

What was the hardest part of your last data migration: the transfer, the validation or the cutover?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #BigQuery #DataMigration #CDC
