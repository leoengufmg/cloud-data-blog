A pipeline is rarely one job. It's a file that has to arrive, a load that waits for it, SQL that depends on other SQL, and someone who needs to know when it breaks at 3 a.m. That coordination layer is orchestration.

Day 13 of my 30-day series on the GCP Professional Data Engineer certification: orchestrating data pipelines.

→ Cloud Composer is managed Airflow: Python DAGs, sensors, retries and backfills across many services, with an environment that costs money even when idle
→ Workflows chains API calls serverlessly, and Cloud Scheduler supplies the cron; together they cover simple pipelines with nothing to run between executions
→ Dataform orchestrates SQL inside BigQuery: ref() builds the dependency graph, and assertions test the data on every run
→ Data Fusion builds pipelines on a visual canvas and runs them as Spark on Dataproc
→ Orchestrators should start and watch work, not do it, and every task should be idempotent so retries and backfills are safe

The article walks through a fictional electricity retailer that combines Composer, Dataform, Dataflow and a small Workflows job in one nightly design.

Which orchestrator does your team run today, and would you pick it again?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #ApacheAirflow #BigQuery #DataPipelines
