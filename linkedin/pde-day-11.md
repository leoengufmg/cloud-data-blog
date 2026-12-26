Most Hadoop clusters I've seen are full at night and idle all day. On Google Cloud, you don't have to keep them around at all.

Day 11 of my 30-day series on the GCP Professional Data Engineer certification: Dataproc, managed Spark and Hadoop.

→ A cluster is cheap to create and delete. Scheduled deletion (idle time, max age) stops forgotten clusters from running all weekend
→ Ephemeral clusters, one per job or workflow, pay only while jobs run. Workflow templates create the cluster, run the jobs and delete it even on failure
→ Spot VMs belong in secondary workers, never in primary workers that hold HDFS data
→ Dataproc Serverless runs Spark batches with no cluster to size
→ Keep data in Cloud Storage and metadata in a shared metastore, so any cluster can run any job

The article follows a fictional grocery chain in Chile moving its nightly PySpark jobs off an old on-prem cluster by changing paths, not logic, and when it makes sense to choose Dataflow instead.

Are your Spark clusters long-lived or ephemeral, and what kept you from switching?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #Dataproc #ApacheSpark #BigData
