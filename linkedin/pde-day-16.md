In Bigtable, one decision matters more than all the others: the row key.

Day 16 of my 30-day series on the GCP Professional Data Engineer certification: Bigtable, low-latency data at scale.

→ A Bigtable table is a map sorted by row key, and the row key is the only index
→ Design the key from your queries backwards: entity first, then time, often with a reversed timestamp
→ Keys that start with a timestamp or sequence send every write to one node. That's a hotspot, and adding nodes won't fix it
→ Replication across clusters is eventually consistent. App profiles decide between failover and read-your-writes
→ Bigtable fits large, key-based, low-latency workloads: IoT, time series, ad tech, ML features. It's the wrong tool for ad hoc SQL and joins

The article ends with a fictional wind energy company streaming turbine telemetry through Pub/Sub and Dataflow into Bigtable for live dashboards, with the full history in BigQuery.

What's the worst row key you've seen in production?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #Bigtable #NoSQL #CloudArchitecture
