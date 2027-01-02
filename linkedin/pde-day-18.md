In BigQuery, storage is cheap and scans are what you pay for. That one fact changes how you model data.

Day 18 of my 30-day series on the GCP Professional Data Engineer certification: data modeling in BigQuery.

→ Star schemas are still the clearest core for analytics. Write down the grain of every fact table in one sentence
→ Denormalize attributes that are stable or should be frozen at event time. Keep volatile ones in dimensions
→ Nested and repeated fields let an order carry its line items in one row, with no join at query time
→ Materialized views precompute the aggregates your dashboards run over and over, and stay fresh on their own
→ BI Engine keeps the hot tables in memory for interactive dashboards, and works best on top of a compact model

The article ends with a fictional grocery marketplace in Chile that moves from a slow, scan-heavy dashboard to a layered design: nested raw data, a star schema, materialized views and BI Engine.

How do you model your warehouse today: star schema, wide tables, or nested data?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #BigQuery #DataModeling #Analytics
