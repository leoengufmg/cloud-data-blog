Most database mistakes start with the wrong question. "Which database is fastest?" has no answer. "How will this data be read and written?" usually has exactly one.

Day 15 of my 30-day series on the GCP Professional Data Engineer certification: choosing the right database on Google Cloud.

→ Describe the access pattern first: read shape, write shape, consistency, scale and geography
→ Relational stores answer new questions with SQL; NoSQL stores are built around the queries you already know
→ Keep transactional and analytical work apart: Cloud SQL, AlloyDB or Spanner for the app, BigQuery for analysis
→ Reach for Spanner when one instance is no longer enough or writes span regions
→ One application often needs several stores: a cache, a document store, a time-series store and a warehouse

The article walks through a decision tree and a fictional bus company that splits one overloaded MySQL database into stores matched to each access pattern.

What clue in a requirement tells you most quickly which database to use?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #Databases #BigQuery #CloudArchitecture
