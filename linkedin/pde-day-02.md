Most data platform problems I've seen started before the first pipeline: in the project layout, the permissions and the billing setup.

Day 2 of my 30-day series on the GCP Professional Data Engineer certification: resource hierarchy, IAM and billing for data teams.

→ Organize by organization, folders and projects; policies flow down and allow policies add up
→ Grant predefined roles to groups on the narrowest resource. In BigQuery, running queries (Job User) and reading data (Data Viewer) are separate rights
→ One service account per workload, and no downloaded keys
→ Data locations are often permanent; enforce residency with organization policy, not team agreements
→ Budgets alert, they don't cap. Real control comes from quotas, labels and the billing export to BigQuery

The article ends with a complete first environment for a fictional logistics company, from folders to cost reports.

How does your team split projects: by environment, by domain, or by tool?

https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/

#DataEngineering #GoogleCloud #GCP #IAM #Certification
