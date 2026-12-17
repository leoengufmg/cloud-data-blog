---
layout: post
title: "Resource hierarchy, IAM and billing for data teams"
description: "How organizations, folders and projects, IAM roles and service accounts, locations and billing controls shape every data platform you build on Google Cloud."
date: 2026-12-17 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: 2
domains: [Designing data processing systems, Maintaining and automating data workloads]
tags: [gcp, data-engineering, certification]
---

Before a single pipeline runs, a data team has to answer four questions: where do resources live, who can touch them, in which part of the world is the data stored, and who pays for it. On Google Cloud those answers come from the resource hierarchy, IAM, locations and Cloud Billing. Get them right and every later service slots in cleanly; get them wrong and you spend months untangling permissions and surprise invoices. This article walks through each one from a data engineer's point of view.

<!--more-->

## Organizations, folders and projects

Every Google Cloud resource sits in a tree. At the top is the **organization**, tied to your company's Google Workspace or Cloud Identity domain. Below it you can create **folders**, which can nest. Folders hold **projects**, and projects hold the actual resources: buckets, datasets, Pub/Sub topics, Dataflow jobs.

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Organization</strong><span>One per company domain; the root of all policy</span></li>
<li class="step-2"><strong>Folders</strong><span>Group projects by business unit or environment</span></li>
<li class="step-3"><strong>Projects</strong><span>The unit of billing, APIs, quotas and access</span></li>
<li class="stage--storage"><strong>Resources</strong><span>Buckets, datasets, topics, jobs, clusters</span></li>
</ol>
<figcaption class="diagram-caption">Policies set at a level are inherited by everything beneath it.</figcaption>
</figure>

The **project** is the level you work with most. It's where APIs are enabled, quotas apply, and costs are attributed. Each project has three identifiers, and they behave differently:

| Identifier | Example | Behavior |
| --- | --- | --- |
| **Project ID** | `acme-analytics-prod` | Globally unique, chosen by you, cannot change |
| **Project name** | Analytics Production | Display label, can change anytime |
| **Project number** | `123456789012` | Assigned by Google, used in service agent names |

Folders are how you apply rules to many projects at once. A common pattern for data teams is a folder per environment (`dev`, `staging`, `prod`), sometimes nested under a folder per business unit. That lets you grant a platform team broad rights on `dev` while keeping `prod` tightly controlled, with one policy each instead of one per project.

Next to IAM sits the **Organization Policy Service**, which sets guardrails rather than permissions. Constraints such as allowed resource locations or a ban on creating service account keys apply to every project below the node where you set them, no matter who the users are.

<div class="callout callout-key" markdown="1">
**Key idea.** Split projects by **environment and blast radius**, not by tool. A `prod` analytics project with its own billing, quotas and access is easier to secure than one giant project where dev experiments share a quota with production dashboards.
</div>

## IAM roles and service accounts

IAM answers one question: **who** can do **what** on **which resource**. The "who" is a principal: a user, a Google group, a service account, or a federated identity. The "what" is a role, a bundle of permissions such as `bigquery.tables.getData`.

The "which resource" is where you attach the binding: organization, folder, project, or a single resource such as a dataset or bucket.

Allow policies are additive. A principal's effective access is the union of every binding on the resource and all of its ancestors. You can't remove at the project level something granted at the folder level; for that you need an IAM deny policy, which is evaluated before allow policies.

There are three kinds of roles:

| Role type | Examples | When to use |
| --- | --- | --- |
| **Basic** | Owner, Editor, Viewer | Personal sandboxes only; far too broad for production |
| **Predefined** | BigQuery Data Viewer | The default choice; maintained by Google per service |
| **Custom** | Your own permissions | When no predefined role is narrow enough |

BigQuery shows why granularity matters. Reading data and running queries are separate rights, often granted in different places:

| BigQuery role | Grants | Typical scope |
| --- | --- | --- |
| **Job User** | Run query and load jobs, billed to the project | The project analysts query from |
| **Data Viewer** | Read tables and views | A dataset |
| **Data Editor** | Create, update and delete tables | A dataset owned by a pipeline |
| **Data Owner** | Full control, including sharing | A dataset, for its owning team |

So an analyst might hold Job User on a shared "compute" project and Data Viewer on two curated datasets in a "storage" project. The query runs, and is billed, where the job runs; the data is read where it lives. Granting to a group keeps it manageable:

```bash
# Analysts may run queries here
gcloud projects \
  add-iam-policy-binding \
  acme-bi-compute \
  --member="group:bi@acme.example" \
  --role="roles/bigquery.jobUser"
```

```sql
-- Read access to one dataset
GRANT `roles/bigquery.dataViewer`
ON SCHEMA `acme-data.sales`
TO "group:bi@acme.example";
```

**Service accounts** are identities for workloads, not people. A Dataflow job, a Composer environment or a Cloud Run service runs as a service account, and that account needs exactly the roles its job requires. Three practices matter most:

- **One service account per workload.** The ingestion pipeline and the reporting job shouldn't share an identity; if one is compromised, the other isn't.
- **Avoid downloaded keys.** Attach the service account to the resource, use impersonation for humans who need to act as it, and use Workload Identity Federation for workloads outside Google Cloud.
- **Know the service agents.** Google-managed accounts (named with the project number) act on your behalf, for example when Dataflow launches workers. They need their own permissions, usually granted automatically.

<div class="callout callout-trap" markdown="1">
**Common trap.** Relying on the default Compute Engine service account. In older setups it was granted the broad Editor role automatically, so every job using it could change almost anything in the project. Create a dedicated service account with narrow roles instead.
</div>

## Regions, zones and multi-regions

Google Cloud infrastructure is organized into **regions** (independent geographic areas, such as `southamerica-west1` in Santiago) made of **zones** (isolated deployment areas within a region). Some services also offer **multi-regions** (such as `US` or `EU`) that spread data across several regions in a large geography.

Each service handles location differently, and for data services the choice is often permanent:

| Service | Location options | What to know |
| --- | --- | --- |
| **BigQuery** | Region or multi-region per dataset | Location is fixed at creation; queries run where the data is |
| **Cloud Storage** | Region, dual-region, multi-region | Fixed per bucket; choice affects availability and cost |
| **Pub/Sub** | Global service | A message storage policy can restrict where messages are stored |
| **Dataflow** | Regional jobs | Workers run in zones of the job's region |
| **Bigtable** | Clusters in zones | Add clusters in other zones or regions for replication |
| **Spanner** | Regional or multi-region configs | Multi-region trades some write latency for higher availability |

Three forces drive the decision:

1. **Data residency.** Regulations or contracts may require data to stay in a country or bloc. Enforce it with the resource locations organization policy, not just with a team agreement.
2. **Co-location.** Keep processing near storage. A Dataflow job in one region writing to a dataset in another adds latency and network egress charges.
3. **Availability.** Zonal resources fail with their zone; regional and multi-regional ones survive a zone outage. Match the level to what the business can tolerate.

<div class="callout callout-tip" markdown="1">
**Exam tip.** In BigQuery, a query can only reference datasets in one location. If a scenario mixes a dataset in `EU` with one in `us-central1`, the answer involves moving or copying data, not a clever join.
</div>

## Budgets, labels and cost visibility

A **Cloud Billing account** pays for projects. One billing account can fund many projects, but each project links to exactly one billing account at a time.

Billing has its own IAM roles, granted on the billing account rather than on projects:

- **Billing Account Administrator** manages the account and its permissions.
- **Billing Account User** can link projects to the account.
- **Billing Account Viewer** and **Costs Manager** see costs; Costs Manager also manages budgets.

Keep these separate from project roles, so an engineer who can create projects can't redirect them to a different payer.

Visibility comes from three tools that work together:

| Tool | What it does | Limits to remember |
| --- | --- | --- |
| **Budgets and alerts** | Notify at thresholds of actual or forecast spend | Alerts only; a budget never stops spending |
| **Labels** | Key-value tags on resources and BigQuery jobs | Only appear in billing data once applied; not retroactive |
| **Billing export to BigQuery** | Daily detailed cost data you can query | Must be enabled; data starts from that point |

Budgets can also publish to a Pub/Sub topic. That turns an alert into an automated response:

<figure class="diagram" markdown="0">
<ol class="flow">
<li class="step-1"><strong>Budget threshold</strong><span>Forecast spend passes 90% of the monthly amount</span></li>
<li class="step-2"><strong>Pub/Sub message</strong><span>The budget publishes a JSON notification</span></li>
<li class="step-3"><strong>Function</strong><span>A Cloud Run function reacts to the message</span></li>
<li class="stage--exam"><strong>Action</strong><span>Notify chat, pause a scheduler, or scale down</span></li>
</ol>
<figcaption class="diagram-caption">Budgets inform; any hard stop has to be built and tested by you.</figcaption>
</figure>

**Labels** are what make costs attributable. Agree on a small, enforced set (for example `team`, `env` and `pipeline`) and apply it to buckets, datasets, Dataflow jobs and Dataproc clusters. BigQuery also accepts labels on query jobs, so a scheduled transformation can be tagged with the pipeline that ran it.

With labels in place and the billing export enabled, a monthly cost-by-team report is one query:

```sql
-- Net cost per team, Dec 2026
SELECT
  (SELECT value
   FROM UNNEST(labels)
   WHERE key = 'team') AS team,
  service.description AS svc,
  ROUND(SUM(cost) + SUM(IFNULL(
    (SELECT SUM(c.amount)
     FROM UNNEST(credits) c),
    0)), 2) AS net_cost
-- your export table name
FROM billing.gcp_billing_export_v1_X
WHERE invoice.month = '202612'
GROUP BY team, svc
ORDER BY net_cost DESC;
```

For BigQuery specifically, add guardrails that act before the bill arrives: custom quotas that cap query bytes per day for a project or user, and a maximum bytes billed setting on expensive scheduled queries. Pricing models and quota defaults change, so check the current BigQuery pricing and quotas pages rather than relying on remembered numbers. Day 5 covers BigQuery pricing in depth.

<div class="callout callout-trap" markdown="1">
**Common trap.** Treating a budget as a spending cap. A runaway query or a pipeline stuck in a retry loop keeps billing after the alert email goes out. Real limits come from quotas, maximum bytes billed, and automation you've tested.
</div>

## An end-to-end example

Imagine Cordillera Freight, a mid-size logistics company in Chile, setting up its first analytics platform. Shipment data must stay in Chile, a small platform team runs pipelines, and finance wants cost per team every month. Here's a layout that meets those needs:

<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Organization</p>
<span class="arch-box">Company domain</span>
<span class="arch-box">Location policy: Santiago region only</span>
</div>
<div class="arch-col stage--foundations">
<p class="arch-head">Folders</p>
<span class="arch-box">data-dev</span>
<span class="arch-box">data-prod</span>
</div>
<div class="arch-col stage--storage">
<p class="arch-head">Prod projects</p>
<span class="arch-box">data-ingest-prod</span>
<span class="arch-box">data-lake-prod</span>
<span class="arch-box">bi-compute-prod</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Identities</p>
<span class="arch-box">sa-ingest: Pub/Sub, Dataflow</span>
<span class="arch-box">sa-transform: Dataform</span>
<span class="arch-box">group: analysts</span>
</div>
<div class="arch-col stage--exam">
<p class="arch-head">Cost controls</p>
<span class="arch-box">Budgets per project</span>
<span class="arch-box">Labels: team, env, pipeline</span>
<span class="arch-box">Billing export</span>
</div>
</div>
<figcaption class="diagram-caption">Each column is one layer of setup: hierarchy, then identity, then cost.</figcaption>
</figure>

1. **Hierarchy.** Two folders, `data-dev` and `data-prod`. The platform team gets broad roles on `data-dev`; on `data-prod`, people mostly read, and changes go through deployment pipelines.
2. **Residency.** The resource locations constraint on the organization limits new resources to the Santiago region, so nobody can create a dataset in `US` by accident.
3. **Project split.** Ingestion, the lake (Cloud Storage and BigQuery datasets) and BI queries live in separate projects. Analysts run queries in `bi-compute-prod`, so their usage shows up apart from pipeline costs.
4. **Identity.** Each pipeline runs as its own service account with predefined roles on specific datasets and topics. No service account keys exist; a key-creation ban is enforced by organization policy.
5. **Cost.** Every project has a budget with alerts at 50%, 90% and 100% of forecast. Labels are applied by the deployment templates, and the billing export feeds a monthly Looker Studio report for finance.

None of this needs a big team. It's an afternoon of setup that saves weeks of cleanup later.

## How this maps to the PDE exam

Hierarchy, IAM and billing rarely appear as a topic on their own, but they show up inside many scenarios: choosing the narrowest role that still works, picking a dataset location that satisfies residency, separating environments, or attributing costs to teams.

The exam consistently favors **least privilege**, **predefined roles over basic roles**, **groups over individual users**, and **policies enforced centrally** over manual conventions. Check the official exam guide for the current domain wording.

| Scenario signal | What it points to |
| --- | --- |
| "Data must not leave the country" | Regional locations plus a location org policy |
| "Analysts should only see curated data" | Dataset-level Data Viewer, Job User where they query |
| "A pipeline needs to write to BigQuery" | A dedicated service account with Data Editor on one dataset |
| "Finance wants costs by department" | Labels and billing export to BigQuery |

## Key takeaways

- Policies flow down the **org, folder and project** tree and add up.
- Grant **predefined roles to groups**, on the narrowest resource.
- One **service account per workload**, with no downloaded keys.
- Data **locations** are often permanent; enforce residency by policy.
- **Budgets alert, they don't cap**; quotas and labels give control.

## Tomorrow

Day 3 goes into **Cloud Storage as the foundation of a data lake**: buckets and locations, storage classes, lifecycle rules, access control, and the file formats that make analytics fast.
