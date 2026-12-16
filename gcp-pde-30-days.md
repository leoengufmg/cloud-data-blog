---
layout: page
title: GCP PDE in 30 days
permalink: /gcp-pde-30-days/
description: A 30-day path from Google Cloud basics to the Professional Data Engineer exam, two posts a day.
---

A 30-day path from Google Cloud fundamentals to exam-ready for the **Professional Data Engineer** certification. Each day has two posts: a **lesson** that teaches the topic and a **practice** post that applies it to an exam-style scenario.

Topics follow the domains of the official exam guide. Always confirm the current exam format and topics on Google Cloud's official certification page.

{% assign series = site.posts | where: "series", "gcp-pde" | where: "lang", "en" %}

| Day | Level | Lesson | Practice |
| --- | --- | --- | --- |
{% for d in site.data.pde_roadmap %}{% assign lesson = series | where: "series_day", d.day | where: "post_type", "lesson" | first %}{% assign practice = series | where: "series_day", d.day | where: "post_type", "practice" | first %}| {{ d.day }} | {{ d.level }} | {% if lesson %}[{{ d.lesson }}]({{ lesson.url | relative_url }}){% else %}{{ d.lesson }}{% endif %} | {% if practice %}[{{ d.practice }}]({{ practice.url | relative_url }}){% else %}{{ d.practice }}{% endif %} |
{% endfor %}

Topics without a link are coming soon.
