---
layout: default
title: GCP Professional Data Engineer in 30 days
permalink: /gcp-pde-30-days/
description: A 30-day study guide from Google Cloud basics to exam-ready for the Professional Data Engineer certification.
body_class: series
---
{% assign series = site.posts | where: "series", "gcp-pde" | where: "lang", "en" %}

<section class="series-hero">
  <div class="wrap">
    <h1>GCP Professional Data Engineer in 30 days</h1>
    <p class="lead">Five stages, thirty guides. Each day teaches one topic and tests it with original exam-style questions. Topics follow the domains of the official exam guide; always confirm the current format on Google Cloud's certification page.</p>
    {% include pipeline.html %}
  </div>
</section>

<div class="wrap series-stages">
  {% for s in site.stages %}
  <section class="series-stage stage--{{ s.id }}" id="{{ s.id }}">
    <header>
      <h2>{{ s.name }}</h2>
      <p>Days {{ s.days }}</p>
    </header>
    <ol class="series-days">
      {% assign days = site.data.pde_roadmap | where: "stage", s.id %}
      {% for d in days %}
      {% assign p = series | where: "series_day", d.day | first %}
      <li class="series-day{% if p %} is-live{% endif %}">
        <span class="series-day-num">{{ d.day }}</span>
        <div>
          {% if p %}<a href="{{ p.url | relative_url }}">{{ p.title }}</a>{% else %}<span class="series-day-title">{{ d.lesson }}</span>{% endif %}
          <p>Practice: {{ d.practice }}</p>
        </div>
        <span class="series-day-state">{% if p %}Read{% else %}Coming soon{% endif %}</span>
      </li>
      {% endfor %}
    </ol>
  </section>
  {% endfor %}
</div>
