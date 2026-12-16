---
layout: default
title: Home
---

<div class="home">
  <h1 class="page-heading">Data engineering, explained in practice</h1>

  <p>Hands-on notes on data engineering, cloud and AI. Right now I'm publishing
  <a href="{{ '/gcp-pde-30-days/' | relative_url }}">GCP Professional Data Engineer in 30 days</a>:
  two posts a day, from the basics to exam-ready.</p>

  <h2 class="post-list-heading">Latest posts</h2>
  {% assign posts = site.posts | where: "lang", "en" %}
  <ul class="post-list">
    {% for post in posts %}
    <li>
      <span class="post-meta">{{ post.date | date: "%b %-d, %Y" }}{% if post.series_day %} · Day {{ post.series_day }}{% endif %}</span>
      <h3><a class="post-link" href="{{ post.url | relative_url }}">{{ post.title | escape }}</a></h3>
      {% if post.description %}<p>{{ post.description }}</p>{% endif %}
    </li>
    {% endfor %}
  </ul>

  <p class="rss-subscribe">Subscribe <a href="{{ '/feed.xml' | relative_url }}">via RSS</a></p>
</div>
