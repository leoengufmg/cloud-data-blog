# Daily publishing guide

This file is the spec the daily scheduled task follows. Edit it to change how guides are written.

## Series: GCP Professional Data Engineer in 30 days

- The plan lives in `_data/pde_roadmap.yml`: per day, `lesson` is the guide's topic and `practice` is the focus of its practice set.
- Each run publishes **one series day**: a single study guide that teaches the topic and tests it as it goes, opened as a **pull request** for review. Merging the PR publishes it.
- Day 1 (`_posts/2026-12-16-pde-day01-how-the-exam-thinks.md`) is the reference for tone, structure and components. Read it before writing.

### Which day is next

Next day = 1 + the highest `series_day` found in either:
- posts in `_posts/` on `main`, or
- open pull requests whose branch is named `pde-day-NN`.

If a branch or PR for the next day already exists, do nothing. If day 30 is done, do nothing.

### Files to create

Branch: `pde-day-NN` (two digits) from `main`. In one commit add:

1. `_posts/YYYY-MM-DD-pde-dayNN-<slug>.md`: the guide.
2. `linkedin/pde-day-NN.md`: the LinkedIn version (not published on the site).

`YYYY-MM-DD` = the run date in America/Santiago.

Front matter:

```yaml
---
layout: post
title: "<a clear, specific title; no 'Day NN' prefix, the layout shows the day>"
description: "<one or two sentences, under 200 characters, that say what the reader will be able to do>"
date: YYYY-MM-DD 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: NN          # plain number, e.g. 2
domains: [<exam domain names this day covers>]
tags: [gcp, data-engineering, certification]
---
```

### Guide structure (1,800 to 2,800 words)

1. **Opening paragraph** (no heading): what this day covers and why it matters on real data platforms. Then `<!--more-->`.
2. **3 to 5 `##` sections**, each teaching one idea. Each section has:
   - plain explanation with one concrete example (a small table, a config or code snippet, or a worked scenario);
   - at least one visual: a decision table, a `flow` diagram or a comparison table;
   - one callout where useful (key idea, exam tip or common trap);
   - ends with **one Check yourself question** about that section, whose answer links back to the section's anchor.
3. **`## Practice set`**: 5 to 8 exam-style questions on the day's `practice` focus (15 on recap days 7, 14, 21; 25 per day on days 29 and 30). Each answer explains why the right option wins, why the others lose, and links to the section that teaches it.
4. **`## Tomorrow`**: one or two sentences previewing the next day.

### Components (copy the markup exactly)

Callouts (`callout-key`, `callout-tip` or `callout-trap`):

```html
<div class="callout callout-tip" markdown="1">
**Exam tip.** Text.
</div>
```

Labels: `**Key idea.**`, `**Exam tip.**`, `**Common trap.**`

Check yourself / practice question:

```html
<div class="check" markdown="1">
**Check yourself.** Question text?

- A. Option
- B. Option
- C. Option
- D. Option

<details markdown="1">
<summary>Show answer</summary>

**B.** Why B is right and why the others are wrong. Revisit [Section title](#section-anchor).
</details>
</div>
```

In the practice set, start the question with `**1.**`, `**2.**` and so on instead of `**Check yourself.**`.

Flow diagram (a linear sequence of 3 to 6 steps):

```html
<figure class="diagram">
<ol class="flow">
<li><strong>Step</strong><span>Short description</span></li>
<li><strong>Step</strong><span>Short description</span></li>
</ol>
<figcaption class="diagram-caption">One sentence on how to read it.</figcaption>
</figure>
```

For diagrams that branch, use a fenced `mermaid` code block (`flowchart LR` or `TD`, at most 8 nodes, short labels), followed by `<p class="diagram-caption">…</p>`.

Section anchors are the heading in lowercase with spaces as hyphens and punctuation removed, e.g. `## The decision lens: signals in the scenario` → `#the-decision-lens-signals-in-the-scenario`.

### Writing rules

- English, clear and direct, short paragraphs, no hype. Write like a senior data engineer explaining to a colleague.
- All questions, scenarios and examples are **original**. Never copy or paraphrase questions from real exams, exam dumps or paid practice tests, and never reproduce text from Google documentation or other sources.
- Only state facts about Google Cloud you are confident are current. If something may have changed (prices, quotas, product names, exam format), say so and point to the official docs.
- Do not invent statistics or quotes.

### Pull request

- Title: `PDE Day NN: <guide title>`
- Body: a 2-line summary, then a `## LinkedIn` section with the full LinkedIn text, ready to copy.

### LinkedIn text

120 to 220 words: a hook line, 3 to 5 short takeaways (use → as bullets), a question to readers, the link `https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/`, and 3 to 5 hashtags.

## Adding a new track

1. Add the track to `_data/tracks.yml` (id, name, short, provider, status, days, url, roadmap, summary, stages).
2. Add its day-by-day plan as `_data/<roadmap>.yml`, with the same fields as `pde_roadmap.yml` (day, stage, level, lesson, practice).
3. Add a page like `gcp-pde-30-days.html` with `layout: track`, `track: <id>` and a `permalink` matching the track's `url`.
4. Guides for the track use `series: <id>` in their front matter.
5. Set `status: active` when it starts publishing, `done` when every day is out.

## Languages

English is primary. Spanish (`es`), Portuguese (`pt`) and Chinese (`zh`) versions come later, as translations of merged English guides with `lang` and `categories` set to the language code.
