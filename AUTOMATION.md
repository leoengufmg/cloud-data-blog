# Daily publishing guide

This file is the spec the daily scheduled task follows. Edit it to change how posts are written.

## Series: GCP Professional Data Engineer in 30 days

- The plan lives in `_data/pde_roadmap.yml` (30 days, a lesson and a practice post per day).
- Each run publishes **one series day** (two posts) as a **pull request** for review. Merging the PR publishes it.

### Which day is next

Next day = 1 + the highest `series_day` found in either:
- posts in `_posts/` on `main`, or
- open pull requests whose branch is named `pde-day-NN`.

If a branch or PR for the next day already exists, do nothing. If day 30 is done, do nothing.

### Files to create

Branch: `pde-day-NN` (two digits) from `main`. In one commit add:

1. `_posts/YYYY-MM-DD-pde-dayNN-lesson-<slug>.md`
2. `_posts/YYYY-MM-DD-pde-dayNN-practice-<slug>.md`
3. `linkedin/pde-day-NN.md`: the LinkedIn version (not published on the site).

`YYYY-MM-DD` = the run date in America/Santiago.

Front matter for both posts:

```yaml
---
layout: post
title: "Day NN · <title>"
description: "<one sentence, under 160 characters>"
date: YYYY-MM-DD 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: NN
post_type: lesson   # or practice
tags: [gcp, data-engineering, certification]
---
```

Use `series_day` as a plain number (1, 2, ... 30). Put `<!--more-->` after the first paragraph.

### Lesson post structure (700 to 1,100 words)

1. **Why it matters**: the problem this solves, in 2 to 3 sentences.
2. **The essentials**: key concepts, with one concrete example (code, config or a small table when useful).
3. **When to use it, and when not to**: comparison with alternatives, which is what the exam tests most.
4. **Exam tips**: 3 to 5 bullet points on how this shows up in questions.
5. **Tomorrow**: one line previewing the next day, linking to `{{ '/gcp-pde-30-days/' | relative_url }}`.

### Practice post structure (500 to 900 words)

Exam-style scenarios: a short business situation, four options, then the answer with why each wrong option is wrong. Questions first, answers in a separate section below. Recap days use 15 questions; mock exam days use 25.

### Writing rules

- English, clear and direct, short paragraphs, no hype.
- All questions and scenarios are **original**. Never copy or paraphrase questions from real exams, exam dumps or paid practice tests.
- Only state facts about Google Cloud you are confident are current. If something may have changed (prices, quotas, product names, exam format), say so and point to the official docs.
- Do not invent statistics or quotes.

### Pull request

- Title: `PDE Day NN: <lesson title>`
- Body: a 2-line summary, then a `## LinkedIn` section with the full LinkedIn text, ready to copy.

### LinkedIn text

120 to 220 words: a hook line, 3 to 5 short takeaways (use → as bullets), a question to readers, the link `https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/`, and 3 to 5 hashtags.

## Languages

English is primary. Spanish (`es`), Portuguese (`pt`) and Chinese (`zh`) versions come later, as translations of merged English posts with `lang` and `categories` set to the language code.
