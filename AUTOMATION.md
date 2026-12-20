# Daily publishing guide

This file is the spec the daily scheduled task follows. Edit it to change how articles are written.

## Series: GCP Professional Data Engineer in 30 days

- The plan lives in `_data/pde_roadmap.yml`: per day, `lesson` is the article's theme and `topics` are the subtopics it must cover.
- Each run publishes **one series day**: a single in-depth **article** on that day's theme, opened as a **pull request** for review. Merging the PR publishes it.
- Day 1 (`_posts/2026-12-16-pde-day01-gcp-data-landscape.md`) is the reference for tone, depth, structure and components. Read it before writing.

### What the articles are, and are not

- They **are** technical articles: one theme, explained topic by topic, with diagrams, comparison tables, decision tables and real-world examples. Think of a senior engineer's reference guide.
- They are **not** quizzes. **No multiple-choice questions, no answer options, no "check yourself" blocks, no practice sets.** Exam relevance is conveyed with short exam-tip callouts and the "How this maps to the exam" notes, never with questions.

### Which day is next

Next day = 1 + the highest `series_day` found in either:
- posts in `_posts/` on `main`, or
- open pull requests whose branch is named `pde-day-NN`.

If a branch or PR for the next day already exists, do nothing. If day 30 is done, do nothing.

### Files to create

Branch: `pde-day-NN` (two digits) from `main`. In one commit add:

1. `_posts/YYYY-MM-DD-pde-dayNN-<slug>.md`: the article.
2. `linkedin/pde-day-NN.md`: the LinkedIn version (not published on the site).

`YYYY-MM-DD` = the run date in America/Santiago.

Front matter:

```yaml
---
layout: post
title: "<the day's theme as a clear, specific title; no 'Day NN' prefix, the layout shows the day>"
description: "<one or two sentences, under 220 characters, on what the article explains>"
date: YYYY-MM-DD 07:00:00 -0300
lang: en
categories: [en]
series: gcp-pde
series_day: NN          # plain number, e.g. 2
domains: [<exam domain names this day covers>]
tags: [gcp, data-engineering, certification]
---
```

### Article structure (1,800 to 2,800 words)

1. **Opening paragraph** (no heading): what the theme is, why it matters on real data platforms, and what the article covers. Then `<!--more-->`.
2. **One `##` section per topic** in the roadmap's `topics`, in a logical order (4 to 6 sections). Each section:
   - explains the topic plainly, from the basics to the details that matter in production;
   - includes at least one concrete element: a comparison or decision table, a config or code snippet, a diagram, or a worked example;
   - uses a callout where it adds value (key idea, exam tip or common trap), at most one per section.
3. **A worked example** section (`## An end-to-end example` or a more specific title) when the theme allows: a realistic company scenario showing how the pieces fit, ideally with an `arch` diagram.
4. **`## How this maps to the PDE exam`**: one short paragraph, optionally a small table, on how the theme shows up in the exam. No questions.
5. **`## Key takeaways`**: 4 to 6 bullet points.
6. **`## Tomorrow`**: one or two sentences previewing the next day's theme.

Recap and case-study days (7, 14, 21, 28) are long worked examples that connect the previous days' themes into one design. Days 29 and 30 are reference articles (decision guide, exam strategy), still with no questions.

### Components (copy the markup exactly)

Callouts (`callout-key`, `callout-tip` or `callout-trap`):

```html
<div class="callout callout-tip" markdown="1">
**Exam tip.** Text.
</div>
```

Labels: `**Key idea.**`, `**Exam tip.**`, `**Common trap.**`

Flow diagram (a linear sequence of 3 to 6 steps). Add `class="stage--ingest"` (or foundations, storage, advanced, exam) to an `li` to color it, or `step-1`, `step-2`, `step-3` for a muted-to-accent progression:

```html
<figure class="diagram" markdown="0">
<ol class="flow">
<li><strong>Step</strong><span>Short description</span></li>
<li><strong>Step</strong><span>Short description</span></li>
</ol>
<figcaption class="diagram-caption">One sentence on how to read it.</figcaption>
</figure>
```

Architecture diagram (columns left to right, 3 to 6 columns, 1 to 4 boxes each; keep the column order consistent with any lifecycle flow in the same article):

```html
<figure class="diagram" markdown="0">
<div class="arch">
<div class="arch-col">
<p class="arch-head">Sources</p>
<span class="arch-box">Web and app events</span>
</div>
<div class="arch-col stage--ingest">
<p class="arch-head">Ingest</p>
<span class="arch-box">Pub/Sub</span>
</div>
</div>
<figcaption class="diagram-caption">One sentence on how to read it.</figcaption>
</figure>
```

For diagrams that branch, use a fenced `mermaid` code block (`flowchart LR` or `TD`, at most 8 nodes, short labels), followed by `<p class="diagram-caption">…</p>`.

Always keep `markdown="0"` on `<figure class="diagram">`: it tells Jekyll to leave the diagram's HTML untouched, so it renders exactly as designed. Keep flow box descriptions under about 60 characters.

Tables: standard Markdown tables, at most 5 columns, short phrases in cells. Put the service in the first column, in bold.

### Writing rules

- English, clear and direct, short paragraphs, no hype. Write like a senior data engineer explaining to a colleague.
- All examples and scenarios are **original**. Never copy or paraphrase questions from real exams, exam dumps or paid practice tests, and never reproduce text from Google documentation or other sources.
- Only state facts about Google Cloud you are confident are current. If something may have changed (prices, quotas, product names, exam format), say so and point to the official docs.
- Do not invent statistics or quotes.
- Don't describe diagrams by direction ("to the right"); on mobile they stack vertically.

### UX/UI review (required before opening the PR)

1. Render a preview: `pip install markdown pyyaml playwright` (and `python -m playwright install chromium` if needed), then `python3 tools/preview.py _posts/<file>.md --out /tmp/preview`. It writes desktop and mobile screenshots.
2. Ask a **separate reviewer agent** (one that did not write the article) to review the screenshots and the source against `tools/UX_REVIEW.md`.
3. Fix every FAIL, re-render, and review again. At most 3 rounds.
4. Open the PR only when the reviewer answers **APPROVED**. Put a short summary of the review in the PR body.

### Pull request

- Title: `PDE Day NN: <article title>`
- Body: a 2-line summary, a `## UX review` section (verdict and what was fixed), then a `## LinkedIn` section with the full LinkedIn text, ready to copy.

### LinkedIn text

120 to 220 words: a hook line, 3 to 5 short takeaways (use → as bullets), a question to readers, the link `https://leoengufmg.github.io/cloud-data-blog/gcp-pde-30-days/`, and 3 to 5 hashtags.

## Series: GPU Programming for LLM Training in 30 days

Same process as the PDE series, with these differences. The daily scheduled task for the PDE series does not publish this series; it needs its own run.

- Plan: `_data/gpu_roadmap.yml` (`lesson`, `topics`, and `lab` = the day's hands-on exercise). Series id: `gpu-llm`.
- Branch `gpu-day-NN`; files `_posts/YYYY-MM-DD-gpu-dayNN-<slug>.md` and `linkedin/gpu-day-NN.md`. Next day = 1 + highest `series_day` among `gpu-llm` posts on `main` or open PRs on `gpu-day-NN` branches.
- Front matter: `series: gpu-llm`, `domains: [<stage name>]`, `tags: [gpu, cuda, llm]`.
- The lab code lives in `labs/gpu-llm/` (excluded from the Jekyll build). Code snippets in articles must compile and match the lab files.
- Replace `## How this maps to the PDE exam` with two sections:
  - `## Lab`: what to build, which file in `labs/gpu-llm/` to open, how to run it (Colab/Kaggle T4 is fine), and what result to expect. Link to the file on GitHub.
  - `## How this comes up in interviews`: one short paragraph on how the theme is discussed in GPU programming interviews. No questions.
- Callout label `**Interview tip.**` replaces `**Exam tip.**` (same `callout-tip` class).
- Only state facts about GPUs and APIs you are confident are current; point to NVIDIA, W3C WebGPU or Khronos docs when something may have changed.
- PR title: `GPU Day NN: <article title>`. LinkedIn link: `https://leoengufmg.github.io/cloud-data-blog/gpu-llm-30-days/`.

## Series: minigpt.cu, a GPT from scratch in CUDA (daily build, auto-merge)

An open-source project built in public: one feature a day, each shipped as code + tests + article + LinkedIn text, **merged and published without human approval only after three independent reviewer agents approve**. Project code lives in `projects/minigpt-cuda/` (excluded from the Jekyll build). Read `projects/minigpt-cuda/README.md` and `CONTRIBUTING.md` before starting.

### Which day is next

Next day = 1 + the highest `series_day` among posts with `series: minigpt-cuda` on `main`. Before starting it, handle unfinished work for that day:

- **Branch `minigpt-day-NN` exists with no PR** (an earlier run crashed): continue on that branch.
- **Open PR whose body starts with `NEEDS FIXES`**: continue it (fix the findings, run the whole gate again). Count attempts in the PR body (`Attempt: K`). After 3 failed attempts, stop, leave it as a draft and report that it needs human help; do not start later days.
- **Open non-draft PR that is not merged** (CI failed, conflict, earlier run stopped): fix it if possible and run the gate; otherwise convert it to a draft starting with `NEEDS FIXES` and report.
- Never start day N+1 while day N is unmerged.

If the day is not in `_data/minigpt_roadmap.yml`, do nothing and report that the roadmap needs new days. When a carried-over PR is finished on a later date, rename the post file and its `date` to the merge date.

### Scope (allowlist)

A run may only add or change: `projects/minigpt-cuda/**` (except `tools/cuda-check.sh`), `_posts/*-minigpt-day*`, and `linkedin/minigpt-day-*.md`. It must never change `.github/`, `AUTOMATION.md`, `_layouts/`, `_includes/`, `_data/`, `_config.yml`, `tools/` or `projects/minigpt-cuda/tools/cuda-check.sh`. If the feature seems to need one of those, stop and report instead. Reviewer agents are read-only: they must not edit files.

### What one run produces

Branch `minigpt-day-NN` from `main`, one PR, containing:

1. **The feature** in `projects/minigpt-cuda/`, meeting the roadmap day's `acceptance` exactly, following `CONTRIBUTING.md`. Kernels + CPU reference + tests (+ bench when relevant). Add the line to `CHANGELOG.md`.
2. **The article** `_posts/YYYY-MM-DD-minigpt-dayNN-<slug>.md` (run date in America/Santiago).
3. **The LinkedIn text** `linkedin/minigpt-day-NN.md`.

Front matter:

```yaml
---
layout: post
title: "<the feature as a clear title; no 'Day NN' prefix>"
description: "<one or two sentences, under 220 characters>"
date: YYYY-MM-DD 07:00:00 -0300
lang: en
categories: [en]
series: minigpt-cuda
series_day: NN
domains: [<stage name from tracks.yml>]
tags: [cuda, gpu, llm, open-source]
---
```

### Article structure (1,200 to 2,200 words, English)

1. Opening paragraph (no heading): what feature ships today, why a GPT needs it, what the reader will learn. Then `<!--more-->`.
2. One `##` section per roadmap topic (3 to 6), each with at least one concrete element: a code excerpt **copied from the files in this PR** (under ~25 lines, with the file path above it), a table, a diagram (same components as the other series) or a worked example. At most one callout per section (`**Key idea.**`, `**Common trap.**`, `**Performance note.**`).
3. `## How it's tested`: the CPU reference, the test cases and tolerances, as a short table.
4. `## Run it yourself`: exact commands for Colab/Kaggle (T4) from a fresh notebook: clone, `cd projects/minigpt-cuda`, build, run the day's test/bench. Describe what the output looks like (PASS/FAIL lines; for benchmarks, which numbers to look at) and say plainly that the code was compiled and reviewed but not yet run on a GPU by the pipeline — never invented values, never "verified" claims.
5. `## Key takeaways`: 4 to 6 bullets.
6. `## Next`: one or two sentences on the next roadmap day.

Writing rules: same as the other series (clear, no hype, original, no invented numbers). Link to the code on GitHub with `https://github.com/leoengufmg/cloud-data-blog/blob/main/projects/minigpt-cuda/<path>`. **Never claim performance or test results that were not measured on a real GPU**; the workspace has no GPU, so describe what the reader should measure.

### LinkedIn text

120 to 220 words: hook, 3 to 5 takeaways (→ bullets), a question to readers, the link `https://leoengufmg.github.io/cloud-data-blog/minigpt-cuda/`, and hashtags (#CUDA #GPU #LLM #OpenSource plus one or two).

### Verification before review

1. `bash projects/minigpt-cuda/tools/cuda-check.sh` → every file `OK` (compiles host code and device code to PTX for sm_75/sm_86 with clang + NVIDIA headers; no GPU needed). Save the output.
2. `python3 tools/preview.py _posts/<file>.md --out /tmp/preview` (install `markdown pyyaml playwright` and chromium if needed).
3. Check that every code excerpt in the article appears verbatim in the PR's files.

If any verification step cannot be made to pass, treat it as not approved and follow the draft path below.

### Review gate (required; this is what replaces human approval)

Spawn **three separate reviewer agents**, none of which wrote the work, in parallel. Give each the paths it needs and ask for PASS/FAIL per item and a final **APPROVED** or **CHANGES REQUIRED**.

1. **CUDA code reviewer.** Reviews the diff under `projects/minigpt-cuda/` and the `cuda-check.sh` output against the roadmap `acceptance` and `CONTRIBUTING.md`. Must check: acceptance fully met and nothing out of scope; index math and bounds checks (sizes not multiple of block size); race conditions and `__syncthreads` placement (never in divergent branches); shared-memory sizing and bank conflicts; atomics correctness; numerical stability (max-subtraction, FP32 accumulation, overflow); CUDA error checks after calls and launches; memory leaks/ownership; CPU reference is an independent, simple implementation (not a copy of the kernel's tricks); tests cover edge cases and tolerances are justified; code builds via the CMake globs; any change to `CMakeLists.txt` is required by the acceptance and does not drop tests or targets; no results claimed without a GPU.
2. **Technical article reviewer.** Reviews the post and LinkedIn text: technical accuracy of every statement about CUDA/GPUs/transformers; math and derivations correct; code excerpts verbatim from the PR files; commands in "Run it yourself" match the repo layout and CMake targets; no invented numbers; follows the structure above; LinkedIn length and link.
3. **UX reviewer.** Reviews the preview screenshots and source against `tools/UX_REVIEW.md` (for this series, the required sections are the ones listed above instead of exam/lab sections; `Performance note.` is a valid callout label).

Fix every FAIL, re-run verification, and send the changes back to the **same** reviewers. At most 3 rounds.

### Merge and publish

- **All three APPROVED** → open the PR (title `minigpt.cu Day NN: <title>`; body: 2-line summary, a line stating "Compiled and reviewed; not run on a GPU", `## Reviews` with each reviewer's verdict and what was fixed, `## Compile check` with the output, `## LinkedIn` with the full text). If `.github/workflows/minigpt-cuda.yml` exists on `main`, wait for its **`minigpt.cu build`** check on the PR (real nvcc build; poll check runs for up to ~15 minutes) and merge only when it has **succeeded**; if it fails, fix and re-run the gate (counts as a round), and if it is still failing or never starts, use the draft path. Without that workflow, the `cuda-check.sh` result is the compile gate. Then **squash-merge into `main`**. Merging publishes the article. Report the merged PR and the article URL.
- **Any reviewer not APPROVED after 3 rounds** → open the PR as a **draft**, start its body with `NEEDS FIXES`, list the open findings, do **not** merge, and report it. The next run continues this PR before starting a new day.
- Never merge any other PR, never force-push, never modify files of other series, and never edit `main` directly.

## Adding a new track

1. Add the track to `_data/tracks.yml` (id, name, short, provider, status, days, url, roadmap, summary, stages).
2. Add its day-by-day plan as `_data/<roadmap>.yml`, with the same fields as `pde_roadmap.yml` (day, stage, level, lesson, topics).
3. Add a page like `gcp-pde-30-days.html` with `layout: track`, `track: <id>` and a `permalink` matching the track's `url`.
4. Articles for the track use `series: <id>` in their front matter.
5. Set `status: active` when it starts publishing, `done` when every day is out.

## Languages

English is primary. Spanish (`es`), Portuguese (`pt`) and Chinese (`zh`) versions come later, as translations of merged English articles with `lang` and `categories` set to the language code.
