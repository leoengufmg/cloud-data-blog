# UX/UI review checklist

Every article is reviewed against this list by a reviewer that did not write it, using the desktop and mobile screenshots from `tools/preview.py`. The article is approved only when every **must** item passes.

## Must pass

1. **No quiz content.** No multiple-choice questions, answer options, "check yourself" blocks or practice sets.
2. **Components render as designed.** Every flow, architecture diagram, callout and table looks like the ones in the Day 1 article: no raw HTML or Markdown visible as text, no stray `<p>` gaps inside diagram boxes, no broken or empty boxes.
3. **Diagrams are readable.** Box labels are legible at desktop width without zooming; no box text wraps to more than 4 lines; on mobile, diagrams stack vertically and nothing is cut off.
4. **No horizontal overflow on mobile** (390 px), except inside tables, which may scroll.
5. **Tables are scannable.** At most 5 columns; cells are short phrases, not paragraphs; service names in the first column are bold.
6. **No walls of text.** No paragraph longer than about 5 lines at desktop width; every `##` section contains at least one visual element (table, diagram, code block or callout).
7. **Clear hierarchy.** One `##` per roadmap topic, plus the worked example, exam mapping, key takeaways and tomorrow sections; headings are short and descriptive.
8. **Callouts are sparing.** At most one per section, and never two in a row.
9. **Consistent with Day 1** in tone, spacing and component choices.

## Should pass

- Opening paragraph explains the theme in 3 to 5 sentences.
- Key takeaways are 4 to 6 bullets, each one line at desktop width.
- Code and config snippets are short (under about 20 lines) and commented where useful.

## How to report

List each must item as PASS or FAIL with a one-line reason. For every FAIL, say exactly what to change (which section, which element). End with **APPROVED** or **CHANGES REQUIRED**.
