# Story brief: "The story of the refactor" (read this first, whole)

You are writing one or two chapters of a narrative history of a large refactor of the T3Toolbox library,
as static HTML pages in `/home/nick/repos/T3Toolbox/dev/refactor/story/`.

## Who reads it, and what it is for

The maintainer, Nick: a mathematician who designed the library and directed the refactor over three
weeks, mostly through AI agents. The working notes grew to about 2,500 files and he can no longer hold
the whole in his head. He wants to read the story of what happened, in order, to remember it and to see
its shape. Later readers: collaborators and new agents who were not there.

So this is a true account, told as a story: what was the situation, what was tried, what was decided and
why, what went wrong, what was learned, what it led to. It covers the planning as much as the building.
It is not a changelog and not a list of files. The reference documents (a separate set, in
`dev/refactor/*.md`) hold the complete facts; the story's job is to make the sequence and the reasons
understandable, so choose what carries the story and leave the rest.

## Sources

Survey agents have read all the notes. Their reports are in
`/home/nick/repos/T3Toolbox/dev/consolidation_work/survey/` (27 files; each has sections 1 Inventory,
2 What was done, 3 The design as it stands, 4 Decisions, 5 Open items, 6 Story material, 7 Doubts).
Your prompt names the reports for your chapters. Sections 2 and 6 are your main material; section 3 gives
you the ideas to explain. Go to the original notes under `/home/nick/repos/T3Toolbox/dev/graded_messages/`,
`dev/howdoi/`, `dev/validator/` when you need a passage in full (a quotation of the maintainer, the
reasoning behind a turn), and to the code under `t3toolbox/` to check a name.

## Truth

- Everything you state must be in the sources. Dates, counts, commit hashes, durations: only as recorded.
  If the sources disagree, say what each says or leave the detail out. Never fill a gap with a plausible
  guess, and never invent a quotation. Quotations of the maintainer are verbatim, with their date.
- Be fair to what happened. The refactor produced a great deal that is good, and it also went wrong in
  ways the maintainer has named himself (over-complication late in long arcs; rules followed without
  their purpose; tentative agreements hardened into law; a process that only ever added requirements).
  Tell both plainly. No drama, no blame, no cheerleading.
- Distinguish who did what: the maintainer; the orchestrator (an AI session that ran the work and made
  many of the decisions); the implementer and reviewer agents.

## Writing

- Narrative prose, in your own natural voice: clear, concrete, unhurried, brief. Past tense. Short
  paragraphs. A reader should want to keep reading.
- Explain every idea the first time it appears, in plain words, as you would to a mathematician who has
  not seen this code: what a Tucker tensor train is can be assumed; what "the engine", "a jet", "a
  kind", "padding", "the gate", "a slice" mean here cannot. One or two sentences each, in the flow.
- Use the refactor's labels (P4a, K5, M2, G2, "junk in, clean out") only after saying what the thing is.
- Mathematics in plain HTML and Unicode (`J: X → Y′`, `½‖ω⊙r‖²`, subscripts with `<sub>`). No external
  scripts, fonts or images: the pages must work offline from the file system. A small inline SVG diagram
  is welcome where a picture explains better than words (a timeline, the shape of a data flow); keep it
  simple and use `currentColor` so it works in light and dark.
- Length: about 1,500 to 3,000 words a chapter, by what the chapter needs.

## The page

Every page uses the shared stylesheet `style.css` (already written; read it:
`/home/nick/repos/T3Toolbox/dev/refactor/story/style.css`) and this skeleton. Do not add inline styles
or a `<style>` block except inside an SVG.

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CHAPTER TITLE · The story of the refactor</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<header class="page">
  <nav class="top"><a href="index.html">The story of the refactor</a><span>Chapter N of 9</span></nav>
  <p class="kicker">Chapter N · DATES COVERED</p>
  <h1>CHAPTER TITLE</h1>
  <p class="lede">One or two sentences saying what this chapter tells.</p>
</header>
<main>
  <h2>...</h2>
  <p>...</p>
</main>
<footer class="page">
  <nav class="pager">
    <a href="PREVIOUS.html"><span>Previous</span>PREVIOUS TITLE</a>
    <a href="NEXT.html"><span>Next</span>NEXT TITLE</a>
  </nav>
</footer>
</body>
</html>
```

Components the stylesheet provides (use them where they help, not everywhere):

- `<blockquote class="nick"><p>his words</p><cite>Nick, 2026-12-05</cite></blockquote>` for the
  maintainer's own words.
- `<aside class="note"><span class="tag">In plain words</span> ... </aside>` for an explanation set apart.
- `<aside class="lesson"><span class="tag">What was learned</span> ... </aside>` for a lesson.
- `<aside class="numbers"><span class="tag">In numbers</span> ... </aside>` for a few figures.
- `<ol class="timeline"><li><time>2026-11-17</time><p>what happened</p></li> ... </ol>` for a dated run
  of events.
- `<dl class="terms"><dt>term</dt><dd>meaning</dd></dl>` for terms a chapter introduces.
- plain `<table>` (with `class="num"` on numeric cells), `<figure>` with an inline `<svg>` and a
  `<figcaption>`, `<code>`, `<pre>`.

End each chapter with a short section, "Where the records are", pointing to the reference document that
holds the full facts (for example `../05_BUILT_part1.md`) and to the archived notes (the old folder
`dev/graded_messages/` will be at `dev/archive/graded_messages_2026-12-05/`; write archive paths as
plain text in `<code>`, not as links).

## The chapters (file names are fixed, so the links between pages work)

| N | File | Title | Covers |
|---|---|---|---|
| 1 | `01_why.html` | Why the sampling layer had to change | The library at release 2026.5.0; what was scattered; the idea of graded messages; the first proposal and its two reviews |
| 2 | `02_settling_the_target.html` | Settling the target | 2026-11-15/16: the design conversation, row by row; the ground rules; the notation; the split into Part 1 and Part 2; the Part 1 plan |
| 3 | `03_first_slices_and_the_jets.html` | The first slices, and a detour through jets | P0 to P4; the planned pause; one jet group of several axes; P4a to P4d; the move to the laptop |
| 4 | `04_the_engine.html` | Building the engine and switching over | P5 to P16: the engine, the uniform layer, the oracle and the fitting layer, the frontend |
| 5 | `05_the_data_metric.html` | What kind of thing is a residual? | The pause after P16; the sampling audit; the data-metric plan; M0 to M5 |
| 6 | `06_packing.html` | Ragged and packed | The packing investigation and its principles; the plan; K0 to K7 |
| 7 | `07_the_reckoning.html` | When rules outgrew their reasons | K7's redesign; the padding rule read too literally; the last day's light pieces; the zeroing guidance; the maintainer's diagnosis of the process |
| 8 | `08_side_arcs.html` | Two side arcs | The "How do I ...?" pages; the plan for a shape matcher |
| 9 | `09_where_it_stands.html` | Where it stands | The state on 2026-12-05 and the road ahead |

`index.html` (the contents page) is written by the orchestrator.

## Rules of the task

- You write only the HTML files named in your prompt. You edit nothing else, run no git command that
  changes anything, and run no tests.
- Check your page is well-formed (every tag closed; `python3 -c "import html.parser"` style checks are
  fine, or simply re-read it).
- Your final message to the orchestrator is at most 100 words: the files, their word counts, and
  anything in the sources that you found contradictory or could not verify.
