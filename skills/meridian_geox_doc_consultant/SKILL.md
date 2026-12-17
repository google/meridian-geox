---
name: meridian-geox-doc-consultant
description: >-
  Assists users with questions about Meridian GeoX geo experiments, including concepts, experiment types (holdback, go-dark, heavy-up), data requirements, design and analysis outputs (MDE, design-implied CpIC, lift, iCPD, p-values), implementation practices, and MMM calibration, by finding and consulting the relevant documentation on developers.google.com/meridian/geox and routing hands-on work to the matching Meridian GeoX skill. Use when the user asks how GeoX works, why something is recommended, or what to do next. Don't use for running designs, analyses, or calibration, or for general Meridian MMM modeling questions (use meridian-doc-consultant).
---

# Meridian GeoX Documentation Consultant

This skill guides the agent in finding and consulting the right page of the
official Meridian GeoX documentation to answer user questions token-efficiently,
and in routing hands-on work to the right Meridian GeoX skill.

The documentation is published at
`https://developers.google.com/meridian/geox/`. It is **not** included in the
Meridian GeoX GitHub repository or the `meridian-geox` Python package, so do not
look for documentation files on disk.

## Core Workflow

When the user asks a conceptual or procedural question about Meridian GeoX,
follow these steps:

### 1. Identify the Topic and Route the Request

*   Analyze the user's question to identify the core topic (e.g., "stratified
    sampling", "MDE", "holdback", "placebo inference").
*   This skill answers questions; it does not run designs, analyses, or
    calibration. Use the following table to decide whether to answer the
    question here or to route it to another skill:

User Intent                                  | Action
-------------------------------------------- | --------------------------------
Concept, "why", or "what does X mean"        | Answer here (steps 2-4)
"Here is my data", "clean my data"           | `meridian-geox-data-prep`
"Design a test", "which design is better?"   | `meridian-geox-design`
"Help me launch", targeting, mid-test checks | `meridian-geox-implementation`
"Test ended", "what happened?", results      | `meridian-geox-analysis`
"Use this in my MMM", "what should I test?"  | `meridian-geox-mmm-calibration`
Meridian MMM modeling (priors, ModelSpec)    | `meridian-doc-consultant`
"Can GeoX do X?" (weekly data, two KPIs)     | Answer here (steps 2-4)

*   **Routing**: When you route the request, you **MUST** name the skill and
    all of the inputs it expects (paths are in `geox_project/`; see "Project
    Files" below). You may still answer the conceptual part of the question
    first.
    *   `meridian-geox-data-prep`: the user's data files (CSV, Excel, or
        Parquet).
    *   `meridian-geox-design`: `artifacts/prepared_data.csv` and
        `reports/data_prep_report.md`.
    *   `meridian-geox-implementation`: `artifacts/locked_design.json` and
        `artifacts/analysis_plan.json` (mid-test checks also need in-flight
        data).
    *   `meridian-geox-analysis`: `artifacts/locked_design.json`,
        `artifacts/analysis_plan.json`, and the raw post-test data.
    *   `meridian-geox-mmm-calibration`: `artifacts/analysis_result.json`, or a
        fitted Meridian model for "what should I test?".
*   **Meridian MMM Questions**: Questions about Meridian MMM modeling itself
    (e.g., priors, `ModelSpec`, adstock, knots, or model fit) belong to the
    `meridian-doc-consultant` skill. You **MUST** route them there instead of
    answering them from GeoX pages. This skill consults only the
    calibration-related Meridian pages listed in the Documentation Map.

### 2. Locate Candidate Pages (RAG-style Retrieval)

*   Consult the [Documentation Map](references/documentation_map.md) and use its
    summaries to identify a **batch of potentially relevant pages** (e.g., 2-4
    pages) related to the user's query.
*   **Direct Term Search**: If the user asks about specific technical terms
    (e.g., `max_conversions_percent`, `design_implied_cpic`, `n_top_placebos`),
    search the Documentation Map for these terms and then search the text of the
    candidate pages you fetch in step 3, **EVEN IF** a page in the Documentation
    Map seems to cover the topic. If the map has no match, you may use web
    search restricted to `developers.google.com/meridian/geox` to find candidate
    pages.
*   **Concept Intersection**: If the query involves multiple concepts (e.g.,
    "multi-cell" + "MMM calibration"), look for pages that discuss these
    concepts together.
*   **CRITICAL**: Do NOT fetch pages one by one to discover the right one, as
    fetching unrelated pages wastes tokens and latency. Rely on the map's
    summaries to identify candidates.

### 3. Fetch and Read Candidates

*   From the candidate list, select the **Top N (e.g., 3) most promising pages**
    to read.
*   Fetch the **Markdown version** of each page by appending `.md` to its
    URL. For example, the page
    `https://developers.google.com/meridian/geox/design-methodology` is
    available as plain Markdown at
    `https://developers.google.com/meridian/geox/design-methodology.md`. Use
    your URL-fetching tool, or `curl -sL <url>.md` if you only have a shell.
    The regular HTML page is mostly site layout, so prefer the `.md`
    version. If the `.md` URL returns an error, fetch the regular page
    instead.
*   For large pages, search the fetched text for specific keywords to locate the
    relevant section instead of reading everything.
*   **Broaden Search Terms**: If a specific keyword search fails (e.g., "minimum
    pretest days"), try searching for broader related concepts (e.g., "pretest")
    to find the relevant section.
*   **Searching Recommendations**: When looking for recommendations, search for
    keywords like "recommend", "best practice", "should", or "don't" combined
    with the topic keyword.
*   **Handling Fuzzy Matches on Limits**: If the user asks for a "minimum" or a
    "maximum" and the docs phrase the limit differently (e.g., "at least X",
    "below X", or a rule relative to the test duration), provide that value and
    quote the docs' wording.
*   **Prefer Documentation over Code**: Prioritize the documentation pages over
    source code files for conceptual questions.
*   **No Web Access**: If you cannot fetch the pages, tell the user that this
    skill needs access to `developers.google.com/meridian`, give them the page
    URLs from the Documentation Map to read, and do not present unverified
    details as documented guidance.

### 4. Synthesize and Answer

*   **Multi-Document Synthesis**: The answer does not have to depend on a single
    page. Synthesize the answer from multiple candidate pages if they provide
    complementary information.
*   **Grounding Constraint**: Do not answer with specific numbers, thresholds,
    or recommendations from your general knowledge or from search-result
    snippets if they are not present in a page you fetched and read. If the
    docs don't cover the question, tell the user so. Never give numbers for the
    user's own study, such as an MDE or a lift, unless a library run produced
    them.
*   **Design-Choice Questions**: If the user asks why one design is better than
    another, explain the ranking that the docs describe: candidates must pass
    the R-squared filter and the A/A test, and are then ranked by MDE, smallest
    first. Explain the trade-offs that the user controls (budget, duration, and
    `max_conversions_percent`). Never invent a score.
*   **Cite the Source**: In your final response, you **MUST** cite the full page
    URL(s) (e.g.,
    `https://developers.google.com/meridian/geox/design-methodology`) of all
    documentation you consulted. Only cite pages you actually fetched and read.
    Do not cite local file paths; they do not exist for Meridian GeoX users.
    Ensure you cite the specific page that provided the answer to the specific
    condition.
*   **Suggest the Next Step**: End with the next step and the skill that
    performs it. If the user wants hands-on work now, ask with the
    user-interaction tool (e.g., `ask_question`) whether to start that skill; on
    yes, load it by name and start at its first step.

## Project Files (Shared by All GeoX Skills)

```
geox_project/
  scripts/    00_profile.py 01_prepare_data.py 02_design.py 02b_lock_design.py 02c_targeting_kit.py 03a_inflight_check.py 03b_retrospective_plan.py 03_analyze.py 04_calibrate.py
  artifacts/  prepared_data.csv locked_design.json analysis_plan.json analysis_data.csv analysis_result.json
  reports/    data_prep_report.md design_report.md design_report_final_<RUN>.html launch_checklist.md experiment_protocol.md analysis_report.md analysis_report.html calibration_report.md
  figures/    *.png
```
