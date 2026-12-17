# Meridian GeoX Agent Skill Suite

Agent skills that take a marketing analyst through a
[Meridian GeoX](https://developers.google.com/meridian/geox) geo experiment end
to end — data prep, design, launch, analysis, and MMM calibration — inside the
AI agent they already use. Every statistic comes from the `meridian_geox` (or
Meridian) library, never from the agent.

## Installation

Install the skills into your workspace with the skills CLI:

```bash
# Install all Meridian GeoX skills in your project
npx skills add google/meridian-geox

# Or install a specific skill (e.g., experiment design)
npx skills add google/meridian-geox --skill meridian-geox-design
```

## Skills

*   **`meridian-geox-doc-consultant`**: "How does GeoX…?", "What should I do
    next?" Answers from the official docs and routes to the right skill.
*   **`meridian-geox-data-prep`**: "Here is my sales and spend data." Writes
    `prepared_data.csv` and a data prep report.
*   **`meridian-geox-design`**: "Design a geo test for channel X." Writes
    `locked_design.json`, `analysis_plan.json`, and a design report, plus an
    interactive HTML one.
*   **`meridian-geox-implementation`**: "My design is locked; help me launch."
    Writes geo lists, a launch checklist, and a protocol.
*   **`meridian-geox-analysis`**: "The test ended; what happened?" Writes
    `analysis_result.json` and an analysis report, plus an interactive HTML
    one.
*   **`meridian-geox-mmm-calibration`**: "Use this result in my MMM" or "What
    should I test?" Writes a calibration script and report, or test candidates.

`GEMINI.md` holds the rules shared by the skills. Each workflow skill repeats
principles 1–10 in its own `SKILL.md`, so that it also works when installed on
its own.

## Artifact flow

```mermaid
flowchart LR
  raw["raw data"] --> dp["data-prep"] -->|prepared_data.csv| ds["design"]
  ds -->|"locked_design.json + analysis_plan.json"| im["implementation"]
  ds -->|"locked_design.json + analysis_plan.json"| an["analysis"]
  dp -->|"analysis_data.csv (post-test)"| an
  an -->|analysis_result.json| ca["mmm-calibration"]
  dc["doc-consultant"] -.routes.-> dp & ds & im & an & ca
```

The analysis stage writes `analysis_data.csv` by running data prep's
`01_prepare_data.py` again with `MODE = "analysis"` on the post-test export, so
the post-test data is cleaned the same way as the pretest data.

Each user project uses one working folder, `geox_project/`, in the working
directory or a folder the user names (never an agent-internal folder). Every
stage ends by listing the files it wrote, with their full paths:

```
geox_project/
  scripts/    00_profile.py 01_prepare_data.py 02_design.py 02b_lock_design.py 02c_targeting_kit.py 03a_inflight_check.py 03b_retrospective_plan.py 03_analyze.py 04_calibrate.py
  artifacts/  prepared_data.csv locked_design.json analysis_plan.json analysis_data.csv analysis_result.json
  reports/    data_prep_report.md design_report.md design_report_final_<RUN>.html launch_checklist.md experiment_protocol.md analysis_report.md analysis_report.html calibration_report.md
  figures/    *.png
```

## Requirements

*   Python ≥ 3.10, `pip install meridian-geox` (skills target 1.0.x).
*   Interactive HTML design and analysis reports: a `meridian-geox` release
    with `meridian_geox.visualizations` (newer than 1.0.1). With older
    releases, the skills skip them and write the Markdown reports only.
*   Calibration only: `google-meridian` ≥ 2.0.0.

## License

Apache 2.0. See
[LICENSE](https://github.com/google/meridian-geox/blob/main/LICENSE).
