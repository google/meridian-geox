# Design report and analysis plan

## `reports/design_report.md` (≈ 2 pages)

```markdown
# GeoX design report: <study name>
Status: LOCKED <date> [PRACTICE RUN] · Option <n> of lock run <RUN> · meridian-geox <version> · design_id <id> · sha256 <first 12>

## Objective
<question 1 answer; channel/campaigns; KPI definition and kpi_type>

## Inputs (requirements interview, verbatim)
| Setting | Value | Source |
| period (daily or weekly) / experiment types / cells / duration / budget / CpIC / constraints / alpha, power, test type |

## Data and exclusions
- Pretest window <min> to <max>, <n> geos, <n> dates (daily, or weekly: each date the first day of its week)
- Manual exclusions: <geo: reason>
- Automatic exclusions (library quality checks): geos <list>, dates <list>
- Budget constraint is NOT enforced by the library: checked manually below.

## Top 5 designs (library outputs)
In library rank order, plus the recommended design if it ranks below 5.
| Rank | Label | design_id | cell | mde | mde_abs | r2 | p_value (AA) | budget | design_implied_cpic | treatment_conversions_pct | treatment_geo_count |
Label any exploratory (n_candidates=1000) rows.

## Recommendation and rationale
<the plain-language guide to choosing first (the text of the design lock question, SKILL.md step 5), then: detectable lift vs. expected, budget fit, business at risk, fit quality>

## Feasibility gates
- Budget within limit: yes/no per cell
- Power (CpIC check): <finding>
- Multi-cell: no head-to-head comparison between cells

## Figures
![rank 1, cell_1](../figures/design_final_rank01_cell_1.png)  (one per cell of each design shown)
Interactive report of lock run <RUN>: [design_report_final_<RUN>.html](design_report_final_<RUN>.html), where Option <n> is "<its name in the report>" (omit if the run skipped it)

## Pre-registration
analysis_plan.json written; test <start> to <end>; cooldown to <date>; analysis window <...>.

## Deviations
<none | list>

## Limitations
```

Every number in the report must appear in `artifacts/design_metrics*.csv` or
`locked_design.json`.

## `artifacts/analysis_plan.json` (schema v1)

```json
{
  "schema_version": "1",
  "meridian_geox_version": "1.0.1",
  "objective": "Measure incrementality of YouTube prospecting",
  "design": {"file": "artifacts/locked_design.json", "sha256": "<hex>", "design_id": "<uuid>"},
  "cells": {"cell_1": {"experiment_type": "HOLDBACK"}},
  "primary_kpi": {"column": "conversions", "definition": "raw online orders", "kpi_type": "non_revenue"},
  "test_period": {"start": "2026-11-02", "end": "2026-11-29"},
  "cooldown_end": "2026-12-13",
  "analysis_window": {"start": "2026-11-02", "end": "2026-12-13", "pretest_end_date": "2026-11-01"},
  "alpha": 0.1,
  "test_type": "TWO_SIDED",
  "exclusion_reasons": {"105": "store opening during the test window"},
  "deviations": []
}
```

*   Dates are **inclusive** `YYYY-MM-DD`. `test_period.end − start + 1` must
    equal the design duration.
*   `analysis_window.end` = `cooldown_end` if a cooldown is planned, else
    `test_period.end`. `cooldown_end` may be `null`.
*   Weekly data: the dates stay calendar days. The test starts on the first day
    of a data week, and the test and cooldown are whole weeks, so
    `test_period.end` and `analysis_window.end` are the last days of weeks (as
    above, with weeks that start on Mondays).
*   `kpi_type` is `revenue` or `non_revenue`: Meridian's strings, which its
    calibration checks exactly (`non-revenue` with a hyphen fails).
*   `alpha` / `test_type` copy the design config (the analysis inherits them).
*   `practice_run` is `true` only when the test starts before the lock date: no
    campaign can run, so there will be no post-test data. Absent means a real
    test.
*   Each deviation: `{"date": "...",
    "stage": "data_prep|design|implementation|analysis", "change": "...",
    "reason": "...", "approved_by": "user"}`. The lock records the signed-off
    `data_prep` and `design` ones (`DEVIATIONS` in `02b_lock_design.py`); later
    stages append theirs.
