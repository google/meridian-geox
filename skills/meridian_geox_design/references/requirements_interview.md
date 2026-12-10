# CP3 requirements interview

Ask in business language, at most 7 questions (batch them in one question-tool
call where the agent supports it). Offer the default in brackets. Map each
answer to the field shown.

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| \#  | Question (business wording)                                                                                                                                                                | Maps to                                                                               |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- |
| 1   | What do you want to learn, and for which channel/campaigns? (Optional: is this informed by your MMM?)                                                                                      | Report context; `analysis_plan.json` `objective`.                                     |
| 2   | For each test group: launch something new only in some regions (HOLDBACK), pause existing ads in some regions (GO_DARK), or increase spend in some regions (HEAVY_UP)?                     | `experiment_types`                                                                    |
| 3   | How many test groups? (Each is compared with the same control; groups can't be compared with each other.) [1]                                                                              | `cell_count`                                                                          |
| 4   | How long should the test run, in days (weekly data: whole weeks, at least 2)? (At least one purchase cycle; data must cover ≥ 3× this.) [28 days; weekly data: 4 weeks]                    | `experiment_duration` (weeks × 7 days for weekly data)                                |
| 5   | Budget: HOLDBACK — the most you can spend per group; GO_DARK — how much to cut (-100 % = fully dark); HEAVY_UP — how much extra (e.g. +50 %).                                              | `Constraints.budget_constraint` (`Budget(budget=…)` / `Budget(budget_pct=…)`)         |
| 6   | HOLDBACK only: what do you expect to pay per incremental conversion? (Revenue KPI: 1 ÷ target iROAS.) Source: MMM, past tests.                                                             | `cost_per_incremental_conversion`                                                     |
| 7   | Constraints: regions to exclude (with reasons), regions that must stay in control, dates to exclude, and the largest share of your business you'd put in treatment [30 %, must be < 50 %]. | `excluded_geos`, `included_control_geos`, `excluded_dates`, `max_conversions_percent` |
| 8*  | Advanced (optional): keep the standard settings — 10 % significance, 80 % power, two-sided test, stratified assignment?                                                                    | `alpha`, `power`, `test_type`, `geo_assignment_rule`                                  |

<!-- mdformat on -->

\* Ask #8 only as a yes/no confirmation of defaults; expand if the user says no.

## Rules

*   Don't ask about `n_candidates`, `n_ranked_candidates`, `min_r2`,
    `slope_tolerance`, `num_strata` — state that library defaults are used.
*   Weekly data (`TIME_GRANULARITY = "WEEKLY"` in `01_prepare_data.py`): ask
    #4 in whole weeks, at least 2, and take the dates to exclude (#7) as weeks,
    each given by its first day as in `prepared_data.csv`. The library ignores
    a date that isn't in the data.
*   If the user can't answer #6, don't invent a number. Offer: use a GO_DARK /
    HEAVY_UP design where budget comes from spend data, or get a CpIC from an
    MMM (`meridian-geox-mmm-calibration` prioritize mode) or past tests.
*   Multi-cell with GO_DARK / HEAVY_UP needs `spend_cell_k` for those cells and
    no plain `spend` column (if `spend` is present, the library ignores the
    `spend_cell_k` columns).
*   "Force this region into treatment" → not supported; offer the alternatives
    (exclude, force to control, separate test).
*   Record every answer verbatim in `reports/design_report.md` (Inputs).
