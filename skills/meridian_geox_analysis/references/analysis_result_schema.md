# `analysis_result.json` schema (v1, skill-owned)

Skill-owned until the library ships an official `AnalysisResult` export.

```json
{
  "schema_version": "1",
  "meridian_geox_version": "1.0.1",
  "design": {"file": "artifacts/locked_design.json", "sha256": "<hex>", "design_id": "<uuid>"},
  "analysis_data": {"file": "artifacts/analysis_data.csv", "sha256": "<hex>"},
  "primary_kpi": {"column": "conversions", "definition": "raw online orders", "kpi_type": "non_revenue"},
  "analysis_window": {"start": "2026-11-02", "end": "2026-12-13", "pretest_end_date": "2026-11-01"},
  "time_granularity": "DAILY",
  "pre_registered": true,
  "alpha": 0.1,
  "test_type": "TWO_SIDED",
  "analysis_settings": {"n_placebo_candidates": 100000, "n_top_placebos": 500, "min_placebo_r2": 0.6,
                        "min_placebo_count_warning": 100, "min_placebo_count_error": 10},
  "overridden_settings": [],
  "quality_check": {"exclude_outlier_dates": true, "detected_outlier_dates": ["2026-07-04"]},
  "carried_design_excluded_dates": false,
  "excluded_geos": ["105"],
  "excluded_dates": ["2026-07-04"],
  "library_warnings": [],
  "deviations": [],
  "cells": {
    "cell_1": {
      "experiment_type": "HOLDBACK",
      "lift":         {"point_estimate": 0.0, "lower_bound": 0.0, "upper_bound": 0.0, "standard_deviation": 0.0, "p_value": 0.0},
      "percent_lift": {"point_estimate": 0.0, "lower_bound": 0.0, "upper_bound": 0.0, "standard_deviation": 0.0, "p_value": 0.0},
      "icpd":         {"point_estimate": 0.0, "lower_bound": 0.0, "upper_bound": 0.0, "standard_deviation": 1.0, "p_value": 0.0},
      "estimated_bau_spend": 1.0,
      "design_mde_relative": 0.0,
      "significance": {"decision": "inconclusive", "flags": []}
    }
  },
  "calibration_candidate": {
    "cell": "cell_1",
    "experiment_type": "HOLDBACK",
    "point_estimate": 0.0,
    "standard_error": 1.0,
    "total_spend": 1.0,
    "kpi_type": "non_revenue",
    "start_date": "2026-11-02",
    "end_date": "2026-12-13"
  },
  "calibration_ineligible_reasons": [],
  "calibration_warnings": []
}
```

## Field rules

*   All dates are **inclusive** `YYYY-MM-DD` (GeoX and Meridian convention).
*   Strict JSON: never `NaN` or `Infinity`. A `lower_bound` or `upper_bound` of
    `null` means no bound on that side: a ONE_SIDED test has no upper bound.
*   `icpd` and `estimated_bau_spend` are `null` when the cell has no matching
    spend column (`spend` for a single cell, `spend_cell_k` for multi-cell);
    `estimated_bau_spend` is also `null` when the library can't estimate it.
*   Values are copied from the library `AnalysisResult` (an infinite bound
    becomes `null`) or from the locked design (`design_mde_relative`);
    `significance` is derived from them. No statistic is recomputed.
*   `pre_registered`: copied from the plan; `false` for a plan written after the
    test (a missing key in the plan means `true`).
*   `time_granularity`: the locked design's period, `DAILY` or `WEEKLY` (a
    missing key means `DAILY`). For `WEEKLY`, every date in the data is the
    first day of its week, and each excluded or outlier date drops that week;
    `analysis_window` still holds calendar days.
*   `analysis_settings`: the `AnalysisConfig` values the analysis used;
    `overridden_settings` lists the ones the user changed from library defaults.
*   `quality_check.detected_outlier_dates`: pretest dates the analysis checks
    flagged, whether or not they were dropped (`exclude_outlier_dates`).
*   `carried_design_excluded_dates`: the decision, at the analysis window
    checkpoint, about passing the design's manual `constraints.excluded_dates`
    to the analysis.
*   `library_warnings`: the warnings `meridian_geox` logged during `analyze`
    (for example a low valid-placebo count).
*   `design_mde_relative`: the locked design's MDE for the cell, relative like
    `percent_lift` (0.05 = 5 %). Compare it with `percent_lift`, never `lift`.
*   `significance.decision`: `positive`, `negative`, or `inconclusive`, from the
    **lift** CI alone (significant only when it excludes 0). `flags` lists
    `lift_p_value_disagrees_with_ci` (p < alpha disagrees with that decision)
    and `percent_lift_ci_disagrees_with_lift_ci` (percent lift runs its own
    placebo test on the log scale).

## `calibration_candidate` gates

Write the block only if **all** hold; otherwise set it to `null` and list the
failed gates in `calibration_ineligible_reasons`. The gates mirror the checks
Meridian runs when it registers the result: its GeoX adapter
(`meridian/model/calibration/adapters/meridian_geox.py`) and the
`ExperimentResult` / `ExperimentInfo` checks:

1.  exactly one cell (multi-cell is rejected by the adapter);
2.  `icpd` present;
3.  `estimated_bau_spend` present and > 0;
4.  `icpd.standard_deviation` > 0;
5.  `icpd.point_estimate + 1.96 × icpd.standard_deviation ≥ 0` (Meridian rejects
    a 95 % CI upper bound below 0 — statistically significant negative lift);
6.  `start_date` < `end_date`.

Passing the gates doesn't guarantee calibration. Meridian also rejects an
experiment spend above the channel's total spend in the model, and when it
builds the priors it re-checks the estimate after its duration, spend, and
recency adjustments, so the calibration stage can still reject a candidate.

Field mapping (identical to the official adapter): `point_estimate =
icpd.point_estimate`, `standard_error = icpd.standard_deviation`, `total_spend =
estimated_bau_spend`, `start_date / end_date = analysis_window.start / end`,
`kpi_type = primary_kpi.kpi_type`. For weekly data, `end_date` is the final
week's last day: the analysis passes that week's first day as
`analysis_end_date`, and the adapter adds 6 days to it.

HEAVY_UP and partial go-dark results (GO_DARK with `budget_pct` > -1.0 in the
design's `constraints.budget_constraint`) measure **marginal** lift. The
Meridian docs page "Set custom ROI priors using past experiments"
(`https://developers.google.com/meridian/docs/advanced-modeling/set-custom-priors-past-experiments`)
recommends against calibrating with them, and "Calibrate treatment priors"
(`https://developers.google.com/meridian/docs/advanced-modeling/roi-priors-and-calibration`)
explains the estimand mismatch with the MMM's zero-spend counterfactual. Keep
the candidate but add `"marginal_lift_estimand"` to `calibration_warnings`; the
calibration skill will ask the user.
