# Library data-quality checks (`check_design_data_quality`)

Signature (1.0.x, and versions with `TimeGranularity`):

```python
geox.check_design_data_quality(data, design_config, quality_check_config)
# -> geox.QualityCheckResult(quality_check_config, quality_metrics, outlier_geos, outlier_dates)
```

`QualityCheckConfig(exclude_geos_no_response=True, exclude_outlier_dates=True)`
are the defaults that `run_design` also uses. Unlike `run_design` and `analyze`,
this function doesn't lower-case column names: pass `date`, `location`,
`conversions`, and the spend columns in lower case (a `Date` column raises
`KeyError`). For weekly data (versions with `TimeGranularity`), pass a
`DesignConfig` with `time_granularity=geox.api.TimeGranularity.WEEKLY`: the
missing-days checks then count weeks.

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| `quality_metrics.metric` | Trigger | Effect with defaults |
| ------------------------ | ------- | -------------------- |
| Too Many Geos | > 500 unique geos | Warning only. Consider aggregation (geo unit checkpoint). |
| Percentage of missing conversion days | > 30% of periods (calendar days, or weeks for weekly data) from the first to the last date with no positive total over all geos (absent from the file, or zero or negative) | Warning only. |
| Percentage of missing spend days (cell_k) | GO_DARK/HEAVY_UP cell; > 30% of periods (days or weeks) with no positive total spend | Warning only. |
| Duplicate Entries | Any duplicated (date, location) | Warning; duplicates are aggregated (summed). |
| Spend > 0 and no conversions | Geos with spend > 0 and total conversions ≤ 0 (design only) | Geos added to `outlier_geos` and **excluded**. |
| Outlier pretest dates | Leave-one-out linear fit gap > Q3 + 3 × IQR | Dates added to `outlier_dates` and **excluded**. |
| Percentage of zero response | > 50% of (date, geo) cells are zero; missing cells count as zero | Warning only. |

<!-- mdformat on -->

## How to present

*   Show the full `quality_metrics` table (metric, value, message, threshold).
*   List `outlier_geos` and `outlier_dates` explicitly and say: "With the
    default settings, the design step will exclude these automatically."
*   Ask (quality checks and exclusions checkpoint): keep defaults, or set
    `exclude_geos_no_response=False` / `exclude_outlier_dates=False`. Record the
    choice for the design script.
*   Outlier dates often line up with promotions or holidays — ask the user
    whether they recognise them; don't explain them away yourself.
*   These design checks treat every date as pretest. Don't run them on post-test
    (analysis) data: test-period dates could be flagged as outliers.
*   Run the checks with a provisional `DesignConfig` (expected duration, types,
    cells). Pass `experiment_duration` as a `datetime.timedelta` (for example,
    `datetime.timedelta(days=28)`); an integer raises `TypeError`. For weekly
    data, use whole weeks (for example, `datetime.timedelta(weeks=4)`). The
    design skill re-runs the checks with the final config.
