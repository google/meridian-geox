# Analysis API reference (meridian-geox 1.0.x, verified against source)

```python
geox.analyze(data, analysis_config, data_quality_check_config=geox.QualityCheckConfig())
# -> geox.AnalysisResult
geox.plot_analysis(analysis_result)  # one figure per cell (3 or 4 rows); calls plt.show(); returns None
geox.check_analysis_data_quality(data, analysis_config, quality_check_config)
```

## `geox.AnalysisConfig`

Field                       | Default      | Notes
--------------------------- | ------------ | -----
`design`                    | **required** | `geox.Design.load_from_json(...)` of the locked design.
`analysis_start_date`       | **required** | First test day (`pd.Timestamp`).
`analysis_end_date`         | **required** | Last day, **inclusive**; include cooldown if planned. Weekly data: the final week's first day.
`pretest_end_date`          | `None`       | Default: all dates before `analysis_start_date`. Must be < start.
`excluded_dates`            | `set()`      | Dates dropped from the analysis. Design exclusions are NOT added automatically.
`alpha`                     | `None`       | Inherited from the design (set in place by `analyze`).
`test_type`                 | `None`       | Inherited from the design (set in place by `analyze`).
`n_placebo_candidates`      | `100_000`    | Placebo assignments generated.
`n_top_placebos`            | `500`        | Best placebos kept (by R²).
`min_placebo_r2`            | `0.6`        | Statistical filter — don't change without sign-off.
`min_placebo_count_warning` | `100`        | Fewer valid placebos → warning.
`min_placebo_count_error`   | `10`         | Fewer valid placebos → error.

Newer `meridian-geox` releases add `use_absolute_placebo_statistics` (default
`False`; it changes the statistics, so keep the default) and treat
`n_placebo_candidates` as a maximum: duplicate draws are dropped, so fewer
distinct placebos may remain.

`QualityCheckConfig.exclude_outlier_dates` applies at analysis (pretest dates);
`exclude_geos_no_response` is design-only.

## HTML report (`meridian_geox.visualizations`)

No release up to 1.0.1 has `meridian_geox.visualizations`: check
`importlib.util.find_spec("meridian_geox.visualizations")`, never the version
number.

```python
from meridian_geox.visualizations import analysis_summarizer
from meridian_geox.visualizations import maps
from meridian_geox.visualizations.templates import formatter

summarizer = analysis_summarizer.AnalysisSummarizer(
    geo_metadata=None,  # {location: geo_name} (or a DataFrame) for display names
    map_config=None,  # the geo map; without it, the report shows a note instead
    currency_symbol="",  # prefix for spend, e.g. "$"
)
html = summarizer.summarize(result, data=data, response_is_value=False)  # -> str: one HTML page
path = formatter.write_html(html, "analysis_report.html", "geox_project/reports")  # -> str
# A boundary CSV (columns location, geo_name, geometry_geojson) -> (MapConfig, {location: geo_name}).
# Optional region_name: "US" / "United States" selects albersUsa instead of the default mercator.
map_config, geo_names = maps.map_config_from_table("boundaries.csv", region_name=None)
```

*   `data` is the analysis data: its spend columns add the observed spend
    lines. `response_is_value=True` (a revenue KPI) formats lift as monetary
    value and labels iCPD as conversion value per unit of spend (the report
    shows iCPD only in both modes, not iROAS or iCPA). `target_cpic` (optional)
    isn't taken from the design; leave it unset.
*   It works with the design loaded from JSON (it falls back to `design.data`).
*   Its verdict also reads the lift CI: a CI that includes 0 is inconclusive.
    When the CI excludes 0 but the p-value is at or above alpha (the script's
    `lift_p_value_disagrees_with_ci` flag), it says "No statistically
    significant effect (the interval and the p-value disagree)".
*   The page embeds the analysis data. It loads its chart library and fonts
    from the internet when opened; the data stays in the file.

## Weekly data

Versions with `meridian_geox.api.TimeGranularity` (no release up to 1.0.1 has
it; check with `hasattr`, never the version number) read the period from the
locked design's `design_config.time_granularity` (`DAILY` by default, or
`WEEKLY`); `AnalysisConfig` has no period field. With `WEEKLY`, the data's most
common date gap must be 7 days and every gap a multiple of 7 days, and the
pretest needs 3 × the duration in weeks. Test dates are compared as calendar
dates, and each weekly date stands for the week that starts on it: pass the
final week's first day as `analysis_end_date`, as Meridian's GeoX adapter
expects (it adds 6 days to get the experiment's last day). Releases up to 1.0.1
load a weekly design as daily without an error, and reject data whose gaps are
all 7 days.

## `geox.AnalysisResult`

*   `results: dict[cell, AnalysisMetrics]`
*   `analysis_config` (with inherited alpha/test_type filled in)
*   `excluded_geos` (design exclusions), `excluded_dates` (manual + analysis
    outliers when excluded), `quality_check_result` (its `outlier_dates` lists
    every flagged pretest date, also when `exclude_outlier_dates=False` keeps
    them)

The locked design's `designs[cell].minimum_detectable_effect` is the relative
MDE (a fraction of the baseline, like `percent_lift`).

## `AnalysisMetrics` (per cell)

Field                        | Type                                                           | Notes
---------------------------- | -------------------------------------------------------------- | -----
`lift`                       | `Estimate`                                                     | Incremental KPI over the analysis window.
`percent_lift`               | `Estimate`                                                     | Fraction of counterfactual (0.05 = 5 %).
`icpd`                       | `Estimate` or `None`                                           | Needs spend. iROAS for revenue KPIs.
`cumulative_lift`            | DataFrame `lift, lower_bound, upper_bound` (test dates)        |
`cumulative_icpd`            | DataFrame or `None`                                            |
`counterfactual_conversions` | DataFrame `observed, counterfactual, lower_bound, upper_bound` |
`pointwise_difference`       | DataFrame `difference, lower_bound, upper_bound`               |
`descriptive_metrics`        | `DescriptiveMetrics(estimated_bau_spend)`                      | Always set; `estimated_bau_spend` (BAU spend of this cell's treatment + control geos) may be `None`.

`Estimate(point_estimate, lower_bound, upper_bound, standard_deviation,
p_value)`. For a ONE_SIDED test, `upper_bound` is `inf` for lift and percent
lift, and for iCPD when the incremental spend is positive. The p-value counts
placebo ranks, `(1 + n_extreme) / (1 + n)`, while the CI uses interpolated,
equal-tailed placebo quantiles, so the two can disagree near alpha, and the CI
can even exclude the point estimate. Percent lift runs its own placebo test on
the log scale. iCPD reuses lift's p-value and divides lift's point estimate, CI,
and standard deviation by the cumulative incremental spend (treatment spend
minus the TBR-predicted BAU spend; for GO_DARK, the spend removed) without
reordering the bounds: with negative incremental spend, iCPD's `lower_bound`
exceeds its `upper_bound` (a one-sided `upper_bound` is `-inf`) and its
`standard_deviation` is negative.

## Errors and warnings

Warnings go through `logging.warning` on the root logger.

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Message (substring)                                            | Meaning / action                                                                               |
| -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `locations in the analysis data do not match`                  | Re-prepare data with the same geo mapping; don't edit the design.                              |
| `Pretest data has N dates … Need at least 3 *`                 | Need more pretest history.                                                                     |
| `Insufficient valid placebo candidates`                        | Too few control geos, or heterogeneous/volatile geos. Report; don't lower thresholds silently. |
| `Low number of valid placebo candidates` (warning)             | CIs/p-values less reliable — disclose in the report.                                           |
| `pretest_end_date must be strictly before analysis_start_date` | Fix window.                                                                                    |
| `but data has a modal date interval`                           | The data's period isn't the design's: re-prepare with the design's `TIME_GRANULARITY`.         |
| `Irregular date intervals detected`                            | Weekly dates on different weekdays: fix the week labels in data prep.                          |
| `Weekly patterns are not supported`                            | Releases up to 1.0.1 take no weekly data: use a version with `TimeGranularity`.                |

<!-- mdformat on -->
