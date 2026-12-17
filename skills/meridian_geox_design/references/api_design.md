# Design API reference (meridian-geox 1.0.1)

Checked against the 1.0.1 release and newer, unreleased source.

```python
import meridian_geox as geox
```

## `geox.DesignConfig` (pydantic dataclass)

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Field                              | Default                                 | Notes                                                                                                  |
| ---------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `experiment_duration`              | **required**                            | `datetime.timedelta(days=N)` (full days only; a pandas string like `"28D"` also works).                |
| `time_granularity`                 | `TimeGranularity.DAILY`                 | Keyword-only; releases up to 1.0.1 lack it. Weekly data: `geox.api.TimeGranularity.WEEKLY` (below).   |
| `experiment_types`                 | `ExperimentType.HOLDBACK`               | One type for all cells, or `{"cell_1": ..., "cell_2": ...}` with keys `cell_1..cell_k`.                |
| `methodology`                      | `Methodology.TBR`                       | Only TBR is implemented (SDID raises "Unsupported methodology").                                       |
| `geo_assignment_rule`              | `GeoAssignmentRule.STRATIFIED_SAMPLING` | `RANDOM` for 10–20 geos if stratified gives no good design; stratified above 20 (50–100+ recommended). |
| `cell_count`                       | `1`                                     | Must equal the number of experiment types.                                                             |
| `alpha`                            | `0.1`                                   | (0, 1). Inherited by analysis.                                                                         |
| `power`                            | `0.8`                                   | (0, 1).                                                                                                |
| `test_type`                        | `TestType.TWO_SIDED`                    | `ONE_SIDED` also available. Inherited by analysis.                                                     |
| `design_output_count`              | `10`                                    | Number of designs returned.                                                                            |
| `cost_per_incremental_conversion`  | `1.0`                                   | Float or `{cell: float}` (ints are converted); used for HOLDBACK cells only; must be > 0 for HOLDBACK. |
| `n_candidates`                     | `100_000`                               | Exploratory runs: `1000`.                                                                              |
| `n_ranked_candidates`              | `100`                                   | Changes the MDE. Don't change without sign-off.                                                        |
| `max_candidate_generation_retries` | `10`                                    |                                                                                                        |
| `seed`                             | `42`                                    | Also seeds analysis placebos.                                                                          |
| `slope_tolerance`                  | `0.2`                                   | Statistical filter. Don't change without sign-off.                                                     |
| `min_r2`                           | `0.8`                                   | Statistical filter. Don't change without sign-off.                                                     |
| `num_strata`                       | `4`                                     |                                                                                                        |
| `k_means_iterations`               | `10`                                    |                                                                                                        |

<!-- mdformat on -->

## `geox.Budget` / `geox.Constraints`

```python
geox.Budget(budget=100_000.0)      # absolute, HOLDBACK cells
geox.Budget(budget_pct=-1.0)       # fraction, GO_DARK (negative): -1.0 = go fully dark
geox.Budget(budget_pct=0.5)        # fraction, HEAVY_UP (positive): +50 %
```

*   Exactly one of `budget` / `budget_pct`.
*   `budget_pct` is a **fraction** (-1.0 = −100 %). The library's default when
    omitted is −1.0 (GO_DARK) / +1.0 (HEAVY_UP); its log message prints these as
    "-100%" / "100%". Never pass `-100`.
*   GO_DARK with positive `budget_pct`, or HEAVY_UP with negative, raises.

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| `Constraints` field       | Default | Notes                                                                   |
| ------------------------- | ------- | ----------------------------------------------------------------------- |
| `included_control_geos`   | `set()` | Geos forced into control. Must not overlap `excluded_geos`.             |
| `excluded_geos`           | `set()` | Strings. Record a reason for each in `analysis_plan.json`.              |
| `excluded_dates`          | `set()` | `pd.Timestamp`s. Weekly data: each week's first day, as in the data.    |
| `budget_constraint`       | `None`  | `Budget` (all cells) or `{cell: Budget}`. **Not enforced.**             |
| `max_conversions_percent` | `0.3`   | Max treatment share of conversions (all cells together). Must be < 0.5. |

<!-- mdformat on -->

There is **no** `included_treatment_geos` (force-to-treatment is unsupported).

## Functions

```python
geox.run_design(data, design_config, constraints, data_quality_check_config=geox.QualityCheckConfig())
# -> geox.DesignSet(designs: dict[str, Design], design_metrics: pd.DataFrame)

geox.compare_designs(data, design_requirements=[(cfg_a, cons_a), (cfg_b, cons_b)], design_output_count=10)
# -> DesignSet (top designs across all runs; uses default QualityCheckConfig)

geox.concat_design_reports(design_sets=[ds_a, ds_b], design_output_count=10)  # merge existing runs
geox.plot_design(design)  # one figure per cell; calls plt.show(); returns None
```

`design_scorer` exists on `run_design` but is unused.

## `Design` object

*   `design.designs[cell]` → `PerCellDesign(treatment_geos,
    minimum_detectable_effect, design_implied_cpic, p_value, budget,
    counterfactual_conversions)`.
*   `design.control_geos`, `design.excluded_geos` (manual + automatic),
    `design.excluded_dates`, `design.design_config`, `design.constraints`,
    `design.quality_check_result`, `design.data` (full input data).
*   `design.export_to_json()` → str; `geox.Design.load_from_json(text)`.
    `counterfactual_conversions` is **not** serialized: plot the in-memory
    designs from `run_design`; for a design loaded from JSON, `plot_design`
    silently draws nothing.

## Weekly data

No release up to 1.0.1 has `geox.api.TimeGranularity` (`DAILY`, `WEEKLY`):
check `hasattr(geox.api, "TimeGranularity")`, never the version number. For
weekly data, pass `time_granularity=geox.api.TimeGranularity.WEEKLY` to every
`DesignConfig`, including those in `compare_designs`; for daily data, leave it
out. `run_design` then requires:

*   a most common date gap of 7 days, and every gap a multiple of 7 days;
*   an `experiment_duration` of whole weeks, at least 2 (for example,
    `datetime.timedelta(weeks=4)`);
*   at least 3 × the duration in weeks of dates, counted before exclusions.

It cuts the pretest and MDE windows by week counts, and the quality checks
count missing weeks. Each date stands for its week, so an excluded date must be
a date in the data (the week's first day); any other date excludes nothing. The
locked design's JSON keeps `time_granularity` (2 for `WEEKLY`), and the
analysis reads it from there.

## HTML report (`meridian_geox.visualizations`)

No release up to 1.0.1 has `meridian_geox.visualizations`: check
`importlib.util.find_spec("meridian_geox.visualizations")`, never the version
number.

```python
from meridian_geox.visualizations import design_summarizer
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations.templates import formatter

summarizer = design_summarizer.DesignSummarizer(
    geo_metadata=None,  # {location: geo_name} (or a DataFrame) for display names
    map_config=None,  # the geo map; without it, the report shows a note instead
    currency_symbol="",  # prefix for spend, e.g. "$"
)
html = summarizer.summarize(design_set)  # -> str: one self-contained HTML page
path = formatter.write_html(html, "design_report_final_<RUN>.html", "geox_project/reports")  # -> str
# A boundary CSV (columns location, geo_name, geometry_geojson) -> (MapConfig, {location: geo_name}).
# Optional region_name: "US" / "United States" selects albersUsa instead of the default mercator.
map_config, geo_names = maps.map_config_from_table("boundaries.csv", region_name=None)
```

*   `summarize` takes the `DesignSet` of the run that searched (`run_design`,
    `compare_designs`, or `concat_design_reports`). A design loaded from JSON
    lacks `counterfactual_conversions`, which the report's pretest fit charts
    read, so render it in that run, as with `plot_design`.
*   Unset `target_budget` and `target_cpic` goals come from the design: the
    HOLDBACK cells' `Budget.budget` and `cost_per_incremental_conversion`.
    The report then lists the designs that meet every goal first, in library
    order within each group, and names them `Option 1 (Recommended)`,
    `Option 2`, … in that order. Its numbers can differ from the library rank,
    and its first design is "Recommended" even when none meets the goals.
    `report_data.design_summaries(design_set, goals)` returns that order (each
    with `design_id`, `rank`, `name`, and `feasible`), where `goals` is
    `report_data.default_goals(rank_1_design, report_data.DesignGoals())`, as in
    `summarize`.
*   `summarize` also takes `target_mde`, `test_start`, `ramp_days`, and
    `cooldown_days` (for a launch calendar); the template leaves them unset,
    since the start date comes at the design lock.
*   The page embeds the input data, like the candidate files. It loads its chart
    library and fonts from the internet when opened; the data stays in the file.

## Pitfalls

*   `experiment_duration` takes a `datetime.timedelta` (or a pandas string such
    as `"28D"`). An integer such as `28` raises `TypeError`.
*   Weekly data without `time_granularity` fails with `Configured
    time_granularity is DAILY (1d), but data has a modal date interval of 7
    days.`; releases up to 1.0.1 say `Weekly patterns are not supported.` Never
    split weeks into days to get past either.
*   Design IDs are random UUIDs. Never re-run to recover one; save the JSON.
*   `design_metrics["design_id"]` is categorical — cast with `str()`.
*   `plot_design` doesn't return figures: use the Agg backend, then save every
    open figure (`plt.get_fignums()`).
*   Library warnings go through Python `logging` — configure
    `logging.basicConfig(level=logging.WARNING)` so they reach the user, and
    report them.
