# Calibration API (google-meridian ≥ 2.0.0, verified against source)

```python
import dataclasses

from meridian.model.calibration import prior_builder
```

There is no `meridian.calibration` module and no `with_geox_experiment` method:
use the imports above and the two `with_*` methods below.

## `prior_builder.CalibrationBuilder(data, *, ...)`

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Argument             | Default       | Notes                                                                                                                                |
| -------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `data`               | **required**  | Meridian `InputData`.                                                                                                                |
| `custom_prior`       | `None`        | Priors for uncalibrated channels: channel mapping, or one distribution for all media and RF channels. Default `LogNormal(0.2, 0.9)`. |
| `baseline_prior`     | `None`        | Regularizes the experiment. `None` = improper flat prior on ROI > 0 (mass below 0 is discarded).                                     |
| `adstock_decay_spec` | `'geometric'` | `'geometric'` / `'binomial'` or per-channel mapping. Must match `ModelSpec`: take the user's.                                        |
| `alpha`              | `0.5`         | Adstock decay rate for the duration adjustment: the point estimate of the user's alpha prior (0.5 = default `Uniform(0, 1)`).        |
| `max_lag`            | `8`           | Must match `ModelSpec(max_lag=...)`: take the user's.                                                                                |

<!-- mdformat on -->

The script template passes the user's ROI priors as `custom_prior`, one per
channel, so that uncalibrated channels keep them.

### `.with_incrementality_experiment_result(channel_name, *, ...)` (generic route — used by this skill)

Keyword                      | From `analysis_result.json`
---------------------------- | -------------------------------------------------
`point_estimates`            | `calibration_candidate.point_estimate`
`standard_errors`            | `calibration_candidate.standard_error`
`experiment_kpi_types`       | `calibration_candidate.kpi_type`
`experiment_total_spends`    | `calibration_candidate.total_spend`
`experiment_start_dates`     | `calibration_candidate.start_date` (`YYYY-MM-DD`)
`experiment_end_dates`       | `calibration_candidate.end_date` (inclusive)
`point_estimate_adjustments` | optional (added to automatic gamma)
`standard_error_adjustments` | optional (added to automatic tau)

Floats or equal-length sequences (several experiments for one channel are merged
by Bayesian updating).

The `point_estimate` is the iCPD: KPI per unit of spend, the ROI or IKPC scale
that Meridian expects. Pass it as is; never invert it or pass a cost per
incremental conversion. `experiment_kpi_types` accepts only `'revenue'` and
`'non_revenue'`: the `'non-revenue'` spelling in Meridian's docstrings raises an
error.

### `.with_meridian_geox_experiment_result(channel_name, geox_results, experiment_kpi_types, *, ...)`

In-memory route; needs `meridian_geox` installed (`ImportError` otherwise) and a
live `AnalysisResult`. It raises `InvalidGeoXResultError` for an empty or
multi-cell result, or one without `icpd` or
`descriptive_metrics.estimated_bau_spend`. It then passes `icpd.point_estimate`,
`icpd.standard_deviation`, `estimated_bau_spend`, and the analysis start and end
dates to the generic route (source label `MeridianGeoX` instead of `Generic`).
For a weekly test, versions after google-meridian 2.2.2 pass the final week's
last day as the end date (`analysis_end_date`, that week's first day, + 6 days).
This skill reproduces those checks as gates (SKILL.md step 1) and calls the
generic route with the candidate's `end_date`, which the analysis stage sets to
that same day.

### `.build()` → `CalibratedPriors(roi_m, roi_rf)`

```python
priors = builder.build()
calibrated = {k: v for k, v in (("roi_m", priors.roi_m), ("roi_rf", priors.roi_rf)) if v is not None}
model_spec = dataclasses.replace(  # user_spec: the user's ModelSpec
    user_spec, prior=dataclasses.replace(user_spec.prior, **calibrated)
)
```

*   `build()` returns `None` for a channel type that the model doesn't have.
    Pass only the non-`None` priors: a `None` prior fails later, when Meridian
    builds the model.
*   `dataclasses.replace` keeps the user's other priors and `ModelSpec`
    settings; a new `PriorDistribution(...)` or `ModelSpec(...)` would reset
    them to Meridian's defaults.
*   `roi_m` and `roi_rf` are `CalibratedDistribution`s in channel order
    (`InputData.media_channel` / `rf_channel`); printing one shows only its name
    and shape. For channel index `i`, `.distributions[i]` is that channel's
    prior (for a calibrated channel, the fitted LogNormal or Gamma; Normal only
    with a `baseline_prior` that allows negative values), `.mean()[i]` and
    `.stddev()[i]` are its moments, and `.calibration_outputs[i]` (`None` for an
    uncalibrated channel) lists the `experiments`, each with
    `raw_experiment_result`, `adjusted_experiment_result`, `tau_spend`,
    `tau_recency`, `tau_duration`, and `gamma_duration`.

## Errors (raised by Meridian)

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Message (substring)                                                  | Meaning                                                                                                           |
| -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `not found in the model's paid media or RF channels`                 | Wrong channel name; re-ask the channel and KPI mapping.                                                           |
| `statistically significant negative lift`                            | 95 % CI upper bound < 0 — ineligible.                                                                             |
| `Standard error must be positive`                                    | Ineligible.                                                                                                       |
| `Total spend must be positive`                                       | Zero or negative BAU spend — ineligible.                                                                          |
| `Expected float, int, or sequence thereof` (TypeError)               | A required value (spend, point estimate, standard error) is null — ineligible; never fill it in.                  |
| `Experiment start date must be before the experiment end date`       | Fix dates (change control).                                                                                       |
| `cannot exceed total channel spend`                                  | Experiment spend > the channel's total spend in `InputData`: check the mapping, currency, and model window.       |
| `spend is required for calibration but is not available`             | `InputData` has no spend for the channel's type; calibration needs it.                                            |
| `outcome is not in terms of revenue is not supported`                | Non-revenue model without `revenue_per_kpi`: add it to `InputData`, or don't calibrate.                           |
| `Invalid 'experiment_kpi_types'`                                     | Use `revenue` or `non_revenue` (underscore, not `non-revenue`).                                                   |
| `Tau must be greater than -1.0`                                      | A negative `standard_error_adjustments` pushed the total tau to ≤ −1; ask the user for another value.             |
| ``does not match the ModelSpec \`max_lag\` `` / `adstock_decay_spec` | Builder and `ModelSpec` disagree: take both from the user's `ModelSpec`.                                          |
| warning `end date ... is in the future`                              | Experiment not finished; `04_calibrate.py` stops first (skill policy).                                            |
| warning `Custom prior for channel(s) ... will be overwritten`        | A channel with an experiment was also in `custom_prior`; the template leaves it out, so check the mapping.        |

<!-- mdformat on -->

## Adjustments applied automatically

Source: the Meridian docs page "Set custom ROI priors using past experiments"
(`https://developers.google.com/meridian/docs/advanced-modeling/set-custom-priors-past-experiments`).

*   **Spend** (tau): experiment average daily spend vs. channel average daily
    spend over the model window.
*   **Recency** (tau): 52-week half-life from experiment end to last modeled
    date.
*   **Duration** (gamma and tau): share of adstock captured by the experiment
    window given `adstock_decay_spec`, `alpha`, `max_lag`.

Explain them in words; don't compute them yourself.
