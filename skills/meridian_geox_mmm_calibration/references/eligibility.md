# Calibration eligibility and mapping

## Hard gates (stop if any fails)

Mirror Meridian's GeoX adapter
(`meridian/model/calibration/adapters/meridian_geox.py`) and `ExperimentResult`
/ `ExperimentInfo`:

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Gate                               | Source of truth                            | If it fails                                                       |
| ---------------------------------- | ------------------------------------------ | ----------------------------------------------------------------- |
| Exactly one cell                   | Adapter rejects multi-cell results         | Not supported. Calibrate from a single-cell study.                |
| `icpd` present                     | Adapter requires iCPD                      | Re-run analysis with spend data (`spend` column for single cell). |
| `estimated_bau_spend` present, > 0 | Adapter + `ExperimentInfo.total_spend > 0` | Check spend in the pretest and test windows (see below).          |
| `standard_error` > 0               | `ExperimentResult`                         | Ineligible.                                                       |
| point + 1.96 × SE ≥ 0              | `ExperimentResult` (95 % CI upper bound)   | Significantly negative: ineligible; discuss the result instead.   |
| start < end                        | `ExperimentInfo`                           | Fix the window (change control).                                  |
| Experiment finished (skill policy) | Meridian only warns on a future end date   | `04_calibrate.py` stops: wait until the test (and cooldown) ends. |

<!-- mdformat on -->

GeoX leaves `estimated_bau_spend` null when the cell has no spend data or no
pretest or test days, when a GO_DARK or HEAVY_UP cell's predicted treatment
spend is ≤ 0, or when a HOLDBACK cell's treatment geos have no pretest
conversions (≤ 0); a HOLDBACK cell with no test spend in its treatment geos
gives 0. Check spend in the pretest and test windows (and, for HOLDBACK, the
treatment geos' pretest conversions), then re-run the analysis.

An inconclusive (wide-CI) result that passes the gates **is** eligible: a wide
standard error still carries information, and the builder widens it further with
the automatic adjustments. With no `baseline_prior` (the default), though,
Meridian discards the probability mass below 0, so a wide or near-zero result is
pulled upward: report the calibrated prior's mean (printed by the script) next
to the experiment's estimate. Passing an explicit `baseline_prior` is the user's
decision (Meridian docs page "Set custom ROI priors using past experiments",
`https://developers.google.com/meridian/docs/advanced-modeling/set-custom-priors-past-experiments`).

## Checks at the channel and KPI mapping checkpoint

*   **Marginal lift** (`calibration_warnings: marginal_lift_estimand`): HEAVY_UP
    and go-dim measure marginal, not average, ROI. Meridian's docs recommend
    against calibrating them. Proceed only with explicit consent and note it in
    the report.
*   **KPI compatibility** (experiment `kpi_type` vs. model `kpi_type`):
    *   Revenue model: the experiment must be `revenue`. A revenue model's
        `InputData` always holds `revenue_per_kpi` (all ones), so Meridian
        raises no error for a `non_revenue` experiment and uses its
        KPI-per-dollar iCPD as ROI. Stop: re-run the GeoX analysis on a revenue
        KPI (so that iCPD is iROAS), or don't calibrate.
    *   Non-revenue model: `revenue_per_kpi` must be in `InputData` (Meridian
        raises otherwise, for any experiment), and a `non_revenue` experiment
        is scaled by its mean.
    *   Either way, the experiment KPI must have the MMM KPI's definition and
        unit (for example the same conversion action).
*   **Time overlap:** recency adjustment widens priors for older experiments; an
    experiment after the last modeled date gets no recency adjustment.

## When there is no 1:1 mapping

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Situation                                                      | What to do                                                                                                   |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Experiment name ≠ model channel name                           | List `InputData.get_all_paid_channels()` and ask which one. Never guess by string similarity alone.          |
| Experiment covered **part** of a channel (subset of campaigns) | Allowed. The spend adjustment compares experiment vs. channel spend rates and widens the prior. Disclose it. |
| Experiment covered **several** model channels                  | Meridian can't split one result: see **Mixed-channel experiments** below.                                    |
| Channel is organic / non-media / control variable              | Not calibratable (paid media and RF only).                                                                   |
| Model channel is RF                                            | Allowed — the same call applies; the prior goes into `roi_rf`.                                               |

<!-- mdformat on -->

**Mixed-channel experiments.** Meridian can't split one result across channels,
and its docs flag an experiment that mixes channels as hard to read for any one
of them (Meridian docs page "Calibrate treatment priors",
`https://developers.google.com/meridian/docs/advanced-modeling/roi-priors-and-calibration`).
Offer: model those channels as one channel; calibrate the dominant channel with
a user-chosen `standard_error_adjustments` for the mix (only with explicit
consent, disclosed in the report); or skip calibration.

Record every mapping decision in `reports/calibration_report.md`.
