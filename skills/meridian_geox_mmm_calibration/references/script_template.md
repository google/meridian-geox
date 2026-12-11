# `scripts/04_calibrate.py` template

```python
"""Builds calibrated ROI priors from a GeoX result (meridian-geox-mmm-calibration)."""

import dataclasses
import datetime
import hashlib
import json
import pathlib
import warnings

from meridian.model import prior_distribution
from meridian.model.calibration import prior_builder

ROOT = pathlib.Path("geox_project")
warnings.simplefilter("always")  # surface Meridian UserWarnings

# ---- CONFIG (confirmed at the channel and KPI mapping checkpoint) ----
CHANNEL = "<model channel name>"
ADSTOCK_ALPHA = 0.5  # point estimate of the user's alpha prior for CHANNEL (0.5 = default Uniform(0, 1))
POINT_ESTIMATE_ADJUSTMENT = None  # only if the user asked
STANDARD_ERROR_ADJUSTMENT = None  # only if the user asked
# ------------------------------------


def load_input_data():
  """Re-use the user's Meridian data loader (from their model-building script)."""
  raise NotImplementedError("Paste the InputData loader from the model-building script here.")


def load_model_spec(input_data):
  """Re-use the user's ModelSpec (from their model-building script)."""
  raise NotImplementedError("Paste the ModelSpec from the model-building script here.")


def user_roi_priors(model_spec, input_data):
  """Maps each paid channel to the user's ROI prior, kept for uncalibrated channels."""
  priors = {}
  for dist, coord in ((model_spec.prior.roi_m, input_data.media_channel),
                      (model_spec.prior.roi_rf, input_data.rf_channel)):
    if coord is None:
      continue
    if isinstance(dist, prior_distribution.IndependentMultivariateDistribution):
      raise SystemExit("The ROI prior combines distributions: ask the user for each channel's prior.")
    for i, channel in enumerate(coord.values):
      priors[str(channel)] = dist[i] if dist.batch_shape.as_list() else dist
  return priors


path = ROOT / "artifacts" / "analysis_result.json"
result = json.loads(path.read_text())
print("analysis_result.json sha256:", hashlib.sha256(path.read_bytes()).hexdigest())
cand = result.get("calibration_candidate")
if cand is None:
  raise SystemExit(f"Not eligible for calibration: {result.get('calibration_ineligible_reasons')}")
if cand["kpi_type"] not in ("revenue", "non_revenue"):  # Meridian's strings
  raise SystemExit(f"kpi_type must be 'revenue' or 'non_revenue', not {cand['kpi_type']!r}.")
if datetime.date.fromisoformat(cand["end_date"]) > datetime.date.today():  # skill policy; Meridian only warns
  raise SystemExit(f"The experiment ends on {cand['end_date']}, after today: calibrate once the test "
                   "(and any cooldown) has ended.")
if result.get("calibration_warnings"):
  print("WARNINGS (confirm at the channel and KPI mapping checkpoint):", result["calibration_warnings"])

input_data = load_input_data()
user_spec = load_model_spec(input_data)
paid = sorted(input_data.get_all_paid_channels())
print("paid channels:", paid, "| model kpi_type:", input_data.kpi_type)
if CHANNEL not in paid:
  raise SystemExit(f"{CHANNEL!r} is not one of the model's paid media or RF channels {paid}: confirm the channel and KPI mapping.")
if input_data.kpi_type == "revenue" and cand["kpi_type"] == "non_revenue":
  raise SystemExit("Revenue model, non-revenue experiment: Meridian would use the iCPD (KPI per dollar) as ROI. "
                   "Re-run the GeoX analysis on a revenue KPI, or don't calibrate.")
is_rf = input_data.rf_channel is not None and CHANNEL in input_data.rf_channel.values
prior_type = user_spec.effective_rf_prior_type if is_rf else user_spec.effective_media_prior_type
if prior_type != "roi":
  raise SystemExit(f"{CHANNEL!r} uses {prior_type!r} priors, not ROI priors: ask the user before switching (channel and KPI mapping).")

builder = prior_builder.CalibrationBuilder(
    input_data,
    # Uncalibrated channels keep the user's priors; CHANNEL gets the calibrated one.
    custom_prior={c: p for c, p in user_roi_priors(user_spec, input_data).items() if c != CHANNEL},
    adstock_decay_spec=user_spec.adstock_decay_spec,  # must match the ModelSpec
    alpha=ADSTOCK_ALPHA,
    max_lag=user_spec.max_lag,  # must match the ModelSpec
)
builder.with_incrementality_experiment_result(
    CHANNEL,
    point_estimates=cand["point_estimate"],  # the iCPD as is: never inverted
    standard_errors=cand["standard_error"],
    experiment_kpi_types=cand["kpi_type"],
    experiment_total_spends=cand["total_spend"],
    experiment_start_dates=cand["start_date"],
    experiment_end_dates=cand["end_date"],  # inclusive; a weekly test: the final week's last day
    point_estimate_adjustments=POINT_ESTIMATE_ADJUSTMENT,
    standard_error_adjustments=STANDARD_ERROR_ADJUSTMENT,
)
priors = builder.build()

# For the report: the channel's calibrated prior and the experiment before and after adjustments.
joint = priors.roi_rf if is_rf else priors.roi_m
i = list((input_data.rf_channel if is_rf else input_data.media_channel).values).index(CHANNEL)
print("calibrated prior:", joint.distributions[i], "| mean:", float(joint.mean()[i]), "| sd:", float(joint.stddev()[i]))
for exp in joint.calibration_outputs[i].experiments:
  print("experiment:", exp.raw_experiment_result, "-> adjusted:", exp.adjusted_experiment_result)
  print("  tau spend/recency/duration:", exp.tau_spend, exp.tau_recency, exp.tau_duration,
        "| gamma duration:", exp.gamma_duration)

calibrated = {k: v for k, v in (("roi_m", priors.roi_m), ("roi_rf", priors.roi_rf)) if v is not None}
model_spec = dataclasses.replace(  # keeps the user's other priors and settings
    user_spec, prior=dataclasses.replace(user_spec.prior, **calibrated)
)
print("ModelSpec ready; hand off to the Meridian model-building skill to fit.")
```

Report in `calibration_report.md`: `max_lag` and `adstock_decay_spec` (from the
user's `ModelSpec`), `alpha` (the point estimate of the user's alpha prior, or
the 0.5 default), `baseline_prior=None` (improper flat prior on ROI > 0; mass
below 0 is discarded), that uncalibrated channels keep the user's ROI priors
(Meridian's default `LogNormal(0.2, 0.9)` where they set none), and the printed
calibrated prior next to the experiment's raw and adjusted estimates. The script
writes no file: the fitting step rebuilds `model_spec` by running it.
