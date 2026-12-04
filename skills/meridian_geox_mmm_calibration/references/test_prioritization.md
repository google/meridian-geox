# Test prioritization (MMM → GeoX, optional)

Goal: suggest which channels to geo-test next with Meridian's official channel
calibration recommendation (google-meridian ≥ 2.0.0; Meridian docs page "Channel
calibration recommendation and score",
`https://developers.google.com/meridian/docs/post-modeling/channel-recommendation`).
Don't rank channels with metrics of your own.

## Run the recommendation

Start from the user's fitted Meridian model `mmm` (for example loaded with
`meridian_serde.load_meridian(path)` from `meridian.schema.serde`):

```python
from meridian.analysis.review import reviewer

summary = reviewer.ModelReviewer(
    model_context=mmm.model_context, inference_data=mmm.inference_data
).run()
recs = summary.channel_calibration_recommendations  # [] = the checks didn't run
scores = summary.channel_calibration_scores  # 0-100; lower = calibration helps more
shortlist = sorted(summary.channels_recommended_for_calibration, key=scores.get)
print("recommended (score < 67.5):", [(ch, round(scores[ch], 1)) for ch in shortlist])
for rec in recs:
  print(rec)  # score and the four criteria per channel; REVIEW = flagged
```

If `recs` is empty, the recommendation is unavailable: Meridian skips these
checks when the model didn't converge or when a non-revenue model has no
`revenue_per_kpi` (which calibration needs too). Say so, and don't rank the
channels another way.

## Shortlist rules

1.  Start from the recommended channels, lowest score first, and show which
    criteria each one flags as contributors (implausibly high or low ROI,
    high-variance ROI, potential bias). Channels that the model already
    calibrates are left out. For borderline channels (criteria flagged but not
    recommended, or the reverse), point to the channel calibration plots in the
    Model Health report
    (`summary.output_model_health_card(filename=..., filepath=...)`).
2.  Confirm with the user which channels can be geo-targeted (paid search,
    YouTube, display, and social usually can; national-only buys such as
    national TV without geo splits or sponsorships usually can't). Drop the
    rest.
3.  Suggest an experiment type. Existing spend: a full GO_DARK, whose zero-spend
    counterfactual matches the MMM's ROI; HEAVY_UP or a partial go-dark only if
    going dark isn't feasible, with the warning that Meridian's docs recommend
    against calibrating marginal-lift results. New spend: HOLDBACK.
4.  Present a table: channel, calibration score, flagged criteria,
    geo-targetable (the user's answer), suggested experiment type.

Hand the chosen channel to `meridian-geox-design`. Any CpIC the design needs
must come from the user or the MMM — never invented.
