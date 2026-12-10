# Interpreting results

Every number quoted must come from `AnalysisResult` (via
`analysis_result.json`). Use `alpha` from the result's config.

## Per cell (vs. the shared control)

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Metric                  | Plain-language reading                                                                                                                         |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `lift`                  | "The campaign drove about <point> extra <KPI> (CI <lower> to <upper>) over <start>–<end>."                                                     |
| `percent_lift`          | "That is <point×100> % above what we'd expect without it (CI …)."                                                                              |
| `percent_lift`, GO_DARK | "Pausing spend cost about <point×100> % of the KPI expected with ads running (CI …)."                                                          |
| `icpd`                  | Non-revenue: "<point> extra <KPI> per <currency> of incremental spend." Revenue: "iROAS <point> (<currency> back per incremental <currency>)." |
| `p_value`               | Compared with alpha (and test type) inherited from the design.                                                                                 |

<!-- mdformat on -->

For GO_DARK, lift reflects what was **lost** in dark geos (the library adjusts
sign by experiment type) — phrase it as the value of the paused spend. For
HEAVY_UP, the result is the **marginal** return of the extra spend, not the
average return of the channel.

iCPD divides lift by the cumulative incremental spend: the treatment geos' spend
minus the BAU spend that TBR predicts for them from the control geos (for
GO_DARK, the spend removed). It is not lift per unit of total spend.

A one-sided test has no upper bound (`analysis_result.json` stores it as null):
write the CI as "at least <lower>" and say nothing about the upper end, never
null, infinity, or an invented number. The p-value is reported next to the CI;
the lift CI decides (below).

## Significance language

The **lift** CI decides (`significance.decision`), as in the library colabs.

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Situation                             | Say                                                                                                             |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Lift CI excludes 0                    | "Statistically significant at α = <alpha>."                                                                     |
| Lift CI includes 0                    | "Not detectable at α = <alpha>" — then SKILL.md step 6 (inconclusive results).                                  |
| `significance.flags` not empty        | "Borderline at α = <alpha>": the p-value or the percent-lift CI disagrees with the lift CI. Give both numbers.  |
| Point estimate outside its CI         | Say so and call the result borderline: the equal-tailed placebo CI can exclude the estimate. Give both numbers. |
| Significant but CI lower bound near 0 | Significant; magnitude uncertain — quote the range, not just the point.                                         |

<!-- mdformat on -->

Never say "no effect", "proved", or "guaranteed".

## Sanity checks to report

*   **Pretest fit:** chart 1 (observed vs. counterfactual) should overlap in the
    pretest; chart 2 (pointwise difference) should hover around 0.
*   **Trajectory:** chart 3 cumulative lift usually grows during the test.
*   **CI width vs. design MDE:** compare the percent-lift CI with
    `design_mde_relative` (both relative; never compare the MDE with `lift`).
    The CI isn't symmetric, so compare each side (point to lower, point to
    upper). With a cooldown, `percent_lift` spans more days than the MDE
    assumed (the test period only), so the comparison is approximate. If the CI
    is much wider than the MDE implied, check data issues, delivery problems, or
    `library_warnings`.
*   **Spend:** compare actual test spend with the plan (delivery).

## Multi-cell

Report each cell separately against control. Don't rank cells or compare CIs for
overlap — there is no head-to-head test. If the user asks "which is better?",
explain the limit: answering it needs a new test designed for that comparison
(`meridian-geox-design`).
