# Inconclusive results playbook

A result is inconclusive when the **lift** CI includes 0
(`significance.decision` is `inconclusive`). For a one-sided test, that means
its lower bound is ≤ 0. This is the library colabs' rule. The p-value and the
percent-lift CI come from slightly different placebo calculations and can
disagree with the lift CI near the threshold: report that as a borderline result
(`significance.flags`) and give both numbers.

1.  **Wording:** "The test could not detect an effect at α = <alpha>." Not "no
    effect" — the test may be too small to see a real effect.
2.  **Range in business units:**
    *   Two-sided: "The data are consistent with anything from `<lower>` to
        `<upper>` extra `<KPI>` (or iCPD `<lower>`–`<upper>`)."
    *   One-sided (`upper_bound` is null): "The data are consistent with an
        effect of at least `<lower>` extra `<KPI>`; a one-sided test sets no
        upper bound." Never quote infinity, null, or an invented number as the
        upper end.
3.  **Compare with the design:** quote the cell's `design_mde_relative`. It is
    relative, so compare it with `percent_lift`, never with `lift`. If the
    plausible effect is below the MDE, the test was not sized to see it. The MDE
    includes a power margin, so it is larger than the CI half-width the design
    expected. The CI isn't symmetric, so compare each side of a two-sided
    percent-lift CI (point to lower, point to upper) with the MDE: a side wider
    than the MDE means the data were noisier than planned, so look for causes.
    With a cooldown, `percent_lift` spans more days than the MDE assumed (the
    test period only), so the comparison is approximate. For a one-sided test,
    compare only the point estimate with the MDE.
4.  **Check causes (facts only):**
    *   delivery violations (spend in dark/holdout geos, budget not applied);
    *   data feed gaps, late conversions (was cooldown included?);
    *   `library_warnings` (e.g. few valid placebos); analysis-stage outlier
        dates (`quality_check.detected_outlier_dates`);
    *   deviations logged during the test.
5.  **Next steps:**
    *   longer test or larger treatment share (`max_conversions_percent`),
        higher budget, or a shallower KPI in the next design;
    *   calibrate the MMM with this result anyway — a wide standard error still
        carries information (if calibration gates pass);
    *   keep running the business decision on prior evidence and say so.
6.  **Never:** re-slice geos, shorten or shift the window, drop "bad" geos, or
    switch KPI to find significance. Any post-hoc analysis is labelled
    exploratory and logged as a deviation.

## Alpha cases

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Design test type | Lift CI                        | Reading                                                                                 |
| ---------------- | ------------------------------ | --------------------------------------------------------------------------------------- |
| TWO_SIDED        | excludes 0                     | Significant; direction from the CI.                                                     |
| TWO_SIDED        | includes 0                     | Not detectable at that alpha.                                                           |
| ONE_SIDED        | lower bound > 0                | Significant positive lift (for GO_DARK, KPI lost while dark).                           |
| ONE_SIDED        | lower bound ≤ 0                | Not detectable at that alpha; a one-sided test can't show the campaign hurting the KPI. |
| any              | `significance.flags` not empty | Borderline: report the CI and the p-value; don't call it settled.                       |

<!-- mdformat on -->

Never change alpha or test type after seeing results; they are inherited from
the design and pre-registered in `analysis_plan.json`.
