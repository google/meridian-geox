# Troubleshooting: when no design fits

Condensed from the GeoX docs pages "Troubleshoot design output issues"
(`https://developers.google.com/meridian/geox/troubleshooting`) and "Configure
your preferred design"
(`https://developers.google.com/meridian/geox/config-your-preferred-design`);
ladder steps 4 and 6 come from "Types of experiments"
(`https://developers.google.com/meridian/geox/types-of-experiments`) and
"Implementation of geo testing"
(`https://developers.google.com/meridian/geox/implementation-of-geo-testing`).

## Library errors → meaning

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Message (substring)                                                      | Meaning                                                                                                                       | First things to try                                                                                    |
| ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `Data validation failed: [...]`                                          | Input broke a hard rule (schema, dates, geos, alpha/power/`min_r2`, CpIC ≤ 0, `max_conversions_percent` ≥ 0.5, spend column). | Read each message; fix data or config.                                                                 |
| `but data has a modal date interval`                                     | `time_granularity` doesn't match the data's period (1 day for daily data, 7 days for weekly data).                            | Use the period that data prep recorded (`TIME_GRANULARITY`); never split weeks into days or sum days.  |
| `must be a positive multiple of 7 days` / `minimum required 2 periods`   | Weekly data: the duration isn't whole weeks, or is shorter than 2 weeks.                                                      | Whole weeks, at least 2 (`datetime.timedelta(weeks=N)`).                                               |
| `Irregular date intervals detected`                                      | Weekly data with dates on different weekdays.                                                                                 | Back to data prep: every week dated by its first day.                                                  |
| `Need at least 3 * experiment duration dates`                            | Too little history: the data needs 3 × the duration in periods (days, or weeks for weekly data), counting every date.         | Shorter test or more history.                                                                          |
| `Weekly patterns are not supported`                                      | Releases up to 1.0.1 take daily data only.                                                                                    | Daily data, or a meridian-geox version with weekly support.                                            |
| `but has positive budget_pct` / `but has negative budget_pct`            | Raised on its own: the `budget_pct` sign doesn't match the cell's type.                                                       | Negative for GO_DARK, positive for HEAVY_UP; a fraction (-1.0 = fully dark), never `-100`.             |
| `Could not find enough valid candidates satisfying design constraints`   | Constraints/slope filter left no candidates.                                                                                  | Loosen `max_conversions_percent` (< 0.5), fewer forced-control geos, fewer cells.                      |
| `At least 2 distinct valid candidates are needed` (versions after 1.0.1) | Constraints/slope filter left fewer than 2 distinct candidates.                                                               | Same as the row above.                                                                                 |
| `Not enough geos to satisfy minimum treatment geos per cell constraint`  | RANDOM only: too few treatment slots (geo count × `max_conversions_percent`, rounded down) for 2 geos per cell.               | Raise `max_conversions_percent` (< 0.5); fewer cells or forced-control geos; finer geo unit.           |
| `No designs passed the min R2 check`                                     | Pretest fit too poor.                                                                                                         | Fix data quality; longer pretest; coarser geo unit; shallower KPI.                                     |
| `No designs passed the A/A test`                                         | Pre-existing differences between groups.                                                                                      | Fix data anomalies (exclude bad dates/geos, with reasons); longer pretest (e.g. 3× → 6× the duration). |
| `Only N designs passed …` (warning)                                      | Fewer designs than `design_output_count`.                                                                                     | Report it; usable if metrics fit.                                                                      |

<!-- mdformat on -->

## Ladder when the MDE is too large or the budget doesn't fit

Try in order and re-run the design after each step; compare runs that change
the search on the same data (duration, `max_conversions_percent`, cells) with
`compare_designs`:

1.  **Budget.** HOLDBACK: a design's `budget` is `mde_abs × CpIC`, so raising
    the `Constraints` budget changes no output (it only feeds the over-budget
    warning); check whether the user can fund the design's `budget`. GO_DARK /
    HEAVY_UP: a deeper cut or a larger increase in `budget_pct` raises `budget`
    and `design_implied_cpic`, not the MDE, so a less efficient campaign can
    still be detected (a full go-dark, -1.0, is already the maximum).
2.  **Extend the duration** (`experiment_duration`; whole weeks for weekly
    data) or **raise `max_conversions_percent`** (must stay < 0.5) to collect
    more incremental conversions.
3.  **Use a shallower KPI** (add-to-cart, leads, page views) with more volume —
    if the campaign moves it.
4.  **Use fewer cells.**
5.  **Fix data quality** (outlier dates, zero-heavy geos, missing days or
    weeks).
6.  **Rethink the geo unit** (aggregate noisy small geos; or finer units if
    contamination risk is low).

Additional sensible options:

*   **Seasonal / "untouchable" periods:** use HEAVY_UP instead of GO_DARK, or a
    partial go-dark ("go-dim", e.g. `budget_pct=-0.2`) — this measures the
    marginal slice, not total efficiency. Start before and end after the peak.
*   **Highly seasonal businesses:** use ≥ 1 year of pretest data and check the
    design on last year's peak.

## Never

*   Never relax `min_r2`, the A/A filter (p ≥ alpha), or `slope_tolerance`
    silently. For `min_r2`, the docs allow 0.75 or 0.70 when nothing passes at
    0.8: only with expert sign-off and a recorded deviation, and never below 0.5
    (a poor pretest fit inflates inference error).
*   Never raise live campaign budgets just before the test (breaks BAU). Raise
    first, collect new pretest data under the new BAU, then design.
*   Never hand-edit geo lists or force geos into treatment.
