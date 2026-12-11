# Interpreting `design_metrics`

One row per (design, cell). Rows are ordered by design rank, then cell.

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Column                      | Meaning (business wording)                                                                                                          | How to read it                                                                                                                   |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `design_id`                 | UUID of the design (categorical → `str()`).                                                                                         | Changes every run. Keep it out of the chat; call designs Option 1–5.                                                             |
| `cell`                      | `cell_1`, `cell_2`, …                                                                                                               |                                                                                                                                  |
| `design_methodology`        | e.g. `STRATIFIED_SAMPLING-TBR`.                                                                                                     |                                                                                                                                  |
| `r2`                        | Out-of-sample fit of the treatment-vs-control model on held-out pretest data.                                                       | Passed `min_r2` (default 0.8) by construction.                                                                                   |
| `mde`                       | Minimum detectable effect as a **fraction** (0.05 = 5 % lift).                                                                      | Compare with the lift the user realistically expects. MDE > expected lift → under-powered.                                       |
| `mde_abs`                   | Same, in KPI units: `mde` × the treatment geos' KPI in the last `experiment_duration` days of pretest data.                         |                                                                                                                                  |
| `p_value (AA)`              | A/A test p-value on pretest data.                                                                                                   | ≥ alpha by construction (no pre-existing difference detected).                                                                   |
| `budget`                    | HOLDBACK: `mde_abs × CpIC` you entered. GO_DARK/HEAVY_UP: treatment-geo spend in the same window × `budget_pct` (negative = saved). | Compare with the user's budget yourself — not enforced.                                                                          |
| `design_implied_cpic`       | \|budget ÷ mde_abs\|.                                                                                                               | HOLDBACK: equals the CpIC entered. GO_DARK/HEAVY_UP: below expected CpIC → likely under-powered.                                 |
| `treatment_conversions_pct` | Share of conversions in treatment geos in the same window, **0–100**.                                                               | Business at risk. `max_conversions_percent` (a 0–1 fraction) caps it on a different pretest window, so it can be slightly above. |
| `treatment_geo_count`       | Number of treatment geos in the cell.                                                                                               |                                                                                                                                  |

<!-- mdformat on -->

## Ranking

Candidates are generated (stratified or random), fast-scored by R², the top
`n_ranked_candidates` are fully scored, those failing `min_r2` or the A/A test
are dropped, and the rest are sorted by their **largest per-cell `mde`**,
smallest first. Lower is better because a smaller lift can be detected.

## Explaining why a design is recommended

Use only library numbers. A good explanation covers:

*   detectable lift (`mde`) vs. the lift the user expects;
*   spend needed (`budget`) vs. the user's budget;
*   business exposed (`treatment_conversions_pct`, `treatment_geo_count`);
*   fit quality (`r2`) and A/A (`p_value (AA)`);
*   automatic exclusions that apply to every design.

Quote the library numbers in `design_report.md`; in the design lock question,
follow [explaining the options](#explaining-the-options). Example phrasing:
"Option 2 is the best design within your budget: of the designs you can afford,
it can spot the smallest lift. Option 1 can spot a slightly smaller lift, but it
costs more than your budget."

## Explaining the options

Use this as the text of the design lock question, not as a message before it.
Write for someone who doesn't know much about statistics and has to choose:
describe what each option means in practice and when they would pick it.

1.  **Open with how to choose.** One sentence on what the options are (different
    ways to split the geos into a group that gets the change and one that
    doesn't), then the questions that decide it:
    *   **Will the test be able to see the result?** Explain MDE (minimum
        detectable effect): the smallest lift in the KPI the test can reliably
        spot. Lower is better. If the real lift is smaller than the MDE, the
        test will likely come back inconclusive, even if the campaign worked.
    *   **Can you afford it?** Whether each design's `budget` fits the user's
        budget (the library doesn't check this). If no budget was set, say so
        once.
2.  **One short paragraph per option**, headed by its option number (Option 1 is
    rank 1; never the `design_id`) and its label, if any (from library outputs
    only; one design can hold several):

    *   **Best within budget (recommended):** the highest-ranked returned design
        (up to `design_output_count`, 10 by default) whose every cell's `budget`
        fits the user's budget (no budget given → rank 1). If it ranks below 5,
        it is shown after the top 5: say the higher-ranked designs exceed the
        budget.
    *   **Lowest MDE:** rank 1 (the library ranks designs by their largest
        per-cell MDE).
    *   **Lowest budget:** the smallest total `budget`, only when the user set a
        budget. Compare in whole currency units; a tie goes to the higher-ranked
        design.

    Say what the user gets (the lift it can spot, the spend, and how many geos
    and how much of the business get the change), what they give up compared
    with the recommended option, and when they would choose it. Options with the
    same MDE and number of test geos at the precision shown can share one
    paragraph ("Options 3, 4 and 5").
3.  **End with a bottom line:** which option to pick if they're unsure (the
    recommended one), and what would make another option the better pick.

Keep numbers to the MDE (as a percentage), the budget, and the number of test
geos. Explain R² or the A/A p-value only if the user asks: R² is how well the
control geos predicted the test geos before the test (higher is better); the A/A
p-value checks that the two groups weren't already different before the test (a
design passes when it is at least alpha).

Example (no budget set):

> The software tried many ways to split your regions into a group that sees the
> new ads and a group that doesn't; these are the 5 best. Two questions decide
> it:
>
> 1.  **Will the test be able to see the result?** Each design has an MDE
>     (minimum detectable effect): the smallest increase in orders it can
>     reliably spot. Lower is better. If the campaign lifts orders by less than
>     the MDE, the test will likely come back inconclusive, even if the campaign
>     worked.
> 2.  **Can you afford it?** You didn't set a budget, so all five fit.
>
> **Option 1 — Recommended: the best design within your budget, and the one with
> the lowest MDE.** It gives you the best chance of seeing whether the campaign
> works: it can spot a lift in orders as small as `<mde>` %. The ads would run
> in `<n>` regions, about `<share>` % of your orders. If you're unsure, choose
> this one.
>
> **Option 2 — almost the same as Option 1.** It can spot a lift of `<mde>` %
> but puts the ads in one more region. There's no strong reason to prefer it.
>
> **Options 3, 4 and 5 — also almost the same.** Each can spot a lift of about
> `<mde>` % and uses `<n>` regions. Solid backups, but none beats Option 1.
>
> **Bottom line:** the five designs are close, so you can't go far wrong. Option
> 1 spots the smallest effect and uses the fewest regions, so pick it.

## Exploratory label

Any metrics from a run with `n_candidates=1000` must be marked "EXPLORATORY —
not for locking" in tables and reports. In the chat, call it "an early look, not
the final list".
