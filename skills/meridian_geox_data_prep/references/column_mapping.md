# Column mapping synonyms

Propose a mapping, show it as a table, and confirm it at the columns and KPI
checkpoint. Matching is case-insensitive; strip spaces, `_`, `-`.

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Target        | Common source names |
| ------------- | ------------------- |
| `date`        | date, day, ds, report_date, event_date, segments.date, time_period |
| `location`    | location, geo, geo_id, region, dma, dma_code, gma, state, province, city, zip, postal_code, market |
| `conversions` | conversions, orders, transactions, purchases, sales, revenue, gross_revenue, units, signups, leads, kpi |
| `spend`       | spend, cost, cost_micros (÷ 1e6), media_spend, ad_spend, investment, budget_spent |

<!-- mdformat on -->

## Judgement calls (always ask)

*   **Several KPI candidates** (e.g. `orders` and `revenue`): list them with
    totals and ask which is primary. Only one KPI per design.
*   **Attributed columns** (`attributed_conversions`, `conv_value_last_click`,
    `all_conversions`): warn — GeoX should use raw, unattributed KPIs.
*   **Ratio KPIs** (ROAS, conversion rate, average order value): not supported.
    GeoX needs an absolute metric such as revenue or a conversion count; ask for
    the underlying totals.
*   **Revenue KPI:** iCPD will read as iROAS; record `kpi_type: revenue`.
    Otherwise `kpi_type: non_revenue`.
*   **Several spend columns:** decide which campaigns are under test. Spend for
    single-cell → `spend`; multi-cell → `spend_cell_k` per cell.
*   **`cost_micros`:** divide by 1,000,000 and say so.
