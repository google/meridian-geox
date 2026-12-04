# Geo mapping and granularity (bring your own mapping)

No geo taxonomy is bundled (DMA is proprietary; other tables need legal review).
The user supplies the mapping table; the skill validates and reports.

## When to recommend aggregation

*   More than 500 geos — the library's "Too Many Geos" quality warning.
*   Sub-DMA units (ZIP, postal code, city): high contamination risk (people
    travel across small units) and many zero-response days.
*   Units the ad platforms can't target consistently (GeoX docs page
    "Implementation of geo testing", cross-platform compatibility).

Explain the trade-off: smaller units → more statistical power but more
contamination; very large units (countries, states in small markets) → low power
and expensive tests.

## Procedure

1.  Load the mapping table (`source_geo` → `target_geo`), both as `str`. Drop
    rows with an empty cell (they map nothing, so their source geos count as
    unmapped) and exact repeated rows (a repeated row would double-count that
    geo), and report how many of each you dropped.
2.  Report:
    *   match rate = mapped source geos ÷ all source geos;
    *   share of total KPI (and spend) in unmapped geos.
3.  If the unmapped KPI share is material, stop and ask (fix the table, or
    exclude unmapped geos with a recorded reason). Default on a generic
    approval: drop the unmapped geos and report their KPI share.
4.  Many-to-one: sum `conversions` and spend per (date, target_geo).
5.  Many-to-many (one source in several targets): **never split** without a rule
    from the user (e.g. population weights they provide). Record the rule in the
    report.
6.  Re-profile the aggregated data (geo count, date range).

The prep script implements this procedure: set `MAPPING_PATH` (and
`DROP_UNMAPPED_GEOS` if the user agreed) in the `CONFIG` block of
`scripts/01_prepare_data.py`, so that a re-run on post-test data aggregates to
the same geos as the design.
