# `reports/experiment_protocol.md` template

Every number comes from `locked_design.json` or `analysis_plan.json`.

```markdown
# Experiment protocol: <study>

| Field                | Value (source)                                              |
| -------------------- | ----------------------------------------------------------- |
| Design ID / SHA-256  | <plan.design.design_id> / <plan.design.sha256>              |
| meridian-geox        | <plan.meridian_geox_version>                                |
| Objective            | <plan.objective>                                            |
| Primary KPI          | <plan.primary_kpi.definition> (<kpi_type>)                  |
| Cells                | cell_k: <experiment_type>, budget_pct <x> (GO_DARK / HEAVY_UP) or budget <x> (HOLDBACK), <n treatment geos>; campaign <name> |
| Campaign lists       | geo_lists/campaign_<name>.csv (target, spend_vs_bau)        |
| Control geos         | <n> (control.csv)                                           |
| Excluded geos        | <n> (excluded.csv); reasons in plan.exclusion_reasons       |
| Test period          | <test_period.start> to <test_period.end> (inclusive)        |
| Data period          | daily, or weekly (each date the first day of its week, a <weekday>): the locked design's time_granularity |
| Cooldown             | to <cooldown_end>, or none: optional (all geos at BAU)      |
| Analysis window      | <analysis_window.start> to <analysis_window.end>; pretest ends <pretest_end_date> |
| Alpha / test type    | <plan.alpha> / <plan.test_type> (inherited from design)     |
| Design MDE (per cell)| <design.designs[cell].minimum_detectable_effect>, a fraction of the KPI (0.044 = 4.4 %) |
| Design budget        | <design.designs[cell].budget>, signed: negative = spend held back (GO_DARK) |

## Timeline
About 7-14 weeks in total (GeoX docs): planning and design (up to 2 weeks) → test (<n> days, or <n> weeks for weekly data; the docs give 3-10 weeks) → cooldown (<n> days, or none: optional, highly recommended when conversions lag the ads) and analysis (2+ weeks).

## Rules during the test
- No geo changes; control at BAU; delivery/data checks only (no interim lift).
- All changes go through change control and are logged in plan.deviations.

## Analysis commitment
Analyze once, on the pre-registered window as amended by logged deviations, with
the locked design.

## Post-test data request
After <analysis_window.end>, export data with the same period (daily, or weekly
with each week dated by its first day, complete weeks only), columns, KPI
source, and geo mapping as the design data:
- Dates: <pretest_end_date minus (3 × the design's duration - 1) days> to <analysis_window.end>; start earlier if any pretest dates will be excluded or have no data.
- Geos: all <n> control and treatment geos, with the design's IDs.
- KPI: <plan.primary_kpi.definition>.
- Spend on the campaign under test: `spend` (one cell) or `spend_cell_k` (cell k); without it there is no iCPD.
Then resume with meridian-geox-analysis. (Practice run: no campaign ran, so
there is nothing to export; say so instead.)
```
