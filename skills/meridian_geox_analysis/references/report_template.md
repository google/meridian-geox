# `reports/analysis_report.md` template (≈ 2 pages)

```markdown
# GeoX analysis report: <study>
meridian-geox <version> · design_id <id> · design sha256 <12> · data sha256 <12>
Pre-registered: <yes | no (retrospective plan, written after the test)>

## Headline
<one sentence per cell, with the significance language from SKILL.md step 5>

## Results (vs. shared control)
| Cell | Type | Metric | Point | CI lower | CI upper | p-value |
| ---- | ---- | ------ | ----- | -------- | -------- | ------- |
| cell_1 | HOLDBACK | lift | … | … | … | … |
| cell_1 | HOLDBACK | percent_lift | … | … | … | … |
| cell_1 | HOLDBACK | iCPD (iROAS) | … | … | … | … |

alpha <alpha>, <test_type> (inherited from the design); one-sided: CI upper is
"none (one-sided)". Significance (lift CI): <decision per cell; any flags>.
Design MDE (relative, compare with percent_lift): <…>. Estimated BAU spend: <…>.

## Figures
![cell_1](../figures/analysis_cell_1.png)
Interactive report: [analysis_report.html](analysis_report.html) (omit if the script skipped it)

## Method
TBR with design-aware placebo inference on <daily | weekly> data; analysis window <start> to <end>
(pretest ends <date>); exclusions: geos <n> (design), dates <list> (manual +
analysis outliers); quality-check setting <…>, detected outlier dates <list>
(dropped | kept); design date exclusions carried over: <yes | no>; settings
changed from library defaults: <none | list (label the run, e.g. fast
profile)>; library warnings: <none | list>.

## Deviations from the plan
<none | each with reason>

## Limitations
- Multi-cell: no head-to-head comparison.
- <placebo warnings, data issues, delivery issues>
- HEAVY_UP/go-dim measure marginal, not average, returns.
- <not pre-registered, if the plan was written after the test>

## Next steps
<calibration eligibility; next test suggestions>
```

Number check: every figure in the report must equal a value in
`analysis_result.json` (after display rounding).
