# Launch checklist

Condensed from the GeoX docs page "Implementation of geo testing"
(`https://developers.google.com/meridian/geox/implementation-of-geo-testing`,
freshness 2026-10-09), which links to the Google Ads Help Center's step-by-step
campaign implementation guide
(`https://support.google.com/google-ads/answer/18073432`), and from the GeoX
FAQs (`https://developers.google.com/meridian/geox/faqs`) for capped budgets.

## `reports/launch_checklist.md`

```markdown
# Launch checklist: <study> (design_id <id>, sha256 <first 12>)

## Timeline (GeoX docs: about 7-14 weeks in total)
Planning and design (up to 2 weeks) → test <start> to <end> (<n> days, or <n> weeks for weekly data; the docs give 3-10 weeks, including any campaign warm-up) → cooldown, if planned (<end+1> to <cooldown_end>), and analysis (2+ weeks)
The cooldown is optional but highly recommended when conversions lag the ads.

## Before launch (planning, up to 2 weeks)
- [ ] KPI is raw/unattributed and matches analysis_plan.json primary_kpi
- [ ] Campaigns under test align with the MMM channel to calibrate (if any)
- [ ] Campaigns not enrolled in overlapping lift / holdout studies
- [ ] Geo unit is targetable on every participating platform
- [ ] One geo list per campaign loaded (campaign_<name>.csv): target only the rows with target = True
- [ ] Planned spend set where spend_vs_bau ≠ 1 (go-dim: cut, heavy-up: raise); go-dark geos (target = False) removed from location targeting, campaign not paused
- [ ] Capped daily budget: campaign duplicated so that each copy has its own budget (restricting the geos of a capped campaign re-spends the saved budget in control geos); modified directly only if uncapped
- [ ] Broad national targets removed; positive geo targeting only
- [ ] Location option = "Physical Presence: People located within your targeted locations"
- [ ] Local/offline marketing balanced between groups (geos that can't be balanced belong in the design's exclusions; after the lock, raise it through change control)
- [ ] Start/end timestamps synchronized across platforms
- [ ] Weekly data: the test starts on <weekday>, the first day of each data week; the test and cooldown are whole weeks
- [ ] Automated bidding learning period accounted for in duration

## Test period (<start> to <end>, <n> days; weekly data: <n> weeks)
- [ ] No geo additions, removals, or swaps
- [ ] Control geos stay at BAU
- [ ] Optional delivery/data checks at ~25/50/75 % (weekly data: after whole weeks; no lift)
- [ ] Every change logged as a deviation (change control)

## Cooldown, if planned (<end+1> to <cooldown_end>)
- [ ] All geos at their existing BAU: go-dark and go-dim geos return to full spend, heavy-up geos drop back
- [ ] HOLDBACK: the new campaign stays off in control and excluded geos until <cooldown_end>; at BAU it is off in treatment geos too

## Hand-off
- [ ] Post-test data export requested: same columns, same geo mapping, same
      period (weekly data: each week dated by its first day), covering
      ≥ 3 × duration of pretest + test + any cooldown
```

## `scripts/03a_inflight_check.py` (delivery and data only)

Input: `artifacts/inflight_data.csv`, an early cut of the post-test export (same
columns, geo mapping, period, and pretest window, through the latest day; for
weekly data, through the latest complete week, because a partial week would
look like a whole week with low numbers). Prepare it like post-test data, with
`scripts/01_prepare_data.py` in `MODE = "analysis"` (or
`meridian-geox-data-prep` if the script is missing), then rename the output
from `analysis_data.csv` to `inflight_data.csv` so that the analysis never reads
partial data. For this cut, set `ALLOW_MISSING_DATES = True` and leave
`ZERO_DATES` empty: otherwise the script stops on a date with no rows, and
zero-filling it would hide the gap that this check reports. The pretest rows are
the spend baseline.

```python
"""In-flight delivery and data check (test dates only). Never compares KPI between groups."""

import json
import pathlib

import meridian_geox as geox
import pandas as pd

ROOT = pathlib.Path("geox_project")
plan = json.loads((ROOT / "artifacts" / "analysis_plan.json").read_text())
text = (ROOT / plan["design"]["file"]).read_text()
design = geox.Design.load_from_json(text)
# The design's period: weekly is time_granularity 2 in the file (releases without
# weekly support drop the field on load).
weekly = json.loads(text)["design_config"].get("time_granularity") in (2, "WEEKLY")
step = pd.Timedelta(days=7 if weekly else 1)
start, end = (pd.Timestamp(plan["test_period"][k]) for k in ("start", "end"))
data = pd.read_csv(ROOT / "artifacts" / "inflight_data.csv", dtype={"location": str},
                   parse_dates=["date"], keep_default_na=False)
date_gaps = data["date"].drop_duplicates().sort_values().diff().dropna()
if (len(date_gaps) and date_gaps.mode().iloc[0] != step) or (weekly and ((data["date"] - start).dt.days % 7).any()):
  raise SystemExit("inflight_data.csv doesn't have the locked design's period (weekly data: every date on the test "
                   "start's weekday): prepare it with the design's TIME_GRANULARITY.")
pre = data[data["date"] < start]
live = data[data["date"].between(start, end)]  # test dates only: cooldown spend is expected
if live.empty:
  raise SystemExit("inflight_data.csv has no test-period rows yet.")

# Data feed: every design geo on every date (each day, or each week's first day for
# weekly data) from the test start to the last one received.
control = set(design.control_geos)
cells = {c: set(d.treatment_geos) for c, d in design.designs.items()}
expected = control.union(*cells.values())
present = set(live["location"])
dates = pd.date_range(start, live["date"].max(), freq=step)
rows = live[live["location"].isin(expected)].groupby(["date", "location"]).ngroups
last_day = data["date"].max() + step - pd.Timedelta(days=1)  # weekly data: the last week's last day
print("data through:", last_day.date(), "| test:", start.date(), "to", end.date())
print("missing geos:", len(expected - present),
      "| unexpected geos:", len(present - expected - set(design.excluded_geos)))
print("missing dates:", len(dates.difference(pd.DatetimeIndex(live["date"].unique()))),
      "| missing (date, geo) rows:", len(dates) * len(expected) - rows)


def spend(df, geos, col):
  return float(df.loc[df["location"].isin(geos), col].sum())


# Delivery: each cell's own spend column. Delivered = (treatment / control during
# the test) / (treatment / control before it); planned = 1 + budget_pct, at least
# 0. A delivery heuristic only, not the library's incremental spend.
types = design.design_config.experiment_types
budgets = design.constraints.budget_constraint or {}
for cell, geos in sorted(cells.items()):
  col = f"spend_{cell}"
  if len(cells) == 1 and "spend" in live.columns:
    col = "spend"
  elif len(cells) == 1 and col in live.columns:
    print(cell, f"| uses {col}: rename it to spend before the analysis (it ignores {col})")
  if col not in live.columns:
    print(cell, f"| no {col} column: delivery not checked")
  elif types[cell] == geox.ExperimentType.HOLDBACK:
    leak = float(live.loc[~live["location"].isin(geos), col].sum())  # any geo but its own
    print(cell, "HOLDBACK | treatment spend:", round(spend(live, geos, col), 2),
          "| spend outside treatment:", round(leak, 2), "| VIOLATION" if leak > 0 else "")
  else:
    pct = -1.0 if types[cell] == geox.ExperimentType.GO_DARK else 1.0  # library default
    b = budgets.get(cell)
    if b is not None and b.budget_pct is not None:
      pct = b.budget_pct
    t, c = spend(live, geos, col), spend(live, control, col)
    t0, c0 = spend(pre, geos, col), spend(pre, control, col)
    planned = max(0.0, 1 + pct)
    delivered = (t / c) / (t0 / c0) if min(c, t0, c0) > 0 else float("nan")
    if pct <= -1:
      bad = t > 0  # go-dark: treatment geos aren't targeted, so any spend
    else:
      bad = abs(delivered - planned) > abs(pct) / 2  # off by more than half the change
    status = f"delivered {delivered:.2f}"
    if pd.isna(delivered):  # no pretest spend in a group, or no control spend in the test
      status = "delivered: cannot compute, check by hand"
    print(cell, types[cell].name, f"| budget_pct {pct:+.2f} | planned vs BAU {planned:.2f}",
          f"| {status}", "| VIOLATION" if bad else "")
```

`VIOLATION` marks any spend in a go-dark cell's treatment geos (`budget_pct`
-1.0 or below), HOLDBACK spend in any geo outside its treatment geos (control,
other cells, excluded, or unknown geos), or a go-dim or heavy-up cell whose
delivery misses the plan by more than half the planned change, in either
direction: planned 2.0 flags below 1.5 (e.g. a heavy-up never applied, about
1.0) or above 2.5 (overspend); planned 0.5 flags below 0.25 (e.g. treatment geos
removed from targeting instead of dimmed) or above 0.75. `cannot compute` means
that there's no baseline: no pretest spend in the treatment or control geos, or
no control spend during the test; check that cell's delivery by hand. The
delivery ratio is this skill's heuristic for checking delivery only, not the
library's incremental spend. Report facts; any remediation is a change-control
decision.
