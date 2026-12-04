# Platform targeting rules

Source: the GeoX docs page "Implementation of geo testing"
(`https://developers.google.com/meridian/geox/implementation-of-geo-testing`,
freshness 2026-10-09), except where a rule or example names another source.

## Universal rules

*   **Positive targeting:** remove broad national targets (e.g. "United States")
    and explicitly target only the geos meant to see ads. Avoid national +
    negative exclusions — broad targeting can reach users with imprecise
    locations.
*   **Physical presence:** choose "Physical Presence: People located within your
    targeted locations". Avoid the defaults and "Presence or Interest" (serves
    outside the geo boundaries → contamination).
*   **Lock geo targeting** at campaign level before launch. Don't add a geo to
    treatment to spend more, remove a weak geo to "improve efficiency", or swap
    control into treatment.
*   **Capped daily budgets:** duplicate a campaign that has a capped daily
    budget, so that each copy has its own budget. Restricting the geos of a
    capped campaign makes the platform spend the saved budget in the remaining
    control geos, which contaminates the control group. Modify a campaign
    directly only when its budget is uncapped; that keeps its machine-learning
    history (GeoX FAQs, `https://developers.google.com/meridian/geox/faqs`).
*   **Isolation:** no overlapping brand-lift, conversion-lift, or holdout
    studies on the same campaigns.
*   **Local media:** balance local TV / offline efforts across groups, or
    exclude geos that can't be balanced (before the design is locked).
*   **Cross-platform sync:** identical start/end timestamps across platforms.
*   **Geo unit compatibility:** confirm every platform can target the unit (some
    can't target postal codes). DMA-based designs: use the platform's DMA
    targets, not a city approximation.

## Per experiment type

`budget_pct` comes from the locked design (`constraints.budget_constraint`).
When it is unset, the library uses -1.0 for GO_DARK and +1.0 for HEAVY_UP.
Planned spend vs. BAU in a cell's treatment geos is `1 + budget_pct`.

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Type                                            | Treatment geos                                                        | Control geos                | Measures                                               |
| ----------------------------------------------- | --------------------------------------------------------------------- | --------------------------- | ------------------------------------------------------ |
| HOLDBACK                                        | New campaign targets **only** these geos                              | Strict holdout: no campaign | Net-new value of a new campaign/channel                |
| GO_DARK, `budget_pct` -1.0                      | Removed from location targeting; don't pause the campaign             | Positively targeted, BAU    | Baseline contribution of existing spend                |
| GO_DARK, `budget_pct` between -1 and 0 (go-dim) | Still targeted, at `1 + budget_pct` of BAU (-0.5 = half); don't pause | Positively targeted, BAU    | Marginal slice of existing spend, not total efficiency |
| HEAVY_UP                                        | Bids/budget raised to `1 + budget_pct` of BAU (+1.0 = double)         | BAU                         | Marginal return of extra spend                         |

<!-- mdformat on -->

## Campaign lists

Platforms target campaigns, not cells. `02c_targeting_kit.py` writes one list
per campaign (`geo_lists/campaign_<name>.csv`, where `<name>` is the campaign
name with each run of characters other than letters and digits replaced by
`_`, plus `_2`, `_3`, … if two names would share a file) with a `target` flag
and the planned `spend_vs_bau` for each geo:

*   **Existing campaign (GO_DARK / HEAVY_UP cells):** every design geo is
    targeted at BAU (`spend_vs_bau` 1.0), except the treatment geos of the cells
    that change this campaign: there `spend_vs_bau` is `1 + budget_pct` (never
    below 0), and 0 means not targeted. Control geos, excluded geos, and other
    cells' treatment geos stay at BAU. Excluded geos at BAU is this kit's
    choice, not a docs rule: the GeoX Glossary
    (`https://developers.google.com/meridian/geox/glossary`) says that excluded
    geos don't receive the intervention, and the analysis ignores them.
*   **New campaign (HOLDBACK cell):** only that cell's treatment geos.
*   Geos outside the design aren't in the lists. To keep serving them, add them
    as explicit geo targets at BAU; never restore a national target.

Examples:

*   **The same campaigns in every cell** (the example in the GeoX multi-cell
    colab, "Getting started with a multi-cell Experiment",
    `https://developers.google.com/meridian/geox/notebook`: cell 1 goes dark
    and cell 2 heavies up on the same YouTube campaigns, so the `spend_cell_k`
    columns are identical): one list. YouTube targets control, excluded, and
    cell 2 geos, with spend doubled in cell 2 at `budget_pct` 1.0, and not cell
    1 geos.
*   **A different campaign per cell** (the example in "Implementation of geo
    testing": publisher A goes dark in cell 1, publisher B in cell 2): two
    lists. Publisher A targets control and cell 2 geos, and publisher B targets
    control and cell 1 geos. The docs' example names no excluded geos; this kit
    keeps them at BAU in both lists.

Each cell is analyzed only against the shared control.

## `scripts/02c_targeting_kit.py`

```python
"""Per-campaign geo targeting lists (meridian-geox-implementation)."""

import json
import pathlib
import re

import meridian_geox as geox
import pandas as pd

ROOT = pathlib.Path("geox_project")
# ---- CONFIG (step 2) ----
# The campaign (or campaign group) that each cell changes. Cells that change the
# same campaigns share a name, e.g. {"cell_1": "YouTube", "cell_2": "YouTube"}.
CAMPAIGNS = {"cell_1": "<campaign>"}
# -------------------------

plan = json.loads((ROOT / "artifacts" / "analysis_plan.json").read_text())
design = geox.Design.load_from_json((ROOT / plan["design"]["file"]).read_text())
types = design.design_config.experiment_types
budgets = design.constraints.budget_constraint or {}
cells = {c: set(d.treatment_geos) for c, d in design.designs.items()}
if set(CAMPAIGNS) != set(cells):
  raise SystemExit(f"Map every cell to a campaign: {sorted(cells)}")
group = {g: "control" for g in design.control_geos}
group.update({g: "excluded" for g in design.excluded_geos})
for cell, geos in cells.items():
  group.update({g: cell for g in geos})

def spend_vs_bau(cell):
  """Planned spend vs. BAU in the cell's treatment geos: 1 + budget_pct, at least 0."""
  pct = -1.0 if types[cell] == geox.ExperimentType.GO_DARK else 1.0  # library default
  b = budgets.get(cell)
  if b is not None and b.budget_pct is not None:
    pct = b.budget_pct
  return max(0.0, 1.0 + pct)  # GO_DARK below -1 (the library allows it): not targeted

out = ROOT / "artifacts" / "geo_lists"
out.mkdir(parents=True, exist_ok=True)
if not (out / "control.csv").exists():  # normally written by the design stage
  lists = {f"{c}_treatment": g for c, g in cells.items()}
  lists.update(control=design.control_geos, excluded=design.excluded_geos)
  for name, geos in lists.items():
    pd.Series(sorted(geos), name="location").to_csv(out / f"{name}.csv", index=False)

used = set()  # file names already written: no campaign may overwrite another's list
for campaign in sorted(set(CAMPAIGNS.values())):
  own = sorted(c for c, name in CAMPAIGNS.items() if name == campaign)
  if any(types[c] == geox.ExperimentType.HOLDBACK for c in own):
    if len(own) > 1:
      raise SystemExit(f"{campaign}: a new (HOLDBACK) campaign belongs to one cell.")
    rows = [(g, own[0], True, float("nan")) for g in sorted(cells[own[0]])]
  else:
    rows = []
    for g, grp in sorted(group.items()):
      m = spend_vs_bau(grp) if grp in own else 1.0  # BAU outside this campaign's cells
      rows.append((g, grp, m > 0, m))
  kit = pd.DataFrame(rows, columns=["location", "group", "target", "spend_vs_bau"])
  base = re.sub(r"\W+", "_", campaign).strip("_") or "campaign"  # keeps letters in any script
  name, k = base, 2
  while name in used:  # e.g. "YouTube - US" and "YouTube (US)"
    name, k = f"{base}_{k}", k + 1
  used.add(name)
  kit.to_csv(out / f"campaign_{name}.csv", index=False)
  print(f"\n{campaign} (campaign_{name}.csv):")
  print(kit.groupby("group").agg(geos=("location", "size"), target=("target", "first"),
                                 spend_vs_bau=("spend_vs_bau", "first")).to_string())
```

`spend_vs_bau` is empty (NaN) for a new HOLDBACK campaign: there is no BAU.
