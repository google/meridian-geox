# Copyright 2026 The Meridian GeoX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Synthetic GeoX objects for reporting tests.

These helpers build small but realistic `DesignSet` objects without running
the (slow) design pipeline.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
from typing import cast

from meridian_geox import api
import pandas as pd

TEST_DAYS = 30
PRETEST_START = pd.Timestamp('2020-01-01')
PRETEST_DAYS = 90
DMA_CODES = (
    '501', '803', '602', '807', '623', '504', '511', '506', '618', '539',
    '524', '753',
)


def locations(n_geos: int) -> list[str]:
  """Returns geo locations: Google Ads DMA criteria IDs."""
  if not 0 < n_geos <= len(DMA_CODES):
    raise ValueError(f'n_geos must be in [1, {len(DMA_CODES)}], got {n_geos}.')
  return [str(200000 + int(code)) for code in DMA_CODES[:n_geos]]


def make_data(
    geos: Sequence[str],
) -> pd.DataFrame:
  """Returns daily geo data: one row per geo and date."""
  dates = pd.date_range(PRETEST_START, periods=PRETEST_DAYS)
  rows = []
  for geo in geos:
    rows += [{api.DATE: date, api.LOCATION: geo} for date in dates]
  return pd.DataFrame(rows)


def make_design(
    geos: Sequence[str],
    treatment: Mapping[str, Sequence[str]],
    experiment_types: dict[str, api.ExperimentType] | None = None,
    mde: float = 0.02,
    budget: float = 10_000.0,
    data: pd.DataFrame | None = None,
    target_budget: float | None = 12_000.0,
) -> api.Design:
  """Returns a design with the given treatment geos per cell."""
  if experiment_types is None:
    experiment_types = {cell: api.ExperimentType.HOLDBACK for cell in treatment}
  in_treatment = set()
  for gs in treatment.values():
    in_treatment.update(gs)
  control = {g for g in geos if g not in in_treatment}
  config = api.DesignConfig(
      experiment_duration=datetime.timedelta(days=TEST_DAYS),
      experiment_types=dict(experiment_types),
      cell_count=len(treatment),
      cost_per_incremental_conversion={
          cell: 1.0
          for cell, et in experiment_types.items()
          if et == api.ExperimentType.HOLDBACK
      },
  )
  budgets = {}
  for cell in treatment:
    if (
        target_budget is not None
        and experiment_types[cell] == api.ExperimentType.HOLDBACK
    ):
      budgets[cell] = api.Budget(budget=target_budget)
  constraints = api.Constraints(budget_constraint=budgets)
  designs = {}
  for i, (cell, cell_geos) in enumerate(treatment.items()):
    sign = -1.0 if experiment_types[cell] == api.ExperimentType.GO_DARK else 1.0
    designs[cell] = api.PerCellDesign(
        treatment_geos=set(cell_geos),
        minimum_detectable_effect=mde * (1 + 0.1 * i),
        design_implied_cpic=1.0,
        p_value=0.5,
        budget=sign * budget,
    )
  return api.Design(
      designs=designs,
      control_geos=control,
      excluded_geos=set(),
      design_config=config,
      constraints=constraints,
      data=data,
  )


def make_design_set(
    n_candidates: int = 4,
    n_geos: int = 12,
    cells: int = 1,
    target_budget: float | None = 12_000.0,
    types: Sequence[api.ExperimentType] | None = None,
    budgets: Mapping[str, float] | None = None,
    cpics: Mapping[str, float] | None = None,
) -> api.DesignSet:
  """Returns a design set with candidates of increasing MDE and budget.

  Args:
    n_candidates: Number of candidates.
    n_geos: Number of geos.
    cells: Number of treatment cells; `types` overrides it.
    target_budget: Budget constraint of each holdback cell, or None.
    types: Experiment type per cell, in order; overrides `cells`.
    budgets: Budget per cell; overrides the default constraints.
    cpics: iCPA per cell; overrides the default iCPAs.

  Returns:
    The design set, with design metrics for every cell.
  """
  experiment_types: dict[str, api.ExperimentType] | None = None
  if types is not None:
    cells = len(types)
    experiment_types = {f'cell_{i}': t for i, t in enumerate(types, 1)}
  if n_geos <= cells * 2:
    raise ValueError(f'n_geos must be > 2 x cells = {cells * 2}, got {n_geos}.')
  geos = locations(n_geos)
  data = make_data(geos)
  designs = {}
  metrics = []
  for k in range(n_candidates):
    shift = k % (n_geos - cells * 2)
    treatment = {
        f'cell_{c}': [geos[(shift + 2 * (c - 1) + j) % n_geos] for j in (0, 1)]
        for c in range(1, cells + 1)
    }
    design_id = f'cand{k:04d}-0000-0000-0000-000000000000'
    mde = 0.015 + 0.005 * k
    budget = 8_000.0 + 2_500.0 * k
    design = make_design(
        geos,
        treatment,
        experiment_types=experiment_types,
        mde=mde,
        budget=budget,
        data=data,
        target_budget=target_budget,
    )
    if budgets is not None:
      design = dataclasses.replace(design, constraints=api.Constraints(
          budget_constraint={
              c: api.Budget(budget=b) for c, b in budgets.items()
          }
      ))
    if cpics is not None:
      design = dataclasses.replace(design, design_config=dataclasses.replace(
          cast(api.DesignConfig, design.design_config),
          cost_per_incremental_conversion=dict(cpics),
      ))
    designs[design_id] = design
    for cell, per_cell in design.designs.items():
      metrics.append({
          'design_id': design_id,
          'cell': cell,
          'mde': per_cell.minimum_detectable_effect,
          'mde_abs': budget,
      })
  return api.DesignSet(designs=designs, design_metrics=pd.DataFrame(metrics))


def first_design(design_set: api.DesignSet) -> tuple[str, api.Design]:
  """Returns the (design ID, design) of the first candidate."""
  return next(iter(design_set.designs.items()))


def with_metric(
    design_set: api.DesignSet, cell: str, column: str, value: float
) -> api.DesignSet:
  """Returns a copy with one design_metrics column set for one cell."""
  metrics = cast(pd.DataFrame, design_set.design_metrics).copy()
  metrics.loc[metrics['cell'] == cell, column] = value
  return dataclasses.replace(design_set, design_metrics=metrics)
