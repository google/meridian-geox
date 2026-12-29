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

"""Report data derived from GeoX design and analysis objects.

Everything here is computed from objects `run_design` and `analyze` already
produce (`DesignSet`, `Design`, `AnalysisResult`); no model is re-run and no
chart is drawn.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
import dataclasses
import datetime
import enum
import math
import numbers
import re
import statistics
import types
from typing import Any, Literal, NamedTuple, TypeGuard

from meridian_geox import api
from meridian_geox import util
from meridian_geox.visualizations import report_text
import numpy as np
import pandas as pd

# Relative tolerance of the goal checks, so float noise never misses a goal.
_GOAL_REL_TOL = 1e-9
_DEFAULT_ALPHA = 0.1
_DEFAULT_POWER = 0.8
_MULTICELL_SPEND = re.compile(api.MULTICELL_SPEND_REGEX)
_CONTROL_LABEL = 'Control'

# Go-dark treatment geos may keep at most this share of their pretest spend.
_GO_DARK_MAX_SPEND_SHARE = 0.1
# Relative tolerance when comparing observed vs. planned spend changes.
_PLAN_TOLERANCE = 0.25
# Absolute relative spend change at or below which a shift is treated as flat.
_FLAT_SPEND_THRESHOLD = 0.005
_NORMAL = statistics.NormalDist()
_SENSITIVITY_POINTS = 81
_SENSITIVITY_MDE_SCALE = 2.2
_SENSITIVITY_GOAL_SCALE = 1.35
_SENSITIVITY_RISING_SHARE = 0.8
# Power simulator slider factors, BAU bounds, and standard alpha choices.
_SIM_ALPHAS = (0.05, 0.1, 0.2)
_SIM_SPEND_MIN_DIVISOR = 5.0
_SIM_SPEND_MAX_FACTOR = 3.0
_SIM_SPEND_STEP_DIVISOR = 100.0
_SIM_CPIC_MIN_DIVISOR = 5.0
_SIM_CPIC_MAX_FACTOR = 3.0
_SIM_CPIC_STEP_DIVISOR = 50.0
_SIM_GO_DARK_MIN_PCT = 10.0
_SIM_GO_DARK_MAX_PCT = 100.0
_SIM_HEAVY_UP_MIN_PCT = 5.0
_SIM_HEAVY_UP_MAX_PCT = 300.0
# `% of BAU` sliders up to this max use 1-point steps; wider ones use about
# `_SIM_BAU_PCT_MAX_STEPS` whole-point steps.
_SIM_BAU_PCT_FINE_MAX = 500.0
_SIM_BAU_PCT_MAX_STEPS = 300
# Plans within this many points of a whole percent use 1-point steps; others
# keep one decimal with `_SIM_FRACTIONAL_PCT_STEP` steps.
_SIM_WHOLE_PCT_TOL = 1e-6
_SIM_FRACTIONAL_PCT_STEP = 0.1
_SIM_BELL_SE_PAD = 3.5
_SIM_BELL_MU_SCALE = 1.8


@dataclasses.dataclass(frozen=True)
class DesignGoals:
  """Optional design goals.

  Attributes:
    target_mde: Largest acceptable relative MDE, in (0, 1).
    target_budget: Budget goal (positive).
    target_cpic: Target cost per incremental conversion (iCPA, positive).
    cell_budgets: Holdback budget per cell that `default_goals` summed into
      target_budget. Candidates with exactly these holdback cells are checked
      per cell against them, all others against the pooled target_budget.
    cpic_from_design: Whether `default_goals` filled target_cpic from the
      design's iCPA rather than the user setting it.
  """

  target_mde: float | None = None
  target_budget: float | None = None
  target_cpic: float | None = None
  cell_budgets: Mapping[str, float] | None = None
  cpic_from_design: bool = False

  @property
  def explicit_target_cpic(self) -> float | None:
    """`target_cpic` if the user set it; None if unset or design-defaulted."""
    return None if self.cpic_from_design else self.target_cpic

  def __post_init__(self):
    if self.target_mde is not None and not 0 < self.target_mde < 1:
      raise ValueError(f'target_mde must be in (0, 1), got {self.target_mde}.')
    if self.target_budget is not None and not (
        0 < self.target_budget < math.inf
    ):
      raise ValueError(
          'target_budget must be finite and positive, got'
          f' {self.target_budget}.'
      )
    if self.target_cpic is not None and not 0 < self.target_cpic < math.inf:
      raise ValueError(
          f'target_cpic must be finite and positive, got {self.target_cpic}.'
      )
    if self.cell_budgets is not None and (
        self.target_budget is None
        or not all(0 < b < math.inf for b in self.cell_budgets.values())
    ):
      raise ValueError(
          'cell_budgets must be finite and positive and need target_budget.'
      )
    if self.cpic_from_design and self.target_cpic is None:
      raise ValueError('cpic_from_design requires target_cpic.')
    if self.cell_budgets is not None:
      # A read-only copy: changing the caller's dict leaves the goals as is.
      object.__setattr__(
          self, 'cell_budgets', types.MappingProxyType(dict(self.cell_budgets))
      )

  @property
  def any_set(self) -> bool:
    """Whether any goal is set."""
    return any(
        v is not None
        for v in (self.target_mde, self.target_budget, self.target_cpic)
    )


# --------------------------------------------------------------------------
# Design summaries.
# --------------------------------------------------------------------------


def experiment_types(design: api.Design) -> dict[str, api.ExperimentType]:
  """Returns the experiment type of each cell of a design."""
  config_types = (
      design.design_config.experiment_types if design.design_config else None
  )
  if isinstance(config_types, dict):
    cell_types = dict(config_types)
  elif isinstance(config_types, api.ExperimentType):
    cell_types = {cell: config_types for cell in design.designs}
  else:
    cell_types = {}
  return {
      cell: cell_types.get(cell, api.ExperimentType.HOLDBACK)
      for cell in sorted(design.designs, key=util.cell_id_from_cell_name)
  }


def group_labels(design: api.Design) -> dict[str, str]:
  """Returns the legend label of each treatment cell."""
  cell_types = experiment_types(design)
  multi = len(cell_types) > 1
  return {
      cell: report_text.treatment_label(cell, et, multi)
      for cell, et in cell_types.items()
  }


def _cell_budgets(design: api.Design) -> dict[str, api.Budget]:
  """Budget constraint per cell: {} if unset; a single Budget covers all."""
  raw = design.constraints.budget_constraint if design.constraints else None
  if isinstance(raw, api.Budget):
    return {cell: raw for cell in design.designs}
  return raw if isinstance(raw, dict) else {}


def _holdback_cpics(design: api.Design) -> dict[str, float]:
  """Returns finite positive design-configured iCPA per holdback cell."""
  config = design.design_config
  if config is None:
    return {}
  holdback = [
      c
      for c, et in experiment_types(design).items()
      if et == api.ExperimentType.HOLDBACK
  ]
  raw = config.cost_per_incremental_conversion
  if isinstance(raw, (int, float)):
    cpic_by_cell: Mapping[str, Any] = {c: raw for c in holdback}
  elif isinstance(raw, Mapping):
    cpic_by_cell = raw
  else:
    return {}
  return {
      c: float(v)
      for c in holdback
      if isinstance((v := cpic_by_cell.get(c)), (int, float))
      and 0 < float(v) < math.inf
  }


def default_goals(design: api.Design, goals: DesignGoals) -> DesignGoals:
  """Fills unset budget and iCPA goals from the design's settings.

  Go-dark and heavy-up cells set only budget_pct (run_design ignores an
  absolute budget for them), so only holdback cells have a budget goal.
  Budgets and iCPAs that aren't finite and positive are ignored.

  Args:
    design: The design whose settings fill the goals.
    goals: Goals set by the user; goals that are already set are kept.

  Returns:
    The goals, with the budget goal (and its per-cell split) and the iCPA
    goal filled in where the design sets them.
  """
  config = design.design_config
  if config is None:
    return goals
  holdback = [
      c
      for c, et in experiment_types(design).items()
      if et == api.ExperimentType.HOLDBACK
  ]
  constraints = _cell_budgets(design)
  budgets = {
      c: float(b)
      for c in holdback
      if c in constraints and 0 < (b := constraints[c].budget or 0) < math.inf
  }
  cpics = list(_holdback_cpics(design).values())
  # Goals that are already set are kept, so this is idempotent.
  if goals.target_budget is None and budgets:
    goals = dataclasses.replace(
        goals, target_budget=float(sum(budgets.values())), cell_budgets=budgets
    )
  if goals.target_cpic is None and cpics:
    goals = dataclasses.replace(
        goals, target_cpic=min(cpics), cpic_from_design=True
    )
  return goals


@dataclasses.dataclass(frozen=True)
class CellSummary:
  """Design metrics of one cell of one candidate.

  Attributes:
    cell: Cell name, e.g. 'cell_1'.
    experiment_type: Experiment type of the cell.
    label: Legend label of the cell's treatment group.
    mde: Relative minimum detectable effect, a fraction (0.05 is 5%).
    mde_abs: Minimum detectable effect in incremental conversions.
    budget: Spend change of the cell over the test; negative for go-dark
      (paused spend).
    budget_goal: The cell's budget in the goals' cell_budgets, else None;
      used for holdback cells only.
  """

  cell: str
  experiment_type: api.ExperimentType
  label: str
  mde: float
  mde_abs: float
  budget: float
  budget_goal: float | None


@dataclasses.dataclass(frozen=True)
class CandidateSummary:
  """Summary of one candidate design, ranked against the goals.

  Attributes:
    design_id: Design ID in the design set.
    rank: 1-based rank; 1 is the recommended option.
    name: Display name, e.g. 'Option 1 (Recommended)'.
    cells: Cell summaries by cell name, in cell order.
    total_spend: Spend changed over all cells, as absolute values (paused
      go-dark spend counts as positive); shown as the candidate's spend.
    holdback_spend: Spend of the holdback cells, as absolute values; what the
      budget goal is checked against.
    max_mde: Largest relative MDE over the cells, a fraction; NaN if any cell's
      MDE is unknown.
    meets_mde: Whether max_mde meets the MDE goal; None without a goal.
    meets_budget: Whether the holdback spend meets the budget goal: each
      holdback cell against the goals' cell_budgets if the candidate has
      exactly those holdback cells, else the pooled holdback-cell spend
      against target_budget. None without a goal or holdback cells.
    meets_cpic: Whether the max detectable iCPA meets the iCPA goal (False if
      it is unknown); None if not checked.
  """

  design_id: str
  rank: int
  name: str
  cells: dict[str, CellSummary]
  total_spend: float
  holdback_spend: float
  max_mde: float
  meets_mde: bool | None
  meets_budget: bool | None
  meets_cpic: bool | None

  @property
  def feasible(self) -> bool:
    """Whether the candidate meets every set goal."""
    return not any(
        v is not None and not v
        for v in (self.meets_mde, self.meets_budget, self.meets_cpic)
    )

  @property
  def goals_checked(self) -> bool:
    """Whether any goal applies to the candidate."""
    return any(
        v is not None
        for v in (self.meets_mde, self.meets_budget, self.meets_cpic)
    )


def _uses_cell_budgets(holdback: list[CellSummary], goals: DesignGoals) -> bool:
  """Whether the candidate's holdback cells are exactly goals.cell_budgets."""
  return (
      goals.target_budget is not None
      and goals.cell_budgets is not None
      and bool(holdback)
      and {c.cell for c in holdback} == set(goals.cell_budgets)
  )


def _cell_spend(
    cell: CellSummary,
    goals: DesignGoals,
    n_holdback: int,
    uses_cell_budgets: bool,
) -> float:
  """Spend behind one cell, from the budget goal or its spend change."""
  if cell.experiment_type == api.ExperimentType.HOLDBACK:
    if uses_cell_budgets and goals.cell_budgets is not None:
      return goals.cell_budgets[cell.cell]
    if goals.target_budget is not None and n_holdback > 0:
      return goals.target_budget / n_holdback
  return abs(cell.budget)


def _cell_spends(
    cells: dict[str, CellSummary], goals: DesignGoals
) -> list[tuple[CellSummary, float]]:
  """(cell, spend behind it) for each cell.

  Args:
    cells: Cell summaries by cell name.
    goals: Design goals; a budget goal sets the holdback cells' spend.

  Returns:
    (cell, spend) pairs, or [] if any cell's absolute MDE isn't finite and
    positive or any spend isn't finite, so callers never rank a candidate
    on a subset of its cells.
  """
  if any(not 0 < c.mde_abs < math.inf for c in cells.values()):
    return []
  holdback = [
      c for c in cells.values()
      if c.experiment_type == api.ExperimentType.HOLDBACK
  ]
  uses_cell_budgets = _uses_cell_budgets(holdback, goals)
  spends = [
      (c, _cell_spend(c, goals, len(holdback), uses_cell_budgets))
      for c in cells.values()
  ]
  return spends if all(math.isfinite(s) for _, s in spends) else []


def _max_detectable_cpic(
    cells: dict[str, CellSummary], goals: DesignGoals
) -> float:
  """Largest iCPA at which every cell's effect is still detectable.

  Args:
    cells: Cell summaries by cell name.
    goals: Design goals; a budget goal sets the holdback cells' spend.

  Returns:
    The smallest spend / absolute MDE over the cells; NaN if any cell's
    absolute MDE or spend is unusable (see _cell_spends).
  """
  values = [spend / c.mde_abs for c, spend in _cell_spends(cells, goals)]
  return float(min(values)) if values else float('nan')


def design_summaries(
    design_set: api.DesignSet, goals: DesignGoals = DesignGoals()
) -> list[CandidateSummary]:
  """Ranks the candidates of a design set against the goals.

  Candidates that meet every set goal come first; ties keep the order of
  `design_metrics` (best first). Rank 1 is the recommended option.

  Args:
    design_set: Output of `run_design`.
    goals: Design goals (already defaulted with `default_goals`).

  Returns:
    One summary per candidate, ordered by rank.
  """
  metrics = design_set.design_metrics
  if not design_set.designs or metrics is None or metrics.empty:
    return []
  summaries = []
  # design_id is Categorical in run_design output; skip unused categories.
  for design_id, rows in metrics.groupby(
      'design_id', sort=False, observed=True
  ):
    design = design_set.designs[str(design_id)]
    # Candidates from compare_designs / concat_design_reports can differ in
    # config and cell count, so types and labels are per candidate.
    cell_types, labels = experiment_types(design), group_labels(design)
    rows_by_cell = {str(row['cell']): row for _, row in rows.iterrows()}
    cells = {
        cell: CellSummary(
            cell=cell,
            experiment_type=cell_types[cell],
            label=labels[cell],
            mde=float(d.minimum_detectable_effect),
            mde_abs=float(rows_by_cell[cell]['mde_abs']),
            budget=float(d.budget),
            budget_goal=(goals.cell_budgets or {}).get(cell),
        )
        for cell, d in sorted(
            design.designs.items(),
            key=lambda kv: util.cell_id_from_cell_name(kv[0]),
        )
    }
    holdback = [
        c for c in cells.values()
        if c.experiment_type == api.ExperimentType.HOLDBACK
    ]
    mdes = [c.mde for c in cells.values()]
    # max() ignores a NaN depending on its position; any unknown MDE is NaN.
    max_mde = float('nan') if any(math.isnan(m) for m in mdes) else max(mdes)
    holdback_spend = float(sum(abs(c.budget) for c in holdback))
    meets_budget: bool | None = None
    if _uses_cell_budgets(holdback, goals):
      meets_budget = all(
          abs(c.budget) <= (c.budget_goal or 0.0) * (1 + _GOAL_REL_TOL)
          for c in holdback
      )
    elif goals.target_budget is not None and holdback:
      meets_budget = holdback_spend <= goals.target_budget * (1 + _GOAL_REL_TOL)
    meets_cpic: bool | None = None
    if goals.target_cpic is not None:
      # With a budget goal, a defaulted iCPA repeats the budget check for
      # holdback cells (their spend is the budget), so they're skipped then.
      checked = {
          name: c
          for name, c in cells.items()
          if not (goals.cpic_from_design and goals.target_budget is not None)
          or c.experiment_type != api.ExperimentType.HOLDBACK
      }
      if checked:
        max_cpic = _max_detectable_cpic(cells, goals)
        cpic = (
            max_cpic if len(checked) == len(cells)
            else _max_detectable_cpic(checked, goals)
        )
        # An unknown (NaN) max iCPA can't be shown to meet the goal.
        meets_cpic = not math.isnan(max_cpic) and not math.isnan(cpic) and (
            cpic >= goals.target_cpic * (1 - _GOAL_REL_TOL)
        )
    summaries.append(CandidateSummary(
        design_id=str(design_id),
        rank=0,
        name='',
        cells=cells,
        total_spend=float(sum(abs(c.budget) for c in cells.values())),
        holdback_spend=holdback_spend,
        max_mde=max_mde,
        meets_mde=(
            None if goals.target_mde is None else max_mde <= goals.target_mde
        ),
        meets_budget=meets_budget,
        meets_cpic=meets_cpic,
    ))
  ranked = sorted(summaries, key=lambda s: not s.feasible)
  return [
      dataclasses.replace(s, rank=rank, name=report_text.option_name(rank))
      for rank, s in enumerate(ranked, start=1)
  ]


def normalize_geo_metadata(
    geo_metadata: Mapping[str, str] | pd.DataFrame | None,
) -> Mapping[str, str]:
  """Normalizes `{location: geo_name}` from a mapping, DataFrame, or None."""
  if geo_metadata is None:
    return {}
  if isinstance(geo_metadata, Mapping):
    pairs = geo_metadata.items()
  elif isinstance(geo_metadata, pd.DataFrame):
    name_col = next(
        (col for col in ('geo_name', 'name') if col in geo_metadata.columns),
        None,
    )
    if api.LOCATION not in geo_metadata.columns or name_col is None:
      raise ValueError(
          f"geo_metadata DataFrame needs {api.LOCATION!r} and 'geo_name' or"
          " 'name'."
      )
    pairs = zip(geo_metadata[api.LOCATION], geo_metadata[name_col], strict=True)
  else:
    raise TypeError(
        'geo_metadata must be a mapping, DataFrame, or None, got'
        f' {type(geo_metadata).__name__}.'
    )
  result: dict[str, str] = {}
  for raw_location, raw_name in pairs:
    if not (pd.isna(raw_location) or pd.isna(raw_name)):
      location, geo_name = str(raw_location).strip(), str(raw_name).strip()
      if location and geo_name:
        result[location] = geo_name
  return result


def _filter_excluded_dates(
    data: pd.DataFrame, excluded_dates: Collection[Any]
) -> pd.DataFrame:
  if excluded_dates and api.DATE in data.columns:
    dates = pd.to_datetime(data[api.DATE])
    return data[~dates.isin(pd.to_datetime(list(excluded_dates)))]
  return data


@dataclasses.dataclass(frozen=True)
class GeoSplit:
  """Group geo counts and pretest conversion shares for a design."""

  n_treatment: int
  n_control: int
  n_excluded: int
  treatment_share: float | None
  cell_counts: tuple[tuple[str, int], ...]
  cell_shares: Mapping[str, float | None]


def conversion_totals_by_geo(
    data: pd.DataFrame | None,
    excluded_dates: Collection[Any] = (),
) -> Mapping[str, float]:
  """Returns finite total conversions per location after excluding dates."""
  if data is None:
    return {}
  frame = _lower_columns(data)
  if api.LOCATION not in frame.columns or api.CONVERSIONS not in frame.columns:
    return {}
  cleaned_dates = [d for d in excluded_dates if not pd.isna(d)]
  frame = _filter_excluded_dates(frame, cleaned_dates)
  conversions = pd.to_numeric(frame[api.CONVERSIONS], errors='coerce')
  conversions = conversions.where(np.isfinite(conversions), 0.0)
  grouped = conversions.groupby(frame[api.LOCATION].astype(str)).sum()
  return {str(loc): float(val) for loc, val in grouped.items()}


def conversion_share(part: float, total: float) -> float | None:
  """Returns `part / total` when finite in `[0, 1]`, or `None` otherwise."""
  if math.isfinite(total) and total > 0.0 and 0.0 <= part <= total:
    return part / total
  return None


def _geo_conversions(
    design: api.Design, data: pd.DataFrame | None = None
) -> pd.Series:
  """Pretest conversions per geo, with negative net totals counted as zero."""
  source = data if data is not None else design.data
  totals = conversion_totals_by_geo(source, design.excluded_dates)
  # `DataSchema` allows negative conversions; counting negative geos as zero
  # keeps conversion shares within [0, 1] (+150 and -50 would give 150%).
  return pd.Series(totals, dtype=float).clip(lower=0.0)


def _test_periods(config: api.DesignConfig | None) -> int | None:
  """Test duration in whole periods of `config`, or None if invalid/unset."""
  if config is None:
    return None
  try:
    return api.GRANULARITY_SPECS[config.time_granularity].to_periods(
        config.experiment_duration
    )
  except ValueError:
    return None


def geo_split(design: api.Design, data: pd.DataFrame | None = None) -> GeoSplit:
  """Computes group geo counts and conversion shares for a design."""
  source = data if data is not None else design.data
  totals = conversion_totals_by_geo(source, design.excluded_dates)

  treatment_geos: set[str] = set()
  cell_counts: list[tuple[str, int]] = []
  cell_conversions: dict[str, float] = {}
  for cell, label in group_labels(design).items():
    geos = {str(geo) for geo in design.designs[cell].treatment_geos}
    treatment_geos.update(geos)
    cell_counts.append((label, len(geos)))
    cell_conversions[label] = math.fsum(totals.get(geo, 0.0) for geo in geos)

  control_geos = {str(geo) for geo in design.control_geos}
  excluded_geos = {str(geo) for geo in design.excluded_geos}
  all_design_geos = treatment_geos | control_geos | excluded_geos
  total_conversions = math.fsum(
      totals.get(geo, 0.0) for geo in all_design_geos
  )
  treatment_conversions = math.fsum(
      totals.get(geo, 0.0) for geo in treatment_geos
  )
  return GeoSplit(
      n_treatment=len(treatment_geos),
      n_control=len(control_geos),
      n_excluded=len(excluded_geos),
      treatment_share=conversion_share(
          treatment_conversions, total_conversions
      ),
      cell_counts=tuple(cell_counts),
      cell_shares=types.MappingProxyType({
          label: conversion_share(conversions, total_conversions)
          for label, conversions in cell_conversions.items()
      }),
  )


@dataclasses.dataclass(frozen=True)
class TreatmentCellSplit:
  """Conversion share and largest geo summary for one treatment cell."""

  label: str
  n_geos: int
  share: float | None
  largest_geo: str | None
  largest_share: float | None


def treatment_cell_splits(
    design: api.Design,
    geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
    *,
    data: pd.DataFrame | None = None,
) -> tuple[TreatmentCellSplit, ...]:
  """Summarizes geo count, conversion share, and top geo per treatment cell."""
  names = normalize_geo_metadata(geo_metadata)
  source = data if data is not None else design.data
  totals = conversion_totals_by_geo(source, design.excluded_dates)
  labels = group_labels(design)
  cell_locs = {
      cell: {str(geo) for geo in design.designs[cell].treatment_geos}
      for cell in labels
  }
  all_geos = (
      {str(geo) for geo in design.control_geos}
      | {str(geo) for geo in design.excluded_geos}
      | set().union(*cell_locs.values())
  )
  denominator = math.fsum(totals.get(geo, 0.0) for geo in all_geos)

  splits: list[TreatmentCellSplit] = []
  for cell, label in labels.items():
    locs = cell_locs[cell]
    cell_total = math.fsum(totals.get(loc, 0.0) for loc in locs)
    share = conversion_share(cell_total, denominator)
    largest_geo: str | None = None
    largest_share: float | None = None
    if len(locs) == 1:
      only_loc = next(iter(locs))
      largest_geo = names.get(only_loc, only_loc)
      if denominator > 0.0:
        largest_share = conversion_share(cell_total, cell_total)
    elif denominator > 0.0 and cell_total > 0.0:
      top_loc = min(
          locs,
          key=lambda loc: (-totals.get(loc, 0.0), names.get(loc, loc)),
      )
      top_total = totals.get(top_loc, 0.0)
      candidate_share = conversion_share(top_total, cell_total)
      if candidate_share is not None:
        largest_geo = names.get(top_loc, top_loc)
        largest_share = candidate_share
    splits.append(
        TreatmentCellSplit(
            label=label,
            n_geos=len(locs),
            share=share,
            largest_geo=largest_geo,
            largest_share=largest_share,
        )
    )
  return tuple(splits)


def spend_columns(
    data: pd.DataFrame, cells: Sequence[str] | None = None
) -> Mapping[str, str]:
  """Maps cell names to spend column names in `data` in cell-ID order."""
  column_names = {str(column) for column in data.columns}
  target = set(cells) if cells is not None else None
  multicell_columns = {
      column[len('spend_') :]: column
      for column in column_names
      if _MULTICELL_SPEND.fullmatch(column)
  }
  if multicell_columns:
    if target is not None:
      multicell_columns = {
          cell: column
          for cell, column in multicell_columns.items()
          if cell in target
      }
    return {
        cell: multicell_columns[cell]
        for cell in sorted(multicell_columns, key=util.cell_id_from_cell_name)
    }
  if api.SPEND in column_names and (target is None or target == {api.CELL_1}):
    return {api.CELL_1: api.SPEND}
  return {}


def spend_changes(
    design: api.Design,
) -> Sequence[tuple[str, api.ExperimentType, float, float | None]]:
  """Returns `(label, experiment_type, budget, planned_change)` per cell."""
  labels, budgets = group_labels(design), _cell_budgets(design)
  changes: list[tuple[str, api.ExperimentType, float, float | None]] = []
  for cell, experiment_type in experiment_types(design).items():
    amount = float(design.designs[cell].budget)
    planned = None
    if experiment_type != api.ExperimentType.HOLDBACK:
      constraint = budgets.get(cell)
      budget_pct = constraint.budget_pct if constraint is not None else None
      if budget_pct is not None:
        planned = float(budget_pct)
      elif experiment_type == api.ExperimentType.GO_DARK:
        planned = -1.0
      else:
        planned = 1.0
    changes.append((labels[cell], experiment_type, amount, planned))
  return changes


def design_geos(design: api.Design) -> frozenset[str]:
  """Returns all geo locations referenced by `design`."""
  geos = {str(g) for g in design.control_geos} | {
      str(g) for g in design.excluded_geos
  }
  for cell_design in design.designs.values():
    geos.update(str(g) for g in cell_design.treatment_geos)
  return frozenset(geos)


def _prepare_bau_inputs(
    design: api.Design,
    data: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.Series, Mapping[str, str], int] | None:
  """Validates BAU inputs and returns `(frame, dates, spend_cols, periods)`."""
  source = data if data is not None else design.data
  if (
      not design.designs
      or design.design_config is None
      or source is None
      or api.LOCATION not in source.columns
      or api.DATE not in source.columns
  ):
    return None
  n_periods = _test_periods(design.design_config)
  if n_periods is None:
    return None
  dates = pd.to_datetime(source[api.DATE], errors='coerce')
  valid = dates.notna()
  if design.excluded_dates:
    excluded = pd.to_datetime(list(design.excluded_dates), errors='coerce')
    valid &= ~dates.isin(excluded)
  return (
      source.loc[valid],
      dates.loc[valid],
      spend_columns(source, list(design.designs)),
      n_periods,
  )


def _scale_period_spend(
    series: pd.Series, dates: pd.Series, n_periods: int
) -> float | None:
  """Sums spend per period and scales the trailing window to `n_periods`."""
  by_period = series.groupby(dates).sum(min_count=1).dropna().sort_index()
  if by_period.empty:
    return None
  scaled = float(
      by_period.iloc[-n_periods:].sum()
      if len(by_period) >= n_periods
      else by_period.mean() * n_periods
  )
  return scaled if math.isfinite(scaled) else None


def treatment_bau_spend(
    design: api.Design,
    cell: str | None = None,
    data: pd.DataFrame | None = None,
) -> float | None:
  """Estimates pretest BAU spend over the test duration.

  Args:
    design: Experiment design providing cells, duration, and default data.
    cell: Cell name to estimate; `None` sums across all cells.
    data: Optional data override; defaults to `design.data`.

  Returns:
    Estimated BAU spend over `design.design_config.experiment_duration`, or
    `None` if config, required columns, spend columns, or spend rows are
    missing for any target cell.

  Raises:
    ValueError: If `cell` is not in `design.designs`.
  """
  if cell is not None and cell not in design.designs:
    raise ValueError(f'Unknown cell {cell!r}.')
  prepared = _prepare_bau_inputs(design, data)
  if prepared is None:
    return None
  frame, dates, spend_cols_by_cell, n_periods = prepared
  target_cells = (
      [cell]
      if cell is not None
      else sorted(design.designs, key=util.cell_id_from_cell_name)
  )
  locations = frame[api.LOCATION].astype(str)

  total_bau = 0.0
  for target_cell in target_cells:
    spend_column = spend_cols_by_cell.get(target_cell)
    if spend_column is None:
      return None
    geos = {str(geo) for geo in design.designs[target_cell].treatment_geos}
    mask = locations.isin(geos)
    cell_bau = _scale_period_spend(
        frame.loc[mask, spend_column].astype(float), dates.loc[mask], n_periods
    )
    if cell_bau is None:
      return None
    total_bau += cell_bau
  return total_bau


def _is_duplicate_series(
    values: np.ndarray, seen: Sequence[np.ndarray]
) -> bool:
  """Whether `values` matches any previously seen spend series."""
  return any(
      np.allclose(
          values, prev, rtol=_GOAL_REL_TOL, atol=_GOAL_REL_TOL, equal_nan=True
      )
      for prev in seen
  )


def market_bau_spend(
    design: api.Design,
    data: pd.DataFrame | None = None,
) -> float | None:
  """Estimates whole-market pretest BAU spend over the test duration.

  Sums populated cell spend columns across all design geos, deduplicating
  matching channel columns (for same-channel multi-cell studies). Holdback
  cells without usable spend are skipped; missing spend on any non-holdback
  cell returns `None` rather than a partial denominator.

  Args:
    design: Experiment design providing cells, duration, and default data.
    data: Optional data override; defaults to `design.data`.

  Returns:
    Estimated whole-market BAU spend over
    `design.design_config.experiment_duration`, or `None` if config, required
    columns, usable spend columns, or spend rows are missing.
  """
  prepared = _prepare_bau_inputs(design, data)
  if prepared is None:
    return None
  frame, dates, spend_cols_by_cell, n_periods = prepared
  in_design = frame[api.LOCATION].astype(str).isin(design_geos(design))
  frame = frame.loc[in_design]
  dates = dates.loc[in_design]

  cell_types = experiment_types(design)
  total_bau = 0.0
  seen_series: list[np.ndarray] = []
  for target_cell in sorted(design.designs, key=util.cell_id_from_cell_name):
    spend_column = spend_cols_by_cell.get(target_cell)
    series = (
        frame[spend_column].astype(float) if spend_column is not None else None
    )
    if series is None or series.isna().all():
      if cell_types[target_cell] == api.ExperimentType.HOLDBACK:
        continue
      return None
    values = series.to_numpy()
    # Case A multi-cell studies duplicate the same channel spend across cells.
    if _is_duplicate_series(values, seen_series):
      continue
    cell_bau = _scale_period_spend(series, dates, n_periods)
    if cell_bau is None:
      return None
    seen_series.append(values)
    total_bau += cell_bau
  return total_bau if seen_series else None


@dataclasses.dataclass(frozen=True)
class NationalBudgetScope:
  """Power implication if a holdback budget goal were spent nationally."""

  budget: float
  treatment_spend: float
  treatment_share: float
  chance: float


@dataclasses.dataclass(frozen=True)
class DesignSchedule:
  """Planned calendar schedule for a geo experiment.

  Ramp-up occupies the leading `ramp_days` of `duration_days`; cooldown follows
  immediately after `test_end`.
  """

  start: datetime.date
  duration_days: int
  ramp_days: int = 0
  cooldown_days: int = 0

  def __post_init__(self):
    if self.duration_days <= 0:
      raise ValueError(
          f'experiment_duration must be positive, got {self.duration_days}'
          ' days.'
      )
    if self.ramp_days < 0:
      raise ValueError(f'ramp_days must be non-negative, got {self.ramp_days}.')
    if self.cooldown_days < 0:
      raise ValueError(
          f'cooldown_days must be non-negative, got {self.cooldown_days}.'
      )
    if self.ramp_days > self.duration_days:
      raise ValueError(
          f'ramp_days ({self.ramp_days}) cannot exceed experiment duration'
          f' ({self.duration_days} days).'
      )

  @property
  def test_end(self) -> datetime.date:
    return self.start + datetime.timedelta(days=self.duration_days - 1)

  @property
  def ramp_end(self) -> datetime.date | None:
    return (
        self.start + datetime.timedelta(days=self.ramp_days - 1)
        if self.ramp_days > 0
        else None
    )

  @property
  def main_test_start(self) -> datetime.date | None:
    return (
        self.start + datetime.timedelta(days=self.ramp_days)
        if self.ramp_days < self.duration_days
        else None
    )

  @property
  def cooldown_start(self) -> datetime.date | None:
    return (
        self.test_end + datetime.timedelta(days=1)
        if self.cooldown_days > 0
        else None
    )

  @property
  def cooldown_end(self) -> datetime.date | None:
    return (
        self.test_end + datetime.timedelta(days=self.cooldown_days)
        if self.cooldown_days > 0
        else None
    )

  @property
  def schedule_end(self) -> datetime.date:
    return self.cooldown_end if self.cooldown_end is not None else self.test_end


def design_schedule(
    test_start: datetime.date | pd.Timestamp | str,
    experiment_duration: datetime.timedelta,
    *,
    ramp_days: int = 0,
    cooldown_days: int = 0,
) -> DesignSchedule:
  """Builds a dated ramp-up, test, and cooldown schedule."""
  parsed_start = pd.Timestamp(test_start)
  if pd.isna(parsed_start):
    raise ValueError(f'Invalid test_start date: {test_start!r}.')
  return DesignSchedule(
      start=parsed_start.date(),
      duration_days=experiment_duration.days,
      ramp_days=ramp_days,
      cooldown_days=cooldown_days,
  )


@dataclasses.dataclass(frozen=True)
class _NormalPowerParams:
  """Validated normal-approximation power parameters for a design."""

  alpha: float
  test_type: api.TestType
  target_power: float
  z_crit: float
  z_sum: float


def _normal_power_params(
    design: api.Design,
) -> _NormalPowerParams | None:
  """Returns validated normal power parameters for `design`, or `None`."""
  config = design.design_config
  alpha = float(config.alpha) if config is not None else _DEFAULT_ALPHA
  power = float(config.power) if config is not None else _DEFAULT_POWER
  test_type = config.test_type if config is not None else api.TestType.TWO_SIDED
  if not (0 < alpha < 1 and 0 < power < 1):
    return None
  tail = alpha / 2 if test_type == api.TestType.TWO_SIDED else alpha
  if not 0 < tail < 1:
    return None
  z_crit = -_NORMAL.inv_cdf(tail)
  z_sum = z_crit + _NORMAL.inv_cdf(power)
  if not 0 < z_sum < math.inf:
    return None
  return _NormalPowerParams(
      alpha=alpha,
      test_type=test_type,
      target_power=power,
      z_crit=z_crit,
      z_sum=z_sum,
  )


def conclusive_chance(
    summary: CandidateSummary, design: api.Design, goals: DesignGoals
) -> float | None:
  """Returns min cell probability of a significant result under `goals`."""
  if goals.target_cpic is None or not 0 < goals.target_cpic < math.inf:
    return None
  spends = _cell_spends(summary.cells, goals)
  params = _normal_power_params(design)
  if not spends or params is None:
    return None

  holdback_cpics = _holdback_cpics(design) if goals.cpic_from_design else {}
  chances: list[float] = []
  for cell, spend in spends:
    se_abs = cell.mde_abs / params.z_sum
    if not 0 < se_abs < math.inf:
      return None
    cpic = holdback_cpics.get(cell.cell, goals.target_cpic)
    chances.append(
        float(_NORMAL.cdf((spend / cpic) / se_abs - params.z_crit))
    )
  return min(chances)


@dataclasses.dataclass(frozen=True)
class SensitivityCurve:
  """Detection power curve over true relative campaign lifts.

  Attributes:
    mde: Worst-case relative MDE across cells (fraction, e.g. 0.05 is 5%).
    target_power: Configured target power in `(0, 1)`.
    target_mde: Optional relative MDE goal in `(0, 1)`.
    meets_mde: Whether `mde` meets `target_mde`, or `None` without a goal.
    x_max: Positive upper lift bound of the curve domain.
    points: Sorted `(lift, power)` pairs over `[0, x_max]` holding directional
      confirmation probability (starting at `alpha / 2` for two-sided tests or
      `alpha` for one-sided tests at `lift = 0`) and including exact `(mde,
      target_power)`.
  """

  mde: float
  target_power: float
  target_mde: float | None
  meets_mde: bool | None
  x_max: float
  points: tuple[tuple[float, float], ...]


def sensitivity_curve(
    summary: CandidateSummary,
    design: api.Design,
    goals: DesignGoals = DesignGoals(),
) -> SensitivityCurve | None:
  """Computes detection power across relative campaign lifts for a candidate.

  Uses the same normal-approximation power model as `conclusive_chance` anchored
  at `summary.max_mde` (worst-case cell MDE) and the design's configured
  `alpha`, `power`, and `test_type`.

  Args:
    summary: Candidate summary providing `max_mde`.
    design: Experiment design providing `alpha`, `power`, and `test_type`.
    goals: Optional design goals providing `target_mde`.

  Returns:
    A `SensitivityCurve`, or `None` if `max_mde` or statistical parameters are
    missing or invalid.
  """
  mde = float(summary.max_mde)
  params = _normal_power_params(design)
  if not 0 < mde < math.inf or params is None:
    return None
  se_rel = mde / params.z_sum
  target_mde = goals.target_mde
  rising_max = _SENSITIVITY_MDE_SCALE * mde
  x_max = rising_max
  if target_mde is not None:
    x_max = max(x_max, _SENSITIVITY_GOAL_SCALE * target_mde)
  if not (0 < se_rel < math.inf and 0 < x_max < math.inf):
    return None
  if x_max > rising_max:
    rising_n = round(_SENSITIVITY_POINTS * _SENSITIVITY_RISING_SHARE)
    tail_n = _SENSITIVITY_POINTS - rising_n
    raw_grid = [rising_max * (i / (rising_n - 1)) for i in range(rising_n)] + [
        x_max
        if i == tail_n
        else rising_max + (x_max - rising_max) * (i / tail_n)
        for i in range(1, tail_n + 1)
    ]
  else:
    raw_grid = [
        x_max * (i / (_SENSITIVITY_POINTS - 1))
        for i in range(_SENSITIVITY_POINTS)
    ]
  grid = [
      lift
      for lift in raw_grid
      if not math.isclose(lift, mde, rel_tol=1e-12, abs_tol=0.0)
  ]
  lifts = sorted((*grid, mde))
  points = tuple(
      (
          lift,
          params.target_power
          if lift == mde
          else float(_NORMAL.cdf(lift / se_rel - params.z_crit)),
      )
      for lift in lifts
  )
  meets_mde = None if target_mde is None else mde <= target_mde
  return SensitivityCurve(
      mde=mde,
      target_power=params.target_power,
      target_mde=target_mde,
      meets_mde=meets_mde,
      x_max=x_max,
      points=points,
  )


def national_budget_scope(
    summary: CandidateSummary,
    design: api.Design,
    goals: DesignGoals,
    data: pd.DataFrame | None = None,
) -> NationalBudgetScope | None:
  """Re-evaluates a holdback budget goal as if it were spent nationally."""
  if goals.target_budget is None or goals.target_cpic is None:
    return None
  holdback = [
      c
      for c in summary.cells.values()
      if c.experiment_type == api.ExperimentType.HOLDBACK
  ]
  if not holdback:
    return None
  cell_shares = geo_split(design, data=data).cell_shares
  shares: dict[str, float] = {}
  for cell in holdback:
    cell_share = cell_shares.get(cell.label)
    if cell_share is None or not 0 < cell_share < 1:
      return None
    shares[cell.cell] = cell_share
  share = sum(shares.values())
  if not 0 < share < 1:
    return None
  budgets = goals.cell_budgets if _uses_cell_budgets(holdback, goals) else None
  scaled_cell_budgets = {
      cell: (budgets[cell] if budgets else goals.target_budget) * cell_share
      for cell, cell_share in shares.items()
  }
  treatment_spend = sum(scaled_cell_budgets.values())
  if not (
      0 < treatment_spend < math.inf
      and all(0 < b < math.inf for b in scaled_cell_budgets.values())
  ):
    return None
  scaled_goals = dataclasses.replace(
      goals, target_budget=treatment_spend, cell_budgets=scaled_cell_budgets
  )
  holdback_summary = dataclasses.replace(
      summary, cells={c.cell: c for c in holdback}
  )
  chance = conclusive_chance(holdback_summary, design, scaled_goals)
  if chance is None:
    return None
  return NationalBudgetScope(
      budget=goals.target_budget,
      treatment_spend=treatment_spend,
      treatment_share=share,
      chance=chance,
  )


# --------------------------------------------------------------------------
# Interactive power simulator.
# --------------------------------------------------------------------------

SimulatorSpendMode = Literal['currency', 'bau_pct']


@dataclasses.dataclass(frozen=True)
class SliderRange:
  """Numeric bounds and default of a simulator slider.

  Attributes:
    minimum: Lower bound (finite).
    maximum: Upper bound (finite, strictly greater than `minimum`).
    step: Step increment (finite and positive).
    initial: Initial slider value inside `[minimum, maximum]`.
  """

  minimum: float
  maximum: float
  step: float
  initial: float

  def __post_init__(self):
    values = (self.minimum, self.maximum, self.step, self.initial)
    if any(not math.isfinite(v) for v in values):
      raise ValueError(f'SliderRange values must be finite, got {values}.')
    if self.step <= 0:
      raise ValueError(f'SliderRange step must be positive, got {self.step}.')
    if not self.minimum < self.maximum:
      raise ValueError(
          'SliderRange minimum must be less than maximum, got'
          f' {self.minimum} and {self.maximum}.'
      )
    if not self.minimum <= self.initial <= self.maximum:
      raise ValueError(
          f'SliderRange initial {self.initial} must lie in'
          f' [{self.minimum}, {self.maximum}].'
      )


@dataclasses.dataclass(frozen=True)
class SimulatorCell:
  """Power simulator parameters for one candidate's treatment cell.

  Attributes:
    design_id: Candidate design ID (non-blank).
    cell: Cell name (non-blank, e.g. `'cell_1'`).
    se_abs: Standard error of incremental conversions over the test duration
      (positive and finite).
    treatment_conversions: Expected baseline treatment-geo conversions over the
      test duration (`mde_abs / mde`), or `None` when relative MDE is unusable.
    bau_spend: Estimated treatment-geo BAU spend over the test duration for
      non-holdback cells, or `None` for holdback cells or when spend data is
      unavailable.
    max_bau_pct: Upper cap on simulated BAU percent change (`100.0` for
      go-dark cells, which cannot pause more than 100% of BAU), or `None`.
  """

  design_id: str
  cell: str
  se_abs: float
  treatment_conversions: float | None
  bau_spend: float | None
  max_bau_pct: float | None

  def __post_init__(self):
    if not self.design_id.strip() or not self.cell.strip():
      raise ValueError(
          'SimulatorCell design_id and cell must be non-blank, got'
          f' {self.design_id!r} and {self.cell!r}.'
      )
    if not 0 < self.se_abs < math.inf:
      raise ValueError(
          f'se_abs must be finite and positive, got {self.se_abs}.'
      )
    for name, value in (
        ('treatment_conversions', self.treatment_conversions),
        ('bau_spend', self.bau_spend),
        ('max_bau_pct', self.max_bau_pct),
    ):
      if value is not None and not 0 < value < math.inf:
        raise ValueError(f'{name} must be finite and positive, got {value}.')


@dataclasses.dataclass(frozen=True)
class PowerSimulator:
  """Data and control configuration for the interactive power simulator.

  Attributes:
    cells: Validated per-candidate, per-cell simulator inputs, in ranked
      candidate order then cell-ID order.
    cell_options: `(cell, label)` pairs for the cell selector pills when the
      candidates span multiple cells, else empty.
    selected_design_id: Initial candidate design ID selected when the page
      opens (the best-ranked candidate with usable cells).
    spend_mode: `'bau_pct'` when every simulated cell is non-holdback with a
      positive BAU spend (spend slider is `% of treatment-geo BAU`), else
      `'currency'` (spend slider is in currency units).
    spend_slider: Range and initial value of the spend slider (in currency or
      `%` points depending on `spend_mode`).
    cpic_slider: Range and initial value of the target iCPA slider (currency
      per incremental conversion).
    planning_cpic: Anchor iCPA (currency per incremental conversion) used for
      the reference rule and guardrail checks.
    cpic_is_user_goal: Whether `planning_cpic` came from an explicit user
      target iCPA rather than being defaulted from the design or spend/MDE.
    initial_test_type: Initial hypothesis sidedness from the recommended
      candidate's config (defaults to `TWO_SIDED`).
    initial_alpha: Initial significance level in `(0, 1)` from the recommended
      candidate's config (defaults to `0.1`).
    alpha_options: Strictly increasing significance levels offered by the
      alpha radio control (always includes `initial_alpha`).
    has_heavy_up: Whether any simulated cell is a `HEAVY_UP` cell (adds
      diminishing-returns guidance).
    has_go_dark: Whether any simulated cell is a `GO_DARK` cell (names the
      spend of mixed cells "spend changed").
    shared_experiment_type: Experiment type shared by all simulated cells, or
      `None` when types differ across cells.
    bell_x_domain: `(x_min, x_max)` domain of the incremental-conversions axis
      on the bell-curve panel.
  """

  cells: tuple[SimulatorCell, ...]
  cell_options: tuple[tuple[str, str], ...]
  selected_design_id: str
  spend_mode: SimulatorSpendMode
  spend_slider: SliderRange
  cpic_slider: SliderRange
  planning_cpic: float
  cpic_is_user_goal: bool
  initial_test_type: api.TestType
  initial_alpha: float
  alpha_options: tuple[float, ...]
  has_heavy_up: bool
  has_go_dark: bool
  shared_experiment_type: api.ExperimentType | None
  bell_x_domain: tuple[float, float]

  def __post_init__(self):
    if not self.cells:
      raise ValueError('PowerSimulator requires at least one cell.')
    cell_keys = [(c.design_id, c.cell) for c in self.cells]
    if len(set(cell_keys)) != len(cell_keys):
      raise ValueError('PowerSimulator cells cannot have duplicate keys.')
    if self.spend_mode not in ('currency', 'bau_pct'):
      raise ValueError(
          "spend_mode must be 'currency' or 'bau_pct', got"
          f' {self.spend_mode!r}.'
      )
    if self.spend_mode == 'bau_pct' and any(
        c.bau_spend is None for c in self.cells
    ):
      raise ValueError('bau_pct spend_mode requires bau_spend on every cell.')
    if self.spend_slider.minimum <= 0:
      raise ValueError(
          'spend_slider minimum must be positive, got'
          f' {self.spend_slider.minimum}.'
      )
    if self.cpic_slider.minimum <= 0:
      raise ValueError(
          'cpic_slider minimum must be positive, got'
          f' {self.cpic_slider.minimum}.'
      )
    if self.selected_design_id not in {c.design_id for c in self.cells}:
      raise ValueError(
          f'selected_design_id {self.selected_design_id!r} not found in cells.'
      )
    unique_cells = {c.cell for c in self.cells}
    option_cells = [cell for cell, _ in self.cell_options]
    if len(unique_cells) <= 1:
      if self.cell_options:
        raise ValueError(
            'cell_options must be empty when only one cell is present.'
        )
    elif len(set(option_cells)) != len(option_cells) or set(
        option_cells
    ) != unique_cells:
      raise ValueError(
          f'cell_options {option_cells!r} must match unique cells'
          f' {sorted(unique_cells)!r}.'
      )
    if not 0 < self.planning_cpic < math.inf:
      raise ValueError(
          'planning_cpic must be finite and positive, got'
          f' {self.planning_cpic}.'
      )
    if not 0 < self.initial_alpha < 1:
      raise ValueError(
          f'initial_alpha must be in (0, 1), got {self.initial_alpha}.'
      )
    if not self.alpha_options or any(
        not 0 < a < 1 for a in self.alpha_options
    ):
      raise ValueError(
          'alpha_options must be non-empty values in (0, 1), got'
          f' {self.alpha_options}.'
      )
    if any(a >= b for a, b in zip(self.alpha_options, self.alpha_options[1:])):
      raise ValueError(
          'alpha_options must be strictly increasing, got'
          f' {self.alpha_options}.'
      )
    if self.initial_alpha not in self.alpha_options:
      raise ValueError(
          f'initial_alpha {self.initial_alpha} must be in alpha_options'
          f' {self.alpha_options}.'
      )
    x_min, x_max = self.bell_x_domain
    if not (math.isfinite(x_min) and math.isfinite(x_max) and x_min < x_max):
      raise ValueError(
          'bell_x_domain must be finite with x_min < x_max, got'
          f' {self.bell_x_domain}.'
      )
    if not isinstance(self.initial_test_type, api.TestType):
      raise ValueError(
          'initial_test_type must be a TestType, got'
          f' {self.initial_test_type!r}.'
      )
    if self.shared_experiment_type is not None and not isinstance(
        self.shared_experiment_type, api.ExperimentType
    ):
      raise ValueError(
          'shared_experiment_type must be an ExperimentType or None, got'
          f' {self.shared_experiment_type!r}.'
      )
    # `shared_experiment_type` is the type of every cell, and `has_heavy_up`
    # and `has_go_dark` say whether any cell is heavy-up or go-dark, so they
    # must agree.
    if self.shared_experiment_type is not None and self.has_heavy_up != (
        self.shared_experiment_type == api.ExperimentType.HEAVY_UP
    ):
      raise ValueError(
          f'has_heavy_up={self.has_heavy_up} contradicts'
          f' shared_experiment_type={self.shared_experiment_type.name}.'
      )
    if self.shared_experiment_type is not None and self.has_go_dark != (
        self.shared_experiment_type == api.ExperimentType.GO_DARK
    ):
      raise ValueError(
          f'has_go_dark={self.has_go_dark} contradicts'
          f' shared_experiment_type={self.shared_experiment_type.name}.'
      )
    if (
        self.spend_mode == 'bau_pct'
        and self.shared_experiment_type == api.ExperimentType.HOLDBACK
    ):
      raise ValueError('bau_pct spend_mode is invalid for HOLDBACK cells.')
    if any(not label.strip() for _, label in self.cell_options):
      raise ValueError(
          f'cell_options labels must be non-blank, got {self.cell_options!r}.'
      )


class _RawSimulatorCell(NamedTuple):
  """Internal per-cell simulator inputs plus transient metadata."""

  cell: SimulatorCell
  cell_label: str
  experiment_type: api.ExperimentType
  planned_spend: float | None
  mde_abs: float


def _collect_simulator_cells(
    design_set: api.DesignSet,
    summaries: Sequence[CandidateSummary],
) -> (
    tuple[list[_RawSimulatorCell], CandidateSummary, _NormalPowerParams] | None
):
  """Collects validated simulator cells in ranked candidate and cell order."""
  raw_cells: list[_RawSimulatorCell] = []
  first_summary: CandidateSummary | None = None
  first_params: _NormalPowerParams | None = None

  for summary in summaries:
    design = design_set.designs.get(summary.design_id)
    if design is None:
      continue
    params = _normal_power_params(design)
    if params is None:
      continue
    candidate_cells: list[_RawSimulatorCell] = []
    candidate_valid = bool(summary.cells)
    for cell_name, cell in summary.cells.items():
      if not 0 < cell.mde_abs < math.inf:
        candidate_valid = False
        break
      se_abs = cell.mde_abs / params.z_sum
      if not 0 < se_abs < math.inf:
        candidate_valid = False
        break
      trt_vol: float | None = None
      if 0 < cell.mde < math.inf:
        candidate_vol = cell.mde_abs / cell.mde
        if 0 < candidate_vol < math.inf:
          trt_vol = candidate_vol
      planned = (
          abs(cell.budget) if 0 < abs(cell.budget) < math.inf else None
      )
      bau: float | None = None
      if cell.experiment_type != api.ExperimentType.HOLDBACK:
        raw_bau = treatment_bau_spend(design, cell=cell_name)
        if raw_bau is not None and 0 < raw_bau < math.inf:
          bau = raw_bau
      max_pct = (
          _SIM_GO_DARK_MAX_PCT
          if cell.experiment_type == api.ExperimentType.GO_DARK
          else None
      )
      candidate_cells.append(
          _RawSimulatorCell(
              cell=SimulatorCell(
                  design_id=summary.design_id,
                  cell=cell_name,
                  se_abs=se_abs,
                  treatment_conversions=trt_vol,
                  bau_spend=bau,
                  max_bau_pct=max_pct,
              ),
              cell_label=cell.label,
              experiment_type=cell.experiment_type,
              planned_spend=planned,
              mde_abs=cell.mde_abs,
          )
      )
    if candidate_valid and candidate_cells:
      raw_cells.extend(candidate_cells)
      if first_summary is None:
        first_summary = summary
        first_params = params

  if not raw_cells or first_summary is None or first_params is None:
    return None
  return raw_cells, first_summary, first_params


def _simulator_cell_options(
    raw_cells: Sequence[_RawSimulatorCell],
) -> tuple[tuple[str, str], ...]:
  """`(cell, label)` pill options when multiple cells exist, else `()`."""
  labels_by_cell: dict[str, list[str]] = {}
  for item in raw_cells:
    labels_by_cell.setdefault(item.cell.cell, []).append(item.cell_label)
  if len(labels_by_cell) <= 1:
    return ()
  options: list[tuple[str, str]] = []
  for cell_name in sorted(labels_by_cell, key=util.cell_id_from_cell_name):
    unique = list(dict.fromkeys(labels_by_cell[cell_name]))
    label = (
        unique[0]
        if len(unique) == 1
        else f'Treatment {util.cell_id_from_cell_name(cell_name)}'
    )
    options.append((cell_name, label))
  return tuple(options)


def _decimal_places(value: float, max_places: int = 10) -> int:
  """Number of decimal places in `value`, up to `max_places`."""
  fraction = f'{value:.{max_places}f}'.rstrip('0').partition('.')[2]
  return len(fraction)


def _cell_planned_pct(item: _RawSimulatorCell) -> float | None:
  """Planned spend as `% of treatment-geo BAU`, capped by `max_bau_pct`."""
  if item.planned_spend is None or item.cell.bau_spend is None:
    return None
  pct = 100.0 * item.planned_spend / item.cell.bau_spend
  if not 0 < pct < math.inf:
    return None
  if item.cell.max_bau_pct is not None:
    pct = min(pct, item.cell.max_bau_pct)
  return pct


def _bau_pct_slider(
    raw_cells: Sequence[_RawSimulatorCell],
) -> SliderRange | None:
  """Builds the `% of BAU` slider for non-holdback cells with BAU spend."""
  planned_pct = _cell_planned_pct(raw_cells[0])
  if planned_pct is None:
    planned_pct = 100.0
  # A fractional plan (e.g. a 35.5% heavy-up) keeps one decimal with 0.1
  # steps, so the opening spend matches `conclusive_chance`'s exact budget;
  # whole percentages keep 1-point steps.
  fractional = not math.isclose(
      planned_pct, round(planned_pct), rel_tol=0.0, abs_tol=_SIM_WHOLE_PCT_TOL
  )
  fine_step = _SIM_FRACTIONAL_PCT_STEP if fractional else 1.0
  start = round(planned_pct, 1) if fractional else float(round(planned_pct))
  if all(r.experiment_type == api.ExperimentType.GO_DARK for r in raw_cells):
    # Never above the start, so the start is always on the slider.
    minimum = min(_SIM_GO_DARK_MIN_PCT, max(fine_step, start))
    maximum = _SIM_GO_DARK_MAX_PCT
    initial = round(min(max(start, minimum), maximum), 1)
    return SliderRange(
        minimum=minimum, maximum=maximum, step=fine_step, initial=initial
    )
  initial = max(fine_step, start)
  cell_pcts = [
      p for r in raw_cells if (p := _cell_planned_pct(r)) is not None
  ]
  max_planned = max([initial, *cell_pcts])
  scaled_max = max_planned * _SIM_SPEND_MAX_FACTOR
  if not math.isfinite(scaled_max):
    return None
  raw_min = min(_SIM_HEAVY_UP_MIN_PCT, initial)
  raw_max = max(_SIM_HEAVY_UP_MAX_PCT, float(round(scaled_max)))
  step = (
      fine_step
      if raw_max <= _SIM_BAU_PCT_FINE_MAX
      else float(max(1, round((raw_max - raw_min) / _SIM_BAU_PCT_MAX_STEPS)))
  )
  # Align min and max onto initial's step grid so HTML range inputs land on
  # exact initial and max values without snapping off-grid. Rounding to one
  # decimal drops float drift from a fractional start.
  if step > 1.0:
    steps_below = int((initial - raw_min) // step)
    minimum = round(initial - steps_below * step, 1)
    if minimum <= 0:
      # Float precision at extreme ratios can push the grid below zero; keep
      # the lowest grid point above zero.
      steps_below = max(0, math.ceil(initial / step) - 1)
      minimum = round(initial - steps_below * step, 1)
    steps_above = max(1, math.ceil((raw_max - initial) / step))
    maximum = round(initial + steps_above * step, 1)
  else:
    minimum, maximum = raw_min, raw_max
  # Like `_scaled_slider`, return None rather than raise on unusable bounds.
  if not (0 < minimum <= initial <= maximum < math.inf and minimum < maximum):
    return None
  return SliderRange(
      minimum=minimum, maximum=maximum, step=step, initial=initial
  )


def _scaled_slider(
    initial: float,
    min_divisor: float,
    max_factor: float,
    step_divisor: float,
) -> SliderRange | None:
  """Builds a positive proportional `SliderRange`, or `None` if unusable."""
  raw_min = initial / min_divisor
  raw_max = max_factor * initial
  raw_step = initial / step_divisor
  if not (0 < raw_min < raw_max < math.inf and 0 < raw_step < math.inf):
    return None
  step_digits = report_text.icpd_digits(raw_step, min_digits=2)
  step = round(raw_step, step_digits)
  if step > 0:
    # Round bounds to the finer of the step's and `initial`'s precision, so
    # they stay on `initial`'s step grid (range inputs never snap `initial`)
    # without float drift such as 0.6000000000000001.
    digits = max(step_digits, _decimal_places(initial))
    steps_below = max(1, round((initial - raw_min) / step))
    minimum = round(initial - steps_below * step, digits)
    if minimum <= 0:
      steps_below = max(1, int((initial - step) // step))
      minimum = round(initial - steps_below * step, digits)
    steps_above = max(1, round((raw_max - initial) / step))
    maximum = round(initial + steps_above * step, digits)
  else:
    minimum, maximum, step = raw_min, raw_max, raw_step
  if not (
      0 < minimum < maximum < math.inf
      and 0 < step < math.inf
      and minimum <= initial <= maximum
  ):
    return None
  return SliderRange(
      minimum=minimum, maximum=maximum, step=step, initial=initial
  )


def _effective_bau_spend(cell: SimulatorCell, pct: float) -> float:
  """Currency spend of a non-holdback cell at a `% of BAU` slider setting."""
  if cell.bau_spend is None:
    return 0.0
  capped = (
      min(pct, cell.max_bau_pct) if cell.max_bau_pct is not None else pct
  )
  return (capped / 100.0) * cell.bau_spend


def _simulator_spend_config(
    raw_cells: Sequence[_RawSimulatorCell],
    first_summary: CandidateSummary,
    goals: DesignGoals,
) -> tuple[SimulatorSpendMode, SliderRange, float, float] | None:
  """Resolves spend mode, slider bounds, initial spend, and max base spend."""
  first = raw_cells[0]
  all_bau = all(
      r.experiment_type != api.ExperimentType.HOLDBACK
      and r.cell.bau_spend is not None
      for r in raw_cells
  )
  if all_bau:
    spend_slider = _bau_pct_slider(raw_cells)
    if spend_slider is None:
      return None
    first_spend = _effective_bau_spend(first.cell, spend_slider.initial)
    max_base = max(
        _effective_bau_spend(r.cell, spend_slider.initial) for r in raw_cells
    )
    if not (0 < first_spend < math.inf and 0 < max_base < math.inf):
      return None
    return 'bau_pct', spend_slider, first_spend, max_base

  holdback = [
      c
      for c in first_summary.cells.values()
      if c.experiment_type == api.ExperimentType.HOLDBACK
  ]
  uses_cell_budgets = _uses_cell_budgets(holdback, goals)
  initial_spend = _cell_spend(
      first_summary.cells[first.cell.cell],
      goals,
      len(holdback),
      uses_cell_budgets,
  )
  if not 0 < initial_spend < math.inf:
    # Only the selected candidate's own budget can stand in, so the slider
    # never starts from another candidate's spend.
    fallback = next(
        (
            r.planned_spend
            for r in raw_cells
            if r.cell.design_id == first_summary.design_id
            and r.planned_spend is not None
        ),
        None,
    )
    if fallback is None:
      return None
    initial_spend = fallback
  spend_slider = _scaled_slider(
      initial_spend,
      _SIM_SPEND_MIN_DIVISOR,
      _SIM_SPEND_MAX_FACTOR,
      _SIM_SPEND_STEP_DIVISOR,
  )
  if spend_slider is None:
    return None
  return 'currency', spend_slider, spend_slider.initial, spend_slider.initial


def _snap_alpha(alpha: float) -> float:
  """`alpha`, or the standard level it equals within `_GOAL_REL_TOL`."""
  for standard in _SIM_ALPHAS:
    if math.isclose(alpha, standard, rel_tol=_GOAL_REL_TOL):
      return standard
  return alpha


def _simulator_alpha_options(
    initial_alpha: float, other_alphas: Sequence[float] = ()
) -> tuple[float, tuple[float, ...]]:
  """The snapped initial alpha and the sorted options holding every alpha."""
  initial = _snap_alpha(initial_alpha)
  options = list(_SIM_ALPHAS)
  # Every candidate's own alpha is offered once, so any candidate can be
  # simulated at the level it was designed for.
  for alpha in (initial, *(_snap_alpha(a) for a in other_alphas)):
    if not any(
        math.isclose(alpha, option, rel_tol=_GOAL_REL_TOL) for option in options
    ):
      options.append(alpha)
  return initial, tuple(sorted(options))


def power_simulator(
    design_set: api.DesignSet,
    summaries: Sequence[CandidateSummary],
    goals: DesignGoals = DesignGoals(),
) -> PowerSimulator | None:
  """Prepares per-candidate inputs and control bounds for the power simulator.

  Uses the same normal-approximation standard error (`mde_abs / z_sum`) and
  holdback spend allocation as `conclusive_chance`. The spend slider and the
  planning iCPA start from the selected candidate's first cell; in multi-cell
  designs they keep those values when another cell is picked.

  Args:
    design_set: Output of `run_design`.
    summaries: Ranked candidate summaries from `design_summaries`.
    goals: Design goals (already defaulted with `default_goals`).

  Returns:
    A `PowerSimulator` describing the candidate cells and control ranges, or
    `None` when no candidate has a usable standard error, spend, and iCPA.
  """
  if not summaries:
    return None
  collected = _collect_simulator_cells(design_set, summaries)
  if collected is None:
    return None
  raw_cells, first_summary, first_params = collected

  spend_config = _simulator_spend_config(raw_cells, first_summary, goals)
  if spend_config is None:
    return None
  spend_mode, spend_slider, first_spend, max_base_spend = spend_config

  first_design = design_set.designs[first_summary.design_id]
  if (
      goals.target_cpic is not None
      and not goals.cpic_from_design
      and 0 < goals.target_cpic < math.inf
  ):
    planning_cpic = goals.target_cpic
    cpic_is_user_goal = True
  else:
    holdback_cpic = _holdback_cpics(first_design).get(raw_cells[0].cell.cell)
    if holdback_cpic is not None:
      planning_cpic = holdback_cpic
    elif goals.target_cpic is not None and 0 < goals.target_cpic < math.inf:
      planning_cpic = goals.target_cpic
    else:
      raw_cpic = first_spend / raw_cells[0].mde_abs
      if not 0 < raw_cpic < math.inf:
        return None
      cpic_digits = report_text.icpd_digits(raw_cpic, min_digits=2)
      rounded_cpic = round(raw_cpic, cpic_digits)
      planning_cpic = rounded_cpic if rounded_cpic > 0 else raw_cpic
    cpic_is_user_goal = False
  if not 0 < planning_cpic < math.inf:
    return None
  cpic_slider = _scaled_slider(
      planning_cpic,
      _SIM_CPIC_MIN_DIVISOR,
      _SIM_CPIC_MAX_FACTOR,
      _SIM_CPIC_STEP_DIVISOR,
  )
  if cpic_slider is None:
    return None

  max_se = max(r.cell.se_abs for r in raw_cells)
  max_base_mu = max_base_spend / planning_cpic
  x_min = -_SIM_BELL_SE_PAD * max_se
  x_max = _SIM_BELL_MU_SCALE * max_base_mu + _SIM_BELL_SE_PAD * max_se
  if not (math.isfinite(x_min) and math.isfinite(x_max) and x_min < x_max):
    return None

  candidate_alphas = [
      params.alpha
      for design_id in dict.fromkeys(r.cell.design_id for r in raw_cells)
      if (params := _normal_power_params(design_set.designs[design_id]))
  ]
  initial_alpha, alpha_options = _simulator_alpha_options(
      first_params.alpha, candidate_alphas
  )
  cell_types = {r.experiment_type for r in raw_cells}
  shared_type = next(iter(cell_types)) if len(cell_types) == 1 else None

  return PowerSimulator(
      cells=tuple(r.cell for r in raw_cells),
      cell_options=_simulator_cell_options(raw_cells),
      selected_design_id=first_summary.design_id,
      spend_mode=spend_mode,
      spend_slider=spend_slider,
      cpic_slider=cpic_slider,
      planning_cpic=planning_cpic,
      cpic_is_user_goal=cpic_is_user_goal,
      initial_test_type=first_params.test_type,
      initial_alpha=initial_alpha,
      alpha_options=alpha_options,
      has_heavy_up=any(
          r.experiment_type == api.ExperimentType.HEAVY_UP for r in raw_cells
      ),
      has_go_dark=api.ExperimentType.GO_DARK in cell_types,
      shared_experiment_type=shared_type,
      bell_x_domain=(x_min, x_max),
  )


def pretest_window(
    design: api.Design, data: pd.DataFrame | None = None
) -> tuple[datetime.date, datetime.date] | None:
  """Returns `(start, end)` pretest dates from `data` or `design.data`."""
  source = data if data is not None else design.data
  if source is None or api.DATE not in source.columns:
    return None
  dates = pd.to_datetime(source[api.DATE], errors='coerce').dropna()
  return (dates.min().date(), dates.max().date()) if not dates.empty else None


def aa_window(
    design: api.Design, data: pd.DataFrame | None = None
) -> tuple[datetime.date, datetime.date] | None:
  """Returns the held-out pretest AA evaluation window `(start, end)`."""
  source = data if data is not None else design.data
  config = design.design_config
  n_periods = _test_periods(config)
  if source is None or n_periods is None or api.DATE not in source.columns:
    return None
  dates = pd.to_datetime(source[api.DATE], errors='coerce').dropna()
  if design.excluded_dates:
    excluded = pd.to_datetime(list(design.excluded_dates), errors='coerce')
    dates = dates[~dates.isin(excluded.dropna())]
  unique_dates = dates.sort_values().unique()
  if len(unique_dates) < n_periods:
    return None
  tail = unique_dates[-n_periods:]
  return pd.Timestamp(tail[0]).date(), pd.Timestamp(tail[-1]).date()


def _min_or_nan(values: Iterable[float]) -> float:
  items = [float(value) for value in values]
  return float('nan') if any(math.isnan(v) for v in items) else min(items)


def _min_candidate_metric(
    design_set: api.DesignSet, design_id: str, column: str
) -> float | None:
  """Returns the minimum value (or NaN if any is NaN) of `column`."""
  metrics = design_set.design_metrics
  if (
      metrics is None
      or 'design_id' not in metrics.columns
      or column not in metrics.columns
  ):
    return None
  rows = metrics[metrics['design_id'].astype(str) == design_id]
  return _min_or_nan(rows[column]) if not rows.empty else None


def candidate_r2(design_set: api.DesignSet, design_id: str) -> float | None:
  """Returns the lowest out-of-sample pretest R² across cells, if present."""
  return _min_candidate_metric(design_set, design_id, 'r2')


def candidate_aa_p_value(
    design_set: api.DesignSet, design_id: str
) -> float | None:
  """Returns the lowest pretest AA p-value across cells for `design_id`."""
  design = design_set.designs.get(design_id)
  if design is not None and design.designs:
    return _min_or_nan(cell.p_value for cell in design.designs.values())
  return _min_candidate_metric(design_set, design_id, 'p_value (AA)')


# --------------------------------------------------------------------------
# Candidate comparison.
# --------------------------------------------------------------------------

# Smallest pretest R² that designs without a config accept.
_DEFAULT_MIN_R2 = 0.8
# Series of `pretest_fit`.
OBSERVED_SERIES = 'Observed'
COUNTERFACTUAL_SERIES = 'Counterfactual'
# Most geos in the largest-geos comparison.
_MAX_LARGEST_GEOS = 20
# A geo's spend and conversion shares disagree when one is at least this many
# times the other.
SPEND_GAP_RATIO = 1.5


@dataclasses.dataclass(frozen=True)
class CandidateMetrics:
  """Metrics that compare one ranked candidate with the others.

  Attributes:
    summary: The candidate's summary.
    chance: Chance of a conclusive result at the goals as a 0–1 fraction, or
      None without a usable iCPA goal, valid alpha/power, or finite cell MDE
      and spend.
    max_cpic: Largest iCPA at which every cell's effect is still detectable;
      NaN if unknown.
    treatment_share: Treatment geos' share of pretest conversions as a 0–1
      fraction, or None without positive conversion data.
    r2: Lowest out-of-sample pretest R² over the cells (NaN if any is NaN), or
      None if `design_metrics` has no R².
    min_r2: Smallest R² the design search accepts.
    aa_p_value: Lowest pretest AA p-value over the cells (NaN if any is NaN),
      or None if unknown.
    alpha: Significance level of the design; the AA check passes at a p-value
      of at least this.
  """

  summary: CandidateSummary
  chance: float | None
  max_cpic: float
  treatment_share: float | None
  r2: float | None
  min_r2: float
  aa_p_value: float | None
  alpha: float

  @property
  def fit_passed(self) -> bool | None:
    """Whether `r2` reaches `min_r2`; None if `r2` is missing or not finite."""
    if self.r2 is None or not math.isfinite(self.r2):
      return None
    return self.r2 >= self.min_r2

  @property
  def aa_passed(self) -> bool | None:
    """Whether `aa_p_value` reaches `alpha`; None if missing or invalid."""
    # NaN fails both comparisons, so it counts as unknown too.
    if self.aa_p_value is None or not 0.0 <= self.aa_p_value <= 1.0:
      return None
    return self.aa_p_value >= self.alpha


def candidate_metrics(
    design_set: api.DesignSet,
    summaries: Sequence[CandidateSummary],
    goals: DesignGoals,
) -> Sequence[CandidateMetrics]:
  """Comparison metrics of ranked candidates.

  Args:
    design_set: Output of `run_design`.
    summaries: Candidates from `design_summaries`, usually all of them.
    goals: The goals that `summaries` were ranked against.

  Returns:
    One entry per summary, in the order of `summaries`.
  """
  metrics = []
  for summary in summaries:
    design = design_set.designs[summary.design_id]
    config = design.design_config
    metrics.append(
        CandidateMetrics(
            summary=summary,
            chance=conclusive_chance(summary, design, goals),
            max_cpic=_max_detectable_cpic(summary.cells, goals),
            treatment_share=geo_split(design).treatment_share,
            r2=candidate_r2(design_set, summary.design_id),
            min_r2=(
                float(config.min_r2) if config is not None else _DEFAULT_MIN_R2
            ),
            aa_p_value=candidate_aa_p_value(design_set, summary.design_id),
            alpha=float(config.alpha) if config is not None else _DEFAULT_ALPHA,
        )
    )
  return metrics


def _geo_groups(design: api.Design) -> dict[str, str]:
  """Group label of each design geo: treatment group, control or excluded."""
  groups = {str(geo): _EXCLUDED_LABEL for geo in design.excluded_geos}
  groups.update({str(geo): _CONTROL_LABEL for geo in design.control_geos})
  for cell, label in group_labels(design).items():
    treatment = design.designs[cell].treatment_geos
    groups.update({str(geo): label for geo in treatment})
  return groups


def largest_geos(
    design: api.Design,
    max_geos: int = _MAX_LARGEST_GEOS,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
  """The design geos with the most pretest conversions, and their groups.

  Like `geo_split`, shares leave out the dates that the design excluded and
  are shares of all design geos (treatment, control and excluded); geos with
  negative net conversions count as zero.

  Args:
    design: The design.
    max_geos: Most geos to return.
    data: Optional data override; defaults to `design.data`.

  Returns:
    One row per geo with conversions, the largest first (ties in location
    order), with `location`, `group` (the label of the geo's treatment group,
    'Control' or 'Excluded'), `conversion_share`, `spend_share` (NaN without
    spend data), `spend_ratio` (`spend_share / conversion_share`) and
    `spend_gap` (whether one share is at least `SPEND_GAP_RATIO` times the
    other) columns. Empty without pretest conversions.

  Raises:
    ValueError: If `max_geos` is negative.
  """
  if max_geos < 0:
    raise ValueError(f'max_geos must be at least 0, got {max_geos}.')
  columns = [
      api.LOCATION,
      'group',
      'conversion_share',
      'spend_share',
      'spend_ratio',
      'spend_gap',
  ]
  source = data if data is not None else design.data
  if source is not None:
    source = _lower_columns(source)
  groups = _geo_groups(design)
  conversions = _geo_conversions(design, source)
  conversions = conversions[conversions.index.isin(groups)]
  positive = conversions[conversions > 0]
  if positive.empty:
    return pd.DataFrame(columns=columns)
  total_conversions = float(positive.sum())
  result = pd.DataFrame({
      api.LOCATION: positive.index.astype(str),
      'conversion_share': positive.to_numpy(dtype=float) / total_conversions,
  })
  result = result.sort_values(
      ['conversion_share', api.LOCATION], ascending=[False, True]
  ).head(max_geos)
  result['group'] = result[api.LOCATION].map(groups)
  spend = pd.Series(dtype=float)
  if source is not None:
    spend_cols = list(spend_columns(source, list(design.designs)).values())
    if spend_cols:
      frame = _filter_excluded_dates(source, design.excluded_dates)
      locations = frame[api.LOCATION].astype(str)
      in_design = locations.isin(groups)
      design_frame = frame.loc[in_design]
      # Deduplicate shared channel spend across cells, as in market_bau_spend.
      seen_spend: list[np.ndarray] = []
      unique_cols: list[str] = []
      for col in spend_cols:
        values = design_frame[col].astype(float).to_numpy()
        if not _is_duplicate_series(values, seen_spend):
          seen_spend.append(values)
          unique_cols.append(col)
      spend_frame = design_frame[unique_cols].astype(float)
      spend = (
          spend_frame.where(np.isfinite(spend_frame), 0.0)
          .sum(axis=1)
          .groupby(locations[in_design])
          .sum()
      )
  spend_total = float(spend.sum())
  if spend_total > 0:
    result['spend_share'] = result[api.LOCATION].map(spend) / spend_total
  else:
    result['spend_share'] = math.nan
  result['spend_ratio'] = result['spend_share'] / result['conversion_share']
  # Comparing the larger share with the smaller treats both directions alike,
  # and the tolerance keeps an exact 3:2 split a gap despite rounding. NaN
  # spend shares (no spend data) fail the comparison.
  shares = result[['spend_share', 'conversion_share']].to_numpy(dtype=float)
  larger, smaller = shares.max(axis=1), shares.min(axis=1)
  result['spend_gap'] = larger >= SPEND_GAP_RATIO * smaller * (
      1 - _GOAL_REL_TOL
  )
  return result[columns].reset_index(drop=True)


def _counterfactual_series(
    per_cell: api.PerCellDesign,
) -> pd.DataFrame | None:
  """The cell's observed and counterfactual series by date, if it has them."""
  series = per_cell.counterfactual_conversions
  if series is None or series.empty:
    return None
  # Coerced and parsed before sorting, so text dates sort chronologically and
  # unparseable dates are dropped instead of sorting last into the AA window.
  dates = pd.to_datetime(series['index'], errors='coerce')
  valid = dates.notna()
  if not valid.any():
    return None
  return series.loc[valid].assign(index=dates.loc[valid]).sort_values('index')


def pretest_fit(design: api.Design) -> pd.DataFrame:
  """Observed and counterfactual treatment-geo conversions in the pretest.

  Reads the cells' `counterfactual_conversions`, which `run_design` fills but
  `Design.export_to_json` leaves out.

  Args:
    design: The design.

  Returns:
    One row per cell, pretest date and series, with `cell` (the cell's short
    treatment label, e.g. 'Treatment 1'), `date`, `series` ('Observed' or
    'Counterfactual') and `conversions` columns. Cells without the series are
    left out.
  """
  frames = []
  for cell, label in group_labels(design).items():
    series = _counterfactual_series(design.designs[cell])
    if series is None:
      continue
    dates = series['index'].to_numpy()
    for column, name in (
        ('observed', OBSERVED_SERIES),
        ('counterfactual', COUNTERFACTUAL_SERIES),
    ):
      frames.append(
          pd.DataFrame({
              'cell': report_text.short_label(label),
              'date': dates,
              'series': name,
              api.CONVERSIONS: series[column].to_numpy(dtype=float),
          })
      )
  if not frames:
    return pd.DataFrame(columns=['cell', 'date', 'series', api.CONVERSIONS])
  return pd.concat(frames, ignore_index=True)


@dataclasses.dataclass(frozen=True)
class AaDrift:
  """Drift of one cell's treatment geos from the counterfactual in the AA test.

  The AA window is the end of the pretest, as long as the test. The model was
  fitted without it and nothing changed in it, so any drift there is noise.

  Attributes:
    cell: The cell's short treatment label, e.g. 'Treatment 1'.
    frame: One row per AA window period with `date`, `drift` (cumulative
      observed minus counterfactual conversions) and `mde_effect` (the
      cumulative effect of a lift of exactly the cell's MDE, i.e. MDE ×
      cumulative observed conversions; NaN when the MDE is unknown) columns.
    p_value: The cell's AA p-value.
  """

  cell: str
  frame: pd.DataFrame
  p_value: float

  @property
  def drift(self) -> float:
    """Drift over the whole AA window."""
    return float(self.frame['drift'].iloc[-1])

  @property
  def share_of_mde(self) -> float:
    """`drift` as a fraction of the window's MDE effect.

    NaN unless that effect is finite and positive.
    """
    effect = float(self.frame['mde_effect'].iloc[-1])
    return self.drift / effect if 0 < effect < math.inf else math.nan


def aa_drift(design: api.Design) -> Sequence[AaDrift]:
  """AA drift of each cell, from the cells' counterfactual series.

  Args:
    design: The design.

  Returns:
    One entry per cell, in cell order. Empty without a design config whose
    duration fits its granularity; cells without the series, or with fewer
    periods than the test, are left out.
  """
  n_periods = _test_periods(design.design_config)
  if n_periods is None:
    return []
  drifts = []
  for cell, label in group_labels(design).items():
    per_cell = design.designs[cell]
    series = _counterfactual_series(per_cell)
    if series is None or len(series) < n_periods:
      continue
    window = series.tail(n_periods)
    observed = window['observed'].to_numpy(dtype=float)
    noise = observed - window['counterfactual'].to_numpy(dtype=float)
    drifts.append(
        AaDrift(
            cell=report_text.short_label(label),
            frame=pd.DataFrame({
                'date': window['index'].to_numpy(),
                'drift': np.cumsum(noise),
                'mde_effect': (
                    per_cell.minimum_detectable_effect * np.cumsum(observed)
                ),
            }),
            p_value=float(per_cell.p_value),
        )
    )
  return drifts


# --------------------------------------------------------------------------
# Analysis.
# --------------------------------------------------------------------------


def _lower_columns(data: pd.DataFrame) -> pd.DataFrame:
  """Returns a shallow copy of `data` with lowercased string column names."""
  frame = data.copy(deep=False)
  frame.columns = pd.Index(str(column).lower() for column in frame.columns)
  return frame


def _relative_change(before: float, after: float) -> float | None:
  """Returns `(after / before) - 1`, or `None` when `before` is non-positive."""
  return after / before - 1.0 if before > 0 else None


def _spend_by_geo(
    frame: pd.DataFrame,
    geos: Collection[str],
    column: str,
    n_periods: int,
) -> pd.Series:
  """Returns average per-period spend per geo over `n_periods`."""
  rows = frame[frame[api.LOCATION].astype(str).isin(geos)]
  if rows.empty:
    return pd.Series(dtype=float)
  return (
      rows.groupby(rows[api.LOCATION].astype(str))[column].sum()
      / max(n_periods, 1)
  )


@dataclasses.dataclass(frozen=True)
class AnalysisWindow:
  """Planned and observed date bounds for an analysis run.

  Attributes:
    start: First period timestamp of the analysis window.
    end: Last period timestamp of the analysis window (may extend past
      `planned_end` to include a cooldown period).
    planned_days: Planned test duration in calendar days (must be at least
      `interval_days`).
    interval_days: Calendar days per data period (`1` for daily, `7` for
      weekly).
  """

  start: pd.Timestamp
  end: pd.Timestamp
  planned_days: int
  interval_days: int = 1

  def __post_init__(self):
    if self.interval_days <= 0:
      raise ValueError(
          f'interval_days must be positive, got {self.interval_days}.'
      )
    if self.planned_days < self.interval_days:
      raise ValueError(
          f'planned_days ({self.planned_days}) must be at least'
          f' interval_days ({self.interval_days}).'
      )
    if self.planned_days % self.interval_days != 0:
      raise ValueError('planned_days must be a multiple of interval_days.')
    if pd.isna(self.start) or pd.isna(self.end):
      raise ValueError('start and end must be valid timestamps.')
    if self.end < self.start:
      raise ValueError(
          f'end ({self.end}) must be on or after start ({self.start}).'
      )

  @property
  def observed_periods(self) -> int:
    """Number of analysed periods."""
    return int((self.end - self.start).days) // self.interval_days + 1

  @property
  def observed_days(self) -> int:
    """Inclusive calendar days spanned by the analysed periods."""
    return self.observed_periods * self.interval_days

  @property
  def planned_periods(self) -> int:
    """Number of planned test periods."""
    return self.planned_days // self.interval_days

  @property
  def planned_end(self) -> pd.Timestamp:
    """Last planned test period timestamp based on `planned_days`."""
    return self.start + pd.Timedelta(
        days=(self.planned_periods - 1) * self.interval_days
    )

  @property
  def cooldown_periods(self) -> int:
    """Number of cooldown periods after `planned_end`."""
    return max(0, self.observed_periods - self.planned_periods)

  @property
  def has_cooldown(self) -> bool:
    """Whether any cooldown periods follow `planned_end`."""
    return self.cooldown_periods > 0

  @property
  def test_end(self) -> pd.Timestamp:
    """Last analysed timestamp that falls within the planned test period."""
    return min(self.end, self.planned_end)

  @property
  def cooldown_start(self) -> pd.Timestamp:
    """First period timestamp after `planned_end`."""
    return self.planned_end + pd.Timedelta(days=self.interval_days)

  @property
  def cooldown_end(self) -> pd.Timestamp:
    """Last calendar day of the observed analysis window."""
    return self.start + pd.Timedelta(days=self.observed_days - 1)

  @property
  def is_weekly(self) -> bool:
    """Whether each period spans one week."""
    return self.interval_days == 7

  @property
  def complete(self) -> bool:
    """Whether the analysis covers every planned test period."""
    return self.observed_periods >= self.planned_periods

  @property
  def test_days(self) -> int:
    """Calendar days of the planned test that the analysis covers."""
    return min(self.observed_days, self.planned_days)


def analysis_window(result: api.AnalysisResult) -> AnalysisWindow:
  """Returns the planned and observed date window of `result`.

  `end` is clamped to the latest observed period inside
  `[analysis_start_date, analysis_end_date]` when `counterfactual_conversions`
  stops before `analysis_end_date`, so empty trailing dates never create a
  phantom cooldown band.

  Args:
    result: Analysis output providing the config and per-cell time series.
  """
  config = result.analysis_config
  design_config = config.design.design_config
  if design_config is None:
    raise ValueError('Design config is required for analysis.')
  start = pd.Timestamp(config.analysis_start_date)
  end = pd.Timestamp(config.analysis_end_date)
  observed_ends: list[pd.Timestamp] = []
  for metrics in result.results.values():
    if metrics.counterfactual_conversions.empty:
      continue
    idx = pd.to_datetime(metrics.counterfactual_conversions.index)
    in_range = idx[(idx >= start) & (idx <= end)]
    if not in_range.empty:
      observed_ends.append(pd.Timestamp(in_range.max()))
  if observed_ends:
    end = max(observed_ends)
  interval_days = api.GRANULARITY_SPECS[
      design_config.time_granularity
  ].interval_days
  planned_days = design_config.experiment_duration.days
  return AnalysisWindow(
      start=start,
      end=end,
      planned_days=planned_days,
      interval_days=interval_days,
  )


def _alpha(result: api.AnalysisResult) -> float:
  """Returns the exact alpha of `result` (from its config or its design)."""
  config = result.analysis_config
  alpha = config.alpha
  if alpha is None and config.design.design_config is not None:
    alpha = config.design.design_config.alpha
  if alpha is None:
    raise ValueError('Analysis confidence level requires alpha.')
  return float(alpha)


def confidence_level(result: api.AnalysisResult) -> float:
  """Returns the confidence level (`1 - alpha`) of `result`."""
  return 1.0 - _alpha(result)


@dataclasses.dataclass(frozen=True)
class EffectSplit:
  """Incremental effect split between the planned test and cooldown periods.

  Attributes:
    test_effect: Cumulative lift at the planned test end.
    cooldown_effect: Additional lift accrued during the cooldown period.
    test_lower: Lower confidence bound of `test_effect`, or `None` if absent.
    test_upper: Upper confidence bound of `test_effect`, or `None` if absent.
  """

  test_effect: float
  cooldown_effect: float
  test_lower: float | None = None
  test_upper: float | None = None


def effect_split(
    metrics: api.AnalysisMetrics, window: AnalysisWindow
) -> EffectSplit | None:
  """Splits cumulative lift at `window.planned_end` into test vs. cooldown.

  Args:
    metrics: Per-cell analysis metrics holding `cumulative_lift`.
    window: Analysis date window.

  Returns:
    An `EffectSplit`, or `None` when there is no cooldown period, when
    `cumulative_lift` is missing/empty, when `cumulative_lift` does not span
    both sides of `window.planned_end`, or when split `lift` values are
    non-finite.
  """
  cumulative = metrics.cumulative_lift
  if not window.has_cooldown or cumulative is None or cumulative.empty:
    return None
  frame = cumulative.copy()
  frame.index = pd.to_datetime(frame.index)
  frame = frame.sort_index()
  frame = frame[(frame.index >= window.start) & (frame.index <= window.end)]
  in_test = frame[frame.index <= window.planned_end]
  if in_test.empty or len(in_test) == len(frame):
    return None
  test_end_row = in_test.iloc[-1]
  test_effect = float(test_end_row['lift'])
  total_effect = float(frame['lift'].iloc[-1])
  if not (math.isfinite(test_effect) and math.isfinite(total_effect)):
    return None

  def _bound(column: str) -> float | None:
    if pd.isna(test_end_row[column]):
      return None
    return float(test_end_row[column])

  return EffectSplit(
      test_effect=test_effect,
      cooldown_effect=total_effect - test_effect,
      test_lower=_bound('lower_bound'),
      test_upper=_bound('upper_bound'),
  )


@dataclasses.dataclass(frozen=True)
class WindowTotals:
  """Total observed and counterfactual conversions over an analysis window.

  Attributes:
    observed: Total observed conversions across valid periods in the window.
    counterfactual: Total counterfactual conversions across the same periods.
    periods: Number of valid periods included in both totals.
  """

  observed: float
  counterfactual: float
  periods: int


def window_totals(
    metrics: api.AnalysisMetrics, window: AnalysisWindow
) -> WindowTotals | None:
  """Returns observed/counterfactual totals in `[window.start, window.end]`.

  Args:
    metrics: Per-cell analysis metrics holding `counterfactual_conversions`.
    window: Analysis date window.

  Returns:
    A `WindowTotals` over `[window.start, window.end]`, or `None` when
    `counterfactual_conversions` is missing, empty, or has no rows with
    finite `observed` and `counterfactual` values in the window.
  """
  frame = metrics.counterfactual_conversions
  if frame is None or frame.empty:
    return None
  dates = pd.to_datetime(frame.index)
  in_window = frame[(dates >= window.start) & (dates <= window.end)]
  if in_window.empty:
    return None
  valid = (
      in_window[['observed', 'counterfactual']]
      .replace([float('inf'), float('-inf')], float('nan'))
      .dropna()
  )
  if valid.empty:
    return None
  return WindowTotals(
      observed=float(valid['observed'].sum()),
      counterfactual=float(valid['counterfactual'].sum()),
      periods=len(valid),
  )


@dataclasses.dataclass(frozen=True)
class PeriodGap:
  """Summary of per-period pointwise differences over the analysis window.

  Attributes:
    mean: Mean per-period pointwise difference across the analysed periods.
    periods: Number of analysed periods included in the mean (days for daily
      data, weeks for weekly data).
    periods_above_zero: Count of periods whose lower confidence bound stays
      strictly above zero, or `None` when lower bounds are unavailable.
  """

  mean: float
  periods: int
  periods_above_zero: int | None


def period_gap(
    metrics: api.AnalysisMetrics, window: AnalysisWindow
) -> PeriodGap | None:
  """Summarizes the per-period gap between observed and counterfactual KPI.

  Args:
    metrics: Per-cell analysis metrics holding `pointwise_difference`.
    window: Analysis date window.

  Returns:
    A `PeriodGap` summary over `[window.start, window.end]`, or `None` when
    `pointwise_difference` is missing, empty, or has no finite differences
    inside the window.
  """
  frame = metrics.pointwise_difference
  if frame is None or frame.empty:
    return None
  dates = pd.to_datetime(frame.index)
  inside = frame[(dates >= window.start) & (dates <= window.end)]
  valid = inside[inside['difference'].notna()]
  if valid.empty:
    return None
  mean = float(valid['difference'].mean())
  if not math.isfinite(mean):
    return None
  above_zero: int | None = None
  if valid['lower_bound'].notna().any():
    above_zero = int((valid['lower_bound'] > 0).sum())
  return PeriodGap(
      mean=mean,
      periods=len(valid),
      periods_above_zero=above_zero,
  )


def _is_flat_spend_change(change: float) -> bool:
  """Whether a relative spend shift is too small to distinguish from flat."""
  return abs(change) <= _FLAT_SPEND_THRESHOLD


def _pretest_mask(
    dates: pd.Series,
    window: AnalysisWindow,
    pretest_end_date: pd.Timestamp | None,
) -> pd.Series:
  """Returns a boolean mask for pretest dates respecting `pretest_end_date`."""
  if pretest_end_date is not None:
    return dates <= pd.Timestamp(pretest_end_date)
  return dates < window.start


@dataclasses.dataclass(frozen=True)
class _PreparedSpendData:
  """Pre-parsed spend input shared by `spend_by_group` and `execution_checks`."""

  frame: pd.DataFrame
  dates: pd.Series
  locations: pd.Series
  window: AnalysisWindow
  pretest_mask: pd.Series
  spend_cols: Mapping[str, str]
  control_geos: set[str]


def _prepare_spend_data(
    result: api.AnalysisResult,
    data: pd.DataFrame | None,
) -> _PreparedSpendData | None:
  """Normalizes spend input, resolves spend columns, and parses date bounds."""
  if data is None:
    return None
  frame = _lower_columns(data)
  if api.DATE not in frame.columns or api.LOCATION not in frame.columns:
    return None
  design = result.analysis_config.design
  spend_cols = spend_columns(frame, list(design.designs))
  if not spend_cols:
    return None
  control_geos = {str(geo) for geo in design.control_geos}
  study_geos = control_geos.union(*(
      {str(geo) for geo in per_cell.treatment_geos}
      for per_cell in design.designs.values()
  ))
  frame = _filter_excluded_dates(frame, result.excluded_dates)
  frame = frame[frame[api.LOCATION].astype(str).isin(study_geos)]
  window = analysis_window(result)
  dates = pd.to_datetime(frame[api.DATE])
  pretest_mask = _pretest_mask(
      dates, window, result.analysis_config.pretest_end_date
  )
  return _PreparedSpendData(
      frame=frame,
      dates=dates,
      locations=frame[api.LOCATION].astype(str),
      window=window,
      pretest_mask=pretest_mask,
      spend_cols=spend_cols,
      control_geos=control_geos,
  )


def spend_by_group(
    result: api.AnalysisResult, data: pd.DataFrame, cell: str
) -> pd.DataFrame:
  """Returns per-period total and pretest-indexed spend for `cell` and control.

  Excludes `result.excluded_dates`, post-window dates after
  `analysis_window(result).end`, and any washout gap between
  `result.analysis_config.pretest_end_date` and `window.start`. Group names use
  short labels (`'Treatment'` for single-cell, `'Treatment 1'` for multi-cell)
  and `'Control'` so chart legends and execution checks share one label
  vocabulary.

  Args:
    result: Analysis output providing the design and date bounds.
    data: Input geo table containing `date`, `location`, and spend columns.
    cell: Cell name in `result.analysis_config.design.designs`.

  Returns:
    A DataFrame with columns `['date', 'group', 'spend', 'index']` where
    `index` scales each group's spend to its pretest mean = 100 (`NaN` when a
    group has no positive pretest baseline), or an empty DataFrame with those
    columns when spend or required columns are absent.

  Raises:
    ValueError: If `cell` is not in `result.analysis_config.design.designs`.
  """
  design = result.analysis_config.design
  if cell not in design.designs:
    raise ValueError(f'Unknown cell {cell!r}.')
  empty = pd.DataFrame(columns=['date', 'group', 'spend', 'index'])
  prepared = _prepare_spend_data(result, data)
  if prepared is None:
    return empty
  column = prepared.spend_cols.get(cell)
  if column is None:
    return empty

  window = prepared.window
  pretest_end = result.analysis_config.pretest_end_date
  short_treatment = report_text.short_label(group_labels(design)[cell])
  treatment = {str(geo) for geo in design.designs[cell].treatment_geos}
  group = pd.Series(None, index=prepared.frame.index, dtype=object)
  group[prepared.locations.isin(prepared.control_geos)] = _CONTROL_LABEL
  group[prepared.locations.isin(treatment)] = short_treatment

  in_scope = prepared.pretest_mask | (
      (prepared.dates >= window.start) & (prepared.dates <= window.end)
  )
  keep = group.notna() & in_scope
  if not keep.any():
    return empty
  active_dates = pd.DatetimeIndex(sorted(prepared.dates[keep].unique()))
  present_groups = sorted(group[keep].unique())
  filtered = pd.DataFrame({
      'date': prepared.dates[keep],
      'group': group[keep],
      'spend': prepared.frame.loc[keep, column].astype(float),
  })
  full_index = pd.MultiIndex.from_product(
      [active_dates, present_groups], names=['date', 'group']
  )
  # Reindex across active study-geo dates so omitted zero-spend rows plot at 0.
  totals = (
      filtered.groupby(['date', 'group'])['spend']
      .sum()
      .reindex(full_index, fill_value=0.0)
      .reset_index()
  )
  pretest_rows = totals[_pretest_mask(totals['date'], window, pretest_end)]
  pretest_mean = pretest_rows.groupby('group')['spend'].mean()
  baseline = totals['group'].map(pretest_mean)
  totals['index'] = 100.0 * totals['spend'] / baseline.where(baseline > 0)
  return totals.sort_values(['date', 'group']).reset_index(drop=True)


@dataclasses.dataclass(frozen=True)
class ExecutionCheck:
  """Observed vs. planned spend change for one treatment cell.

  Attributes:
    cell: Cell name, e.g. `'cell_1'`.
    label: Short display label, e.g. `'Treatment'` or `'Treatment 1'`.
    experiment_type: Experiment type of the cell.
    has_spend: Whether usable spend data was available for the test period.
    observed_change: Treatment spend change relative to the control trend
      (difference-in-differences), or `None` without a pretest baseline.
    planned_change: Planned relative spend change (for example `-1.0` for
      go-dark, `+0.5` for a 50% heavy-up), or `None` when unplanned.
    verified: Whether `observed_change` matches `planned_change` within the
      plan tolerance and no geos are flagged; `None` when unverified.
    issue_geos: Sorted display names of treatment geos whose spend violated the
      experiment type during the test period.
    control_change: Raw per-period control spend change vs. pretest, or `None`.
    treatment_change: Raw per-period treatment spend change vs. pretest, or
      `None` without a pretest baseline.
  """

  cell: str
  label: str
  experiment_type: api.ExperimentType
  has_spend: bool
  observed_change: float | None = None
  planned_change: float | None = None
  verified: bool | None = None
  issue_geos: tuple[str, ...] = ()
  control_change: float | None = None
  treatment_change: float | None = None

  @property
  def status(self) -> bool | None:
    """Check outcome (`True` pass, `False` warn, `None` cannot be judged)."""
    if not self.has_spend:
      return None
    if self.issue_geos:
      return False
    if self.observed_change is None:
      return None
    if self.verified is not None:
      return self.verified
    wrong_direction = (
        self.observed_change >= 0.0
        if self.experiment_type == api.ExperimentType.GO_DARK
        else self.observed_change <= 0.0
    )
    if wrong_direction or _is_flat_spend_change(self.observed_change):
      return False
    return None


@dataclasses.dataclass(frozen=True)
class _SpendSlice:
  """Pre-parsed period slice shared across per-cell execution checks."""

  frame: pd.DataFrame
  dates: pd.Series
  locations: pd.Series


def _flagged_treatment_geos(
    treatment_geos: set[str],
    pre_by_geo: pd.Series,
    test_by_geo: pd.Series,
    trend: float,
    experiment_type: api.ExperimentType,
    planned: float | None,
    geo_names: Mapping[str, str],
) -> tuple[str, ...]:
  """Returns sorted display names of treatment geos violating the plan."""
  tolerance = _PLAN_TOLERANCE * abs(planned) if planned is not None else 0.0
  dark_share = _GO_DARK_MAX_SPEND_SHARE
  if planned is not None and planned > -1.0:
    dark_share = max(dark_share, 1.0 + planned + tolerance)

  issues: list[str] = []
  for geo in sorted(treatment_geos):
    before = float(pre_by_geo.get(geo, 0.0)) * trend
    during = float(test_by_geo.get(geo, 0.0))
    if experiment_type == api.ExperimentType.GO_DARK:
      flagged = during > 0 and (
          during >= before or during > dark_share * before
      )
    elif experiment_type == api.ExperimentType.HEAVY_UP:
      flagged = during <= before
    else:
      flagged = during <= 0
    if flagged:
      issues.append(geo_names.get(geo, geo))
  return tuple(sorted(issues))


def _verify_planned_change(
    experiment_type: api.ExperimentType,
    observed: float | None,
    planned: float | None,
    has_issues: bool,
) -> bool | None:
  """Returns whether `observed` matches `planned` within tolerance."""
  if planned is None or observed is None:
    return None
  moved_right_way = (
      observed < 0.0
      if experiment_type == api.ExperimentType.GO_DARK
      else observed > 0.0
  )
  tolerance = _PLAN_TOLERANCE * abs(planned)
  return (
      moved_right_way
      and not _is_flat_spend_change(observed)
      and abs(observed - planned) <= tolerance
      and not has_issues
  )


def _check_cell_execution(
    cell: str,
    label: str,
    experiment_type: api.ExperimentType,
    planned: float | None,
    treatment_geos: set[str],
    control: set[str],
    column: str | None,
    pretest: _SpendSlice,
    test: _SpendSlice,
    geo_names: Mapping[str, str],
) -> ExecutionCheck:
  """Computes the spend execution check for a single treatment cell."""
  cell_geos = treatment_geos | control
  cell_test_mask = test.locations.isin(cell_geos)
  if column is None or not cell_test_mask.any():
    return ExecutionCheck(
        cell=cell,
        label=label,
        experiment_type=experiment_type,
        has_spend=False,
        planned_change=planned,
    )

  cell_pretest_mask = pretest.locations.isin(cell_geos)
  cell_pretest = pretest.frame[cell_pretest_mask]
  cell_test = test.frame[cell_test_mask]
  pretest_periods = max(int(pretest.dates[cell_pretest_mask].nunique()), 1)
  test_periods = max(int(test.dates[cell_test_mask].nunique()), 1)

  pre_by_geo = _spend_by_geo(
      cell_pretest, treatment_geos, column, pretest_periods
  )
  test_by_geo = _spend_by_geo(
      cell_test, treatment_geos, column, test_periods
  )
  pre_spend = float(pre_by_geo.sum())
  test_spend = float(test_by_geo.sum())

  # Control geos keep BAU spend, so their movement captures seasonality.
  pre_control = float(
      _spend_by_geo(cell_pretest, control, column, pretest_periods).sum()
  )
  test_control = float(
      _spend_by_geo(cell_test, control, column, test_periods).sum()
  )
  trend = (
      test_control / pre_control
      if pre_control > 0 and test_control > 0
      else 1.0
  )
  observed = test_spend / (pre_spend * trend) - 1.0 if pre_spend > 0 else None
  issue_geos = _flagged_treatment_geos(
      treatment_geos,
      pre_by_geo,
      test_by_geo,
      trend,
      experiment_type,
      planned,
      geo_names,
  )
  verified = _verify_planned_change(
      experiment_type, observed, planned, bool(issue_geos)
  )
  return ExecutionCheck(
      cell=cell,
      label=label,
      experiment_type=experiment_type,
      has_spend=True,
      observed_change=observed,
      planned_change=planned,
      verified=verified,
      issue_geos=issue_geos,
      control_change=_relative_change(pre_control, test_control),
      treatment_change=_relative_change(pre_spend, test_spend),
  )


def execution_checks(
    result: api.AnalysisResult,
    data: pd.DataFrame | None,
    geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
) -> Sequence[ExecutionCheck]:
  """Checks whether treatment spend changed as planned during the test period.

  Compares per-period spend during `[window.start, window.test_end]` (excluding
  cooldown dates and `result.excluded_dates`) against the pretest baseline
  using control-geo spend movement to adjust for seasonality.

  Args:
    result: Analysis output providing the design, dates, and excluded dates.
    data: Optional analysis input table containing spend columns; when `None` or
      missing required columns, returns checks with `has_spend=False`.
    geo_metadata: Optional `{location: geo_name}` mapping or DataFrame for
      formatting flagged geo names.

  Returns:
    One `ExecutionCheck` per cell in cell-ID order.
  """
  design = result.analysis_config.design
  geo_names = normalize_geo_metadata(geo_metadata)
  cell_specs = [
      (cell, report_text.short_label(label), experiment_type, planned)
      for cell, (label, experiment_type, _, planned) in zip(
          experiment_types(design), spend_changes(design), strict=True
      )
  ]

  def _missing_checks() -> list[ExecutionCheck]:
    return [
        ExecutionCheck(
            cell=cell,
            label=label,
            experiment_type=experiment_type,
            has_spend=False,
            planned_change=planned,
        )
        for cell, label, experiment_type, planned in cell_specs
    ]

  prepared = _prepare_spend_data(result, data)
  if prepared is None:
    return _missing_checks()
  window = prepared.window
  test_mask = (
      (prepared.dates >= window.start) & (prepared.dates <= window.test_end)
  )
  test_frame = prepared.frame[test_mask]
  if test_frame.empty:
    return _missing_checks()
  pretest_frame = prepared.frame[prepared.pretest_mask]
  pretest_slice = _SpendSlice(
      frame=pretest_frame,
      dates=prepared.dates[prepared.pretest_mask],
      locations=prepared.locations[prepared.pretest_mask],
  )
  test_slice = _SpendSlice(
      frame=test_frame,
      dates=prepared.dates[test_mask],
      locations=prepared.locations[test_mask],
  )
  return [
      _check_cell_execution(
          cell=cell,
          label=label,
          experiment_type=experiment_type,
          planned=planned,
          treatment_geos={
              str(geo) for geo in design.designs[cell].treatment_geos
          },
          control=prepared.control_geos,
          column=prepared.spend_cols.get(cell),
          pretest=pretest_slice,
          test=test_slice,
          geo_names=geo_names,
      )
      for cell, label, experiment_type, planned in cell_specs
  ]


# --------------------------------------------------------------------------
# Pretest data quality.
# --------------------------------------------------------------------------


# Robust z-scores beyond this size mark a strongly unusual geo-week.
STRONG_Z = 3.0
# Scales a median absolute deviation (MAD) to a standard deviation.
_MAD_TO_STD = 1.4826
# Relative size below which a geo's deviation counts as floating-point noise.
_REL_TOL = 1e-9
_MAX_HEATMAP_GEOS = 24


class GeoStatus(enum.Enum):
  """Pretest data status of a geo."""

  HAS_DATA = 'has_data'
  FLAGGED = 'flagged'
  NO_CONVERSIONS = 'no_conversions'
  USER_EXCLUDED = 'user_excluded'


@dataclasses.dataclass(frozen=True)
class PretestQuality:
  """Data quality findings of a design's pretest data.

  The data quality checks run on the data left after the user's exclusions,
  so flagged geos and dates never overlap user-excluded ones.

  Attributes:
    geos: Every geo of the pretest data, in location order.
    flagged_geos: Geos with spend but no conversions, flagged by the data
      quality checks.
    empty_geos: Other geos without pretest conversions. The checks don't flag
      them, so the report suggests excluding them.
    user_excluded_geos: Geos that the design constraints exclude, as given, so
      they can fall outside the data; re-running with them keeps the user's
      settings.
    flagged_dates: Dates whose total conversions are far from the pretest
      trend, flagged by the data quality checks.
    user_excluded_dates: Dates that the design constraints exclude, as given,
      so they can fall outside the pretest; re-running with them keeps the
      user's settings.
    geos_auto_excluded: Whether the design excluded `flagged_geos`.
    dates_auto_excluded: Whether the design excluded `flagged_dates`.
  """

  geos: tuple[str, ...]
  flagged_geos: tuple[str, ...]
  empty_geos: tuple[str, ...]
  user_excluded_geos: tuple[str, ...]
  flagged_dates: tuple[pd.Timestamp, ...]
  user_excluded_dates: tuple[pd.Timestamp, ...]
  geos_auto_excluded: bool
  dates_auto_excluded: bool

  def geo_status(self, location: str) -> GeoStatus:
    """Returns the data status of a geo; user exclusions come first."""
    if location in self.user_excluded_geos:
      return GeoStatus.USER_EXCLUDED
    if location in self.flagged_geos:
      return GeoStatus.FLAGGED
    if location in self.empty_geos:
      return GeoStatus.NO_CONVERSIONS
    return GeoStatus.HAS_DATA

  @property
  def has_suggestions(self) -> bool:
    """Whether there are new geos or dates to suggest excluding."""
    return bool(
        self.empty_geos
        or (self.flagged_geos and not self.geos_auto_excluded)
        or (self.flagged_dates and not self.dates_auto_excluded)
    )

  def suggested_exclusions(
      self,
  ) -> tuple[tuple[str, ...], tuple[pd.Timestamp, ...]]:
    """Geos and dates to exclude when re-running the design.

    Keeps the user's exclusions and adds the empty geos, plus the flagged geos
    and dates that the design did not exclude automatically.

    Returns:
      `(geos, dates)`, each sorted.
    """
    geos = {*self.user_excluded_geos, *self.empty_geos}
    if not self.geos_auto_excluded:
      geos.update(self.flagged_geos)
    dates = set(self.user_excluded_dates)
    if not self.dates_auto_excluded:
      dates.update(self.flagged_dates)
    return tuple(sorted(geos)), tuple(sorted(dates))


def _pretest_source(
    design: api.Design, data: pd.DataFrame | None
) -> pd.DataFrame:
  """Returns `data` or `design.data`; raises ValueError if neither is set."""
  source = data if data is not None else design.data
  if source is None:
    raise ValueError('The design has no pretest data.')
  return source


def _without_geos(data: pd.DataFrame, geos: Collection[str]) -> pd.DataFrame:
  """Returns the rows of `data` whose location is not in `geos`."""
  return data[~data[api.LOCATION].astype(str).isin(list(geos))]


def pretest_quality(
    design: api.Design, data: pd.DataFrame | None = None
) -> PretestQuality | None:
  """Collects the data quality findings of a design's pretest data.

  Reads the design's constraints and data quality check result; nothing is
  checked again. Without constraints, the design's exclusions other than the
  automatically excluded flags count as the user's.

  Args:
    design: The design.
    data: Optional data override; defaults to `design.data`.

  Returns:
    The findings, or None if there is no pretest data with dates, locations
    and conversions.
  """
  source = data if data is not None else design.data
  if (
      source is None
      or source.empty
      or api.DATE not in source.columns
      or api.LOCATION not in source.columns
      or api.CONVERSIONS not in source.columns
  ):
    return None
  geos = tuple(sorted(source[api.LOCATION].astype(str).unique()))
  result = design.quality_check_result
  config = result.quality_check_config if result is not None else None
  geos_auto_excluded = config is not None and config.exclude_geos_no_response
  dates_auto_excluded = config is not None and config.exclude_outlier_dates
  raw_outlier_geos = {
      str(geo) for geo in (result.outlier_geos if result else ())
  }
  outlier_geos = set(geos) & raw_outlier_geos
  outlier_dates = {
      pd.Timestamp(date) for date in (result.outlier_dates if result else ())
  }
  constraints = design.constraints
  if constraints is not None:
    user_geos = {str(geo) for geo in constraints.excluded_geos}
    user_dates = {pd.Timestamp(date) for date in constraints.excluded_dates}
  else:
    # The design's exclusions that the checks didn't make are the user's.
    user_geos = {str(geo) for geo in design.excluded_geos}
    user_dates = {pd.Timestamp(date) for date in design.excluded_dates}
    if geos_auto_excluded:
      user_geos -= raw_outlier_geos
    if dates_auto_excluded:
      user_dates -= outlier_dates
  # The checks run on the data left after the user's exclusions.
  flagged_geos = outlier_geos - user_geos
  flagged_dates = outlier_dates - user_dates
  totals = _geo_conversions(design, source)
  empty_geos = tuple(
      geo
      for geo in geos
      if totals.get(geo, 0.0) <= 0
      and geo not in flagged_geos
      and geo not in user_geos
  )
  return PretestQuality(
      geos=geos,
      flagged_geos=tuple(sorted(flagged_geos)),
      empty_geos=empty_geos,
      user_excluded_geos=tuple(sorted(user_geos)),
      flagged_dates=tuple(sorted(flagged_dates)),
      user_excluded_dates=tuple(sorted(user_dates)),
      geos_auto_excluded=geos_auto_excluded,
      dates_auto_excluded=dates_auto_excluded,
  )


def pretest_totals(
    design: api.Design,
    quality: PretestQuality,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
  """Pretest totals per date over the geos that the quality checks saw.

  User-excluded geos are left out, like in the data quality checks, but every
  date is kept so that flagged and user-excluded dates can be marked.

  Args:
    design: The design.
    quality: Findings of `pretest_quality` for the same design and data.
    data: Optional data override; defaults to `design.data`.

  Returns:
    One row per date, in date order, with `date`, `conversions` and `marked`
    columns, plus `spend` (summed over the spend columns) if the data has
    spend.

  Raises:
    ValueError: If there is no pretest data.
  """
  frame = _without_geos(
      _pretest_source(design, data), quality.user_excluded_geos
  )
  spend = list(spend_columns(frame).values())
  by_date = (
      frame.groupby(pd.to_datetime(frame[api.DATE]))[[api.CONVERSIONS, *spend]]
      .sum()
      .sort_index()
  )
  totals = pd.DataFrame({
      'date': by_date.index,
      'conversions': by_date[api.CONVERSIONS].to_numpy(),
  })
  if spend:
    totals['spend'] = by_date[spend].sum(axis=1).to_numpy()
  totals['marked'] = totals['date'].isin(
      {*quality.flagged_dates, *quality.user_excluded_dates}
  )
  return totals


def is_weekly_design(design: api.Design) -> bool:
  """Returns whether `design` uses weekly time granularity."""
  config = design.design_config
  return (
      config is not None
      and config.time_granularity == api.TimeGranularity.WEEKLY
  )


def weekly_geo_conversions(
    design: api.Design,
    quality: PretestQuality,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
  """Pretest conversions per geo and week.

  Daily data is summed over full Monday-to-Sunday calendar weeks; partial
  boundary weeks at the start or end of the pretest are dropped so short
  edges don't look like tracking gaps. Weekly data is used as is.
  User-excluded geos are left out. The dates that the design excluded stay
  in, so the weeks show the spikes that the data quality checks found.

  Args:
    design: The design; its time granularity tells whether to sum weeks.
    quality: Findings of `pretest_quality` for the same design and data.
    data: Optional data override; defaults to `design.data`.

  Returns:
    Conversions indexed by location, in location order, with one column per
    week labelled by its Monday (or its first date for weekly data), in date
    order. Weeks without rows count as 0.

  Raises:
    ValueError: If there is no pretest data.
  """
  frame = _without_geos(
      _pretest_source(design, data), quality.user_excluded_geos
  )
  if frame.empty:
    return pd.DataFrame()
  dates = pd.to_datetime(frame[api.DATE])
  weeks = _week_labels(dates, weekly=is_weekly_design(design))
  if not is_weekly_design(design):
    # Drop truncated boundary weeks; interior missing-day weeks stay in.
    min_date = dates.min().normalize()
    max_date = dates.max().normalize()
    full_week = (weeks >= min_date) & (weeks + pd.Timedelta(days=6) <= max_date)
    frame = frame.loc[full_week]
    weeks = weeks.loc[full_week]
  return frame.assign(
      **{api.LOCATION: frame[api.LOCATION].astype(str), 'week': weeks}
  ).pivot_table(
      index=api.LOCATION,
      columns='week',
      values=api.CONVERSIONS,
      aggfunc='sum',
      fill_value=0.0,
  )


def _week_labels(dates: pd.Series, *, weekly: bool) -> pd.Series:
  """Week of each date: the date itself in weekly data, else its Monday."""
  if weekly:
    return dates
  return dates.dt.to_period('W-SUN').dt.start_time


def marked_weeks(
    design: api.Design, quality: PretestQuality
) -> frozenset[pd.Timestamp]:
  """Weeks with a date that the pretest totals chart marks.

  Args:
    design: The design; its time granularity tells how dates map to weeks.
    quality: Findings of `pretest_quality` for the same design.

  Returns:
    Weeks, labelled as in `weekly_geo_conversions`, with a date that the data
    quality checks flagged or that the design constraints exclude.
  """
  dates = pd.Series(
      pd.to_datetime([*quality.flagged_dates, *quality.user_excluded_dates]),
      dtype='datetime64[ns]',
  )
  return frozenset(_week_labels(dates, weekly=is_weekly_design(design)))


def geo_week_anomalies(
    conversions: pd.DataFrame, marked: Collection[pd.Timestamp] = ()
) -> pd.DataFrame:
  """Robust z-scores of each geo-week against what its geo and week predict.

  The expected conversions of a geo-week come from a median-ratio baseline
  across active geos (those with positive median weekly conversions): each
  week's factor is the median across active geos of `value / geo_median`, and
  each geo's level is the median of `value / week_factor` over weeks with a
  positive factor. Each geo's residuals are centred on their median and scaled
  by 1.4826 times their median absolute deviation (MAD). A geo whose MAD is 0
  scores 0 in every week, even in a week that deviates: more than half of its
  weeks have the same residual, which noisy data rarely does.

  Marked weeks keep their expected conversions but are left out of each geo's
  median and MAD and score 0. Their dates are already flagged or excluded, and
  a spike that every geo shares there would otherwise flag most geos: residuals
  scale with the week when noise grows with the level.

  Args:
    conversions: Conversions per geo and week, from `weekly_geo_conversions`.
    marked: Weeks to leave unscored, from `marked_weeks`.

  Returns:
    A frame with `location`, `week`, `conversions`, `expected`, `z` and
    `marked` columns, one row per geo-week.
  """
  values = conversions.to_numpy(dtype=float)
  n_geos, n_weeks = values.shape
  is_marked = np.asarray(conversions.columns.isin(list(marked)), dtype=bool)
  scored = ~is_marked
  expected = np.zeros_like(values)
  z = np.zeros_like(values)
  if n_geos > 0 and n_weeks > 0:
    geo_medians = np.median(values, axis=1)
    active = geo_medians > 0
    if np.any(active):
      week_factors = np.median(
          values[active] / geo_medians[active, None], axis=0
      )
      positive_weeks = week_factors > 0
      if np.any(positive_weeks):
        geo_levels = np.median(
            values[:, positive_weeks] / week_factors[positive_weeks],
            axis=1,
            keepdims=True,
        )
        expected = geo_levels * week_factors[None, :]
  if n_geos > 0 and np.any(scored):
    residuals = values - expected
    centred = residuals - np.median(
        residuals[:, scored], axis=1, keepdims=True
    )
    scale = _MAD_TO_STD * np.median(
        np.abs(centred[:, scored]), axis=1, keepdims=True
    )
    # Deviations at floating-point noise level count as none.
    min_scale = _REL_TOL * np.maximum(values.mean(axis=1, keepdims=True), 1.0)
    np.divide(centred, scale, out=z, where=(scale > min_scale) & scored)
  return pd.DataFrame({
      api.LOCATION: np.repeat(conversions.index.to_numpy(), n_weeks),
      'week': np.tile(conversions.columns.to_numpy(), n_geos),
      api.CONVERSIONS: values.ravel(),
      'expected': expected.ravel(),
      'z': z.ravel(),
      'marked': np.tile(is_marked, n_geos),
  })


def zero_week_geos(conversions: pd.DataFrame) -> tuple[str, ...]:
  """Geos with a week without any conversion, the most such weeks first.

  Args:
    conversions: Conversions per geo and week, from `weekly_geo_conversions`.

  Returns:
    The geos; ties are in location order.
  """
  zero_weeks = (conversions <= 0).sum(axis=1)
  gaps = zero_weeks[zero_weeks > 0]
  return tuple(sorted(gaps.index, key=lambda geo: (-gaps[geo], geo)))


def unusual_week_geos(anomalies: pd.DataFrame) -> tuple[str, ...]:
  """Geos with a strongly unusual week (|z| > 3), the most such weeks first.

  Args:
    anomalies: Geo-week frame from `geo_week_anomalies`.

  Returns:
    The geos; ties are in location order.
  """
  is_unusual = anomalies['z'].abs() > STRONG_Z
  counts = anomalies.loc[is_unusual, api.LOCATION].value_counts()
  return tuple(sorted(counts.index, key=lambda geo: (-counts[geo], geo)))


def heatmap_geos(
    anomalies: pd.DataFrame, max_geos: int = _MAX_HEATMAP_GEOS
) -> tuple[str, ...]:
  """Geos shown in the heatmaps: the largest geos, then the problem geos.

  Problem geos have a week without any conversion or a strongly unusual week
  (|z| > 3). They fill at most half of the rows unless too few other geos are
  left, and the largest other geos fill the remaining rows for reference.
  Active problem geos (positive total conversions) come ahead of all-zero
  geos so already-flagged zero geos don't crowd out partial gaps or spikes;
  within each group, problem geos are ordered by their number of zero weeks,
  then of unusual weeks, then by total conversions, and other geos by total
  conversions. Larger numbers come first, and ties are in location order.

  Args:
    anomalies: Geo-week frame from `geo_week_anomalies`.
    max_geos: Largest number of geos to show.

  Returns:
    The geos in display order.

  Raises:
    ValueError: If `max_geos` is negative.
  """
  if max_geos < 0:
    raise ValueError(f'max_geos must be at least 0, got {max_geos}.')
  by_geo = (
      anomalies.assign(
          zero_weeks=anomalies[api.CONVERSIONS] <= 0,
          unusual_weeks=anomalies['z'].abs() > STRONG_Z,
      )
      .groupby(api.LOCATION)[[api.CONVERSIONS, 'zero_weeks', 'unusual_weeks']]
      .sum()
      .reset_index()
  )
  is_problem = (by_geo['zero_weeks'] > 0) | (by_geo['unusual_weeks'] > 0)
  problem = (
      by_geo[is_problem]
      .assign(has_conversions=lambda df: df[api.CONVERSIONS] > 0)
      .sort_values(
          [
              'has_conversions',
              'zero_weeks',
              'unusual_weeks',
              api.CONVERSIONS,
              api.LOCATION,
          ],
          ascending=[False, False, False, False, True],
      )
  )
  others = by_geo[~is_problem].sort_values(
      [api.CONVERSIONS, api.LOCATION], ascending=[False, True]
  )
  n_problem = min(len(problem), max(max_geos // 2, max_geos - len(others)))
  return (
      *others[api.LOCATION].iloc[: max_geos - n_problem],
      *problem[api.LOCATION].iloc[:n_problem],
  )


def _geo_strata(design: api.Design) -> Mapping[str, int]:
  """Returns the 1-based stratum of each geo in stratified sampling.

  `run_design` orders `geo_stratum_labels` by location over the geos it places
  into control or treatment.

  Args:
    design: The design.

  Returns:
    `{location: stratum}`, or an empty mapping if the design has no strata or
    its labels don't match its assigned geos.
  """
  if design.geo_stratum_labels is None:
    return {}
  assigned = {str(geo) for geo in design.control_geos}
  for cell in design.designs.values():
    assigned.update(str(geo) for geo in cell.treatment_geos)
  geos = sorted(assigned)
  labels = np.asarray(design.geo_stratum_labels).ravel()
  if len(labels) != len(geos):
    return {}
  return types.MappingProxyType(
      {geo: int(label) + 1 for geo, label in zip(geos, labels, strict=True)}
  )


def geo_quality_frame(
    design: api.Design,
    quality: PretestQuality,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
  """Per-geo pretest statistics and data status, for the usable-data map.

  Statistics leave out the dates that the design excluded, so a geo whose
  rows all fall on those dates has a mean of 0, like its status says.

  Args:
    design: The design.
    quality: Findings of `pretest_quality` for the same design and data.
    data: Optional data override; defaults to `design.data`.

  Returns:
    One row per geo of `quality.geos` with `location`, `status` (a
    `GeoStatus`), `mean_conversions` (per date), `cv` (coefficient of
    variation of the per-date conversions, NaN if the mean is 0 or fewer than
    2 dates are kept) and `stratum` (None if unknown) columns.

  Raises:
    ValueError: If there is no pretest data.
  """
  frame = _filter_excluded_dates(
      _pretest_source(design, data), design.excluded_dates
  )
  per_date = (
      frame.assign(**{
          api.DATE: pd.to_datetime(frame[api.DATE]),
          api.LOCATION: frame[api.LOCATION].astype(str),
      })
      .pivot_table(
          index=api.DATE,
          columns=api.LOCATION,
          values=api.CONVERSIONS,
          aggfunc='sum',
          fill_value=0.0,
      )
      .reindex(columns=list(quality.geos), fill_value=0.0)
  )
  # No rows are left when the design excluded every pretest date.
  mean = per_date.mean().fillna(0.0)
  strata = _geo_strata(design)
  return pd.DataFrame({
      api.LOCATION: list(quality.geos),
      'status': [quality.geo_status(geo) for geo in quality.geos],
      'mean_conversions': mean.to_numpy(),
      'cv': (per_date.std() / mean.where(mean > 0)).to_numpy(),
      'stratum': pd.Series(
          [strata.get(geo) for geo in quality.geos], dtype=object
      ),
  })


def _target_cpic_or_none(value: Any) -> float | None:
  """Returns `value` as a float if it is a usable target iCPA, else `None`."""
  if isinstance(value, bool) or not isinstance(value, numbers.Real):
    return None
  numeric = float(value)
  # Also rejects subnormals, whose reciprocal (the target iCPD) overflows.
  if 0 < numeric < math.inf and math.isfinite(1.0 / numeric):
    return numeric
  return None


def validate_target_cpic(value: Any) -> float:
  """Returns `value` as a float, raising if it is not a usable target iCPA."""
  numeric = _target_cpic_or_none(value)
  if numeric is None:
    raise ValueError(f'target_cpic must be finite and positive, got {value!r}.')
  return numeric


def window_frame(
    frame: pd.DataFrame | None, window: AnalysisWindow
) -> pd.DataFrame | None:
  """Returns the rows of a date-indexed `frame` inside the analysis window.

  Args:
    frame: Time series indexed by date, such as `cumulative_lift`.
    window: Analysis date window.

  Returns:
    The rows in `[window.start, window.end]` sorted by a `DatetimeIndex`, or
    `None` when `frame` is missing or has no rows there.
  """
  if frame is None or frame.empty:
    return None
  sliced = frame.copy(deep=False)
  if not isinstance(sliced.index, pd.DatetimeIndex):
    sliced.index = pd.to_datetime(sliced.index)
  sliced = sliced.sort_index()
  sliced = sliced[(sliced.index >= window.start) & (sliced.index <= window.end)]
  return None if sliced.empty else sliced


def cell_target_cpic(
    design: api.Design,
    cell: str,
    target_cpic: float | Mapping[str, float] | None = None,
) -> float | None:
  """Returns the target CpIC for `cell`, if set.

  An explicit `target_cpic` wins: a scalar applies to `cell`, and a mapping
  looks up `cell` directly (returning `None` if absent, so `{}` hides design
  defaults). Otherwise holdback cells fall back to
  `design.design_config.cost_per_incremental_conversion`; go-dark and heavy-up
  cells, and unset or non-positive config values, return `None`.

  Args:
    design: Experiment design holding per-cell definitions and config.
    cell: Cell name in `design.designs`.
    target_cpic: Optional scalar or per-cell target CpIC override.

  Returns:
    A finite positive target CpIC for `cell`, or `None` when unset.

  Raises:
    ValueError: If `cell` is unknown, `target_cpic` has unknown cell keys, or
      any explicit `target_cpic` value is not finite and positive.
  """
  if cell not in design.designs:
    raise ValueError(f'Unknown cell {cell!r}.')
  if isinstance(target_cpic, Mapping):
    unknown = sorted(set(target_cpic) - set(design.designs))
    if unknown:
      raise ValueError(f'Unknown cell(s) in target_cpic: {unknown}.')
    targets = {
        key: validate_target_cpic(value)
        for key, value in target_cpic.items()
        if value is not None
    }
    return targets.get(cell)
  if target_cpic is not None:
    return validate_target_cpic(target_cpic)
  config = design.design_config
  if (
      config is None
      or experiment_types(design).get(cell) != api.ExperimentType.HOLDBACK
  ):
    return None
  raw_cpic = config.cost_per_incremental_conversion
  return _target_cpic_or_none(
      raw_cpic.get(cell) if isinstance(raw_cpic, Mapping) else raw_cpic
  )


@dataclasses.dataclass(frozen=True)
class CumulativeLiftSummary:
  """End-of-window summary of the cumulative lift trajectory.

  Attributes:
    final_date: Last analysed date in the window.
    final_lift: Cumulative incremental KPI at `final_date`.
    direction: Conclusive sign of the final confidence band (`1` when
      `lower_bound > 0`, `-1` when `upper_bound < 0`, `0` when the band includes
      zero, or `None` when either bound is missing).
    conclusive_since: Earliest date of the uninterrupted trailing run through
      `final_date` where the band stayed strictly on the `direction` side of
      zero, or `None` when `direction` is `0` or `None`.
  """

  final_date: pd.Timestamp
  final_lift: float
  direction: int | None = None
  conclusive_since: pd.Timestamp | None = None


def cumulative_lift_summary(
    metrics: api.AnalysisMetrics, window: AnalysisWindow
) -> CumulativeLiftSummary | None:
  """Summarizes cumulative lift conclusiveness at the end of the window.

  Missing (`NaN`) bounds mean the CI is unavailable; one-sided tests report
  `-inf` / `inf` on the open side instead, so those still count.

  Args:
    metrics: Per-cell analysis metrics holding `cumulative_lift`.
    window: Analysis date window.

  Returns:
    A `CumulativeLiftSummary`, or `None` when `cumulative_lift` has no rows
    inside `[window.start, window.end]` or its last row there has a
    non-finite `lift` (matching `effect_split`).
  """
  sliced = window_frame(metrics.cumulative_lift, window)
  if sliced is None:
    return None
  lift = sliced['lift'].astype(float)
  lower = sliced['lower_bound'].astype(float)
  upper = sliced['upper_bound'].astype(float)
  final_lift = float(lift.iloc[-1])
  if not math.isfinite(final_lift):
    return None

  if pd.isna(lower.iloc[-1]) or pd.isna(upper.iloc[-1]):
    direction = None
  elif lower.iloc[-1] > 0:
    direction = 1
  elif upper.iloc[-1] < 0:
    direction = -1
  else:
    direction = 0

  conclusive_since = None
  if direction in (1, -1):
    bound = lower if direction == 1 else upper
    clear = (
        (lift.abs() < math.inf)
        & lower.notna()
        & upper.notna()
        & (direction * bound > 0)
    ).tolist()
    start = len(clear) - 1
    while start > 0 and clear[start - 1]:
      start -= 1
    conclusive_since = pd.Timestamp(sliced.index[start])

  return CumulativeLiftSummary(
      final_date=pd.Timestamp(sliced.index[-1]),
      final_lift=final_lift,
      direction=direction,
      conclusive_since=conclusive_since,
  )


@dataclasses.dataclass(frozen=True)
class CumulativeEfficiencySummary:
  """End-of-window summary of the cumulative iCPD trajectory.

  Attributes:
    final_icpd: Cumulative incremental KPI per unit spend at the end of the
      analysis window.
    target_icpd: Target efficiency (`1 / target_cpic`) on the iCPD scale, if
      `target_cpic` is set.
    meets_target: Whether `final_icpd >= target_icpd` (within float tolerance),
      or `None` when `target_icpd` is unset.
    includes_zero: Whether the confidence band includes zero at the end of the
      window, so no efficiency is confirmed. `False` when a final bound is
      missing.
  """

  final_icpd: float
  target_icpd: float | None = None
  meets_target: bool | None = None
  includes_zero: bool = False


def cumulative_efficiency_summary(
    metrics: api.AnalysisMetrics,
    window: AnalysisWindow,
    *,
    target_cpic: float | None = None,
) -> CumulativeEfficiencySummary | None:
  """Summarizes cumulative iCPD at the end of the window.

  Args:
    metrics: Per-cell analysis metrics holding optional `cumulative_icpd`.
    window: Analysis date window.
    target_cpic: Optional finite positive target CpIC
      against which `final_icpd` is evaluated.

  Returns:
    A `CumulativeEfficiencySummary`, or `None` when `cumulative_icpd` has no
    rows inside `[window.start, window.end]` or its last row there is
    non-finite (e.g. cumulative spend fell to zero), so a stale earlier value
    is never reported as the result.

  Raises:
    ValueError: If `target_cpic` is provided and not finite and positive.
  """
  target_icpd = (
      None if target_cpic is None else 1.0 / validate_target_cpic(target_cpic)
  )
  sliced = window_frame(metrics.cumulative_icpd, window)
  if sliced is None:
    return None
  final_icpd = float(sliced['icpd'].iloc[-1])
  if not math.isfinite(final_icpd):
    return None
  meets_target = (
      None
      if target_icpd is None
      else final_icpd >= target_icpd * (1.0 - _GOAL_REL_TOL)
  )
  lower = float(sliced['lower_bound'].astype(float).iloc[-1])
  upper = float(sliced['upper_bound'].astype(float).iloc[-1])
  return CumulativeEfficiencySummary(
      final_icpd=final_icpd,
      target_icpd=target_icpd,
      meets_target=meets_target,
      # A NaN bound compares False, so a missing band never includes zero.
      includes_zero=lower <= 0.0 <= upper,
  )


def analysis_pretest_data(
    result: api.AnalysisResult,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
  """Returns pretest conversion rows honoring washout and exclusions."""
  config = result.analysis_config
  design = config.design
  source: pd.DataFrame | None = None
  from_design_data = False
  for candidate, is_design_data in ((data, False), (design.data, True)):
    if candidate is not None:
      lowered = _lower_columns(candidate)
      if {api.LOCATION, api.CONVERSIONS}.issubset(lowered.columns):
        source = lowered
        from_design_data = is_design_data
        break
  if source is None:
    return None
  if api.DATE in source.columns:
    dates = pd.to_datetime(source[api.DATE], errors='coerce')
    if not pd.isna(config.pretest_end_date):
      keep = dates <= pd.Timestamp(config.pretest_end_date)
    else:
      keep = dates < pd.Timestamp(config.analysis_start_date)
    raw_excluded = (
        (*result.excluded_dates, *config.excluded_dates, *design.excluded_dates)
        if from_design_data
        else (*result.excluded_dates, *config.excluded_dates)
    )
    excluded = [d for d in raw_excluded if not pd.isna(d)]
    if excluded:
      keep &= ~dates.isin(pd.to_datetime(excluded))
    source = source[keep]
  return source


def _normalized_dates(dates: Iterable[Any]) -> tuple[datetime.date, ...]:
  """Returns sorted unique `datetime.date` values, skipping `NaT`."""
  parsed = (pd.Timestamp(d) for d in dates if not pd.isna(d))
  return tuple(sorted({ts.date() for ts in parsed if not pd.isna(ts)}))


@dataclasses.dataclass(frozen=True)
class AnalysisExclusions:
  """Geos and dates excluded or flagged in an `AnalysisResult`."""

  excluded_geos: tuple[str, ...] = ()
  excluded_dates: tuple[datetime.date, ...] = ()
  outlier_dates: tuple[datetime.date, ...] = ()
  outlier_dates_excluded: bool = False


def analysis_exclusions(result: api.AnalysisResult) -> AnalysisExclusions:
  """Returns deduplicated sorted excluded geos, dates, and outlier dates."""
  design = result.analysis_config.design
  excluded_geos = tuple(
      sorted(
          {str(geo) for geo in design.excluded_geos}
          | {str(geo) for geo in result.excluded_geos}
      )
  )
  excluded_dates = _normalized_dates(
      (*result.excluded_dates, *result.analysis_config.excluded_dates)
  )
  quality_result = result.quality_check_result
  outlier_dates = _normalized_dates(
      quality_result.outlier_dates if quality_result is not None else ()
  )
  outlier_dates_excluded = bool(
      quality_result is not None
      and quality_result.quality_check_config.exclude_outlier_dates
  )
  return AnalysisExclusions(
      excluded_geos=excluded_geos,
      excluded_dates=excluded_dates,
      outlier_dates=outlier_dates,
      outlier_dates_excluded=outlier_dates_excluded,
  )


GEO_CSV_COLUMNS = ('location', 'geo_name', 'group', 'stratum')
_EXCLUDED_LABEL = 'Excluded'
_RESERVED_TARGETING_COLUMNS = frozenset({api.LOCATION, 'group', 'geo_name'})


@dataclasses.dataclass(frozen=True)
class GeoRosterGroup:
  """One group row in a candidate's geo roster table."""

  label: str
  locations: tuple[str, ...]
  share: float | None


def _ordered_design_groups(
    design: api.Design,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
  """Returns `(group_label, sorted_locations)` in canonical display order."""
  groups: list[tuple[str, tuple[str, ...]]] = [
      (
          label,
          tuple(sorted({str(g) for g in design.designs[cell].treatment_geos})),
      )
      for cell, label in group_labels(design).items()
  ]
  groups.append((
      _CONTROL_LABEL,
      tuple(sorted({str(g) for g in design.control_geos})),
  ))
  if design.excluded_geos:
    groups.append((
        _EXCLUDED_LABEL,
        tuple(sorted({str(g) for g in design.excluded_geos})),
    ))
  return tuple(groups)


def geo_roster(
    design: api.Design,
    data: pd.DataFrame | None = None,
) -> tuple[GeoRosterGroup, ...]:
  """Computes per-group ID-sorted geo lists and pretest conversion shares."""
  source = data if data is not None else design.data
  totals = conversion_totals_by_geo(source, design.excluded_dates)
  groups = _ordered_design_groups(design)
  all_design_geos: set[str] = set()
  for _, locs in groups:
    all_design_geos.update(locs)
  total_conversions = math.fsum(
      totals.get(geo, 0.0) for geo in all_design_geos
  )
  return tuple(
      GeoRosterGroup(
          label=label,
          locations=locs,
          share=conversion_share(
              math.fsum(totals.get(loc, 0.0) for loc in locs),
              total_conversions,
          ),
      )
      for label, locs in groups
  )


def geo_csv_rows(
    design: api.Design,
    geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
) -> tuple[dict[str, str], ...]:
  """Builds per-geo export rows matching `GEO_CSV_COLUMNS`."""
  names = normalize_geo_metadata(geo_metadata)
  strata = _geo_strata(design)
  rows: list[dict[str, str]] = []
  for label, locs in _ordered_design_groups(design):
    short_group = report_text.short_label(label)
    ordered = sorted(locs, key=lambda loc: (names.get(loc, loc), loc))
    for loc in ordered:
      if loc in strata:
        stratum = f'Stratum {strata[loc]}'
      elif label == _EXCLUDED_LABEL and strata:
        stratum = _EXCLUDED_LABEL
      else:
        stratum = ''
      rows.append({
          'location': loc,
          'geo_name': names.get(loc, loc),
          'group': short_group,
          'stratum': stratum,
      })
  return tuple(rows)


def _format_location(value: Any) -> str:
  """Converts a non-null location value to a stripped string ID."""
  if isinstance(value, (float, np.floating)) and value.is_integer():  # pyrefly: ignore[missing-attribute]
    return str(int(value))
  return str(value).strip()


def _normalize_targeting_frame(targeting_map: pd.DataFrame) -> pd.DataFrame:
  """Validates and normalizes a non-None `targeting_map` DataFrame."""
  if not isinstance(targeting_map, pd.DataFrame):
    raise TypeError(
        'targeting_map must be a DataFrame or None, got'
        f' {type(targeting_map).__name__}.'
    )
  str_cols = [str(col) for col in targeting_map.columns]
  if len(set(str_cols)) != len(str_cols):
    raise ValueError('targeting_map contains duplicate column names.')
  if api.LOCATION not in str_cols:
    raise ValueError(f'targeting_map must contain a {api.LOCATION!r} column.')
  extra_cols = [
      col for col in str_cols if col not in _RESERVED_TARGETING_COLUMNS
  ]
  if not extra_cols:
    raise ValueError(
        'targeting_map must contain at least one target column besides'
        f" {api.LOCATION!r}, 'group', and 'geo_name'."
    )
  renamed = targeting_map.copy()
  renamed.columns = str_cols
  raw_locs = renamed[api.LOCATION]
  valid = raw_locs.notna()
  cleaned = renamed.loc[valid, [api.LOCATION, *extra_cols]].copy()
  cleaned[api.LOCATION] = (
      cleaned[api.LOCATION].astype(object).map(_format_location)
  )
  return cleaned.loc[cleaned[api.LOCATION].ne('')].reset_index(drop=True)


@dataclasses.dataclass(frozen=True)
class TargetingIndex:
  """Pre-grouped targeting rows keyed by location for repeated CSV exports."""

  columns: tuple[str, ...]
  records: Mapping[str, tuple[Mapping[str, Any], ...]]


def _index_targeting_frame(targeting_map: pd.DataFrame) -> TargetingIndex:
  """Normalizes and groups a non-None `targeting_map` DataFrame."""
  normalized = _normalize_targeting_frame(targeting_map)
  extra_cols = tuple(col for col in normalized.columns if col != api.LOCATION)
  columns = ('group', 'location', 'geo_name', *extra_cols)
  grouped: dict[str, tuple[Mapping[str, Any], ...]] = {}
  for loc, sub in normalized.groupby(api.LOCATION, sort=False, observed=True):
    grouped[str(loc)] = tuple(
        types.MappingProxyType({
            col: '' if pd.isna(val) else val
            for col, val in zip(extra_cols, row)
        })
        for row in sub[list(extra_cols)].itertuples(index=False, name=None)
    )
  return TargetingIndex(
      columns=columns, records=types.MappingProxyType(grouped)
  )


def index_targeting_map(
    targeting_map: pd.DataFrame | None,
) -> TargetingIndex | None:
  """Validates and groups a `location`-keyed targeting map for CSV joins.

  Args:
    targeting_map: Optional DataFrame with a `location` column plus at least one
      ad-platform target column (for example `postal_code`).

  Returns:
    A `TargetingIndex` keyed by stripped string `location`, or `None` when
    `targeting_map` is `None`.

  Raises:
    TypeError: If `targeting_map` is neither a DataFrame nor `None`.
    ValueError: If columns are duplicated, `location` is missing, or no target
      column remains besides `location`, `group`, and `geo_name`.
  """
  if targeting_map is None:
    return None
  return _index_targeting_frame(targeting_map)


def targeting_csv_rows(
    design: api.Design,
    targeting_map: pd.DataFrame | TargetingIndex,
    geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
  """Joins a design's geo assignments onto `targeting_map` for CSV export.

  Includes treatment, control, and any excluded geos (with `group='Excluded'`).

  Args:
    design: Experiment design providing group assignments.
    targeting_map: DataFrame (or pre-built `TargetingIndex`) with `location`
      plus one or more target columns.
    geo_metadata: Optional `{location: geo_name}` mapping or DataFrame.

  Returns:
    `(columns, rows)` where `columns` starts with
    `('group', 'location', 'geo_name')` followed by the target columns, and
    `rows` is ordered by group and display name.
  """
  if isinstance(targeting_map, TargetingIndex):
    index = targeting_map
  elif isinstance(targeting_map, pd.DataFrame):
    index = _index_targeting_frame(targeting_map)
  else:
    raise TypeError(
        'targeting_map must be a DataFrame or TargetingIndex, got'
        f' {type(targeting_map).__name__}.'
    )

  names = normalize_geo_metadata(geo_metadata)
  rows: list[dict[str, Any]] = []
  for label, locs in _ordered_design_groups(design):
    short_group = report_text.short_label(label)
    ordered = sorted(locs, key=lambda loc: (names.get(loc, loc), loc))
    for loc in ordered:
      matches = index.records.get(loc)
      if not matches:
        continue
      geo_name = names.get(loc, loc)
      for target_fields in matches:
        rows.append({
            'group': short_group,
            'location': loc,
            'geo_name': geo_name,
            **target_fields,
        })
  return index.columns, tuple(rows)


# --------------------------------------------------------------------------
# Executive summary readouts.
# --------------------------------------------------------------------------


class Verdict(enum.Enum):
  """Plain-language verdict of an analysis readout."""

  YES = 'YES'
  NO = 'NO'
  TOO_EARLY = 'TOO EARLY'
  NEEDS_REVIEW = 'NEEDS REVIEW'


def _in_interval(point: float, low: float, high: float) -> bool:
  """Whether `low <= point <= high`, within a relative float tolerance."""
  tolerance = 1e-6 * abs(point)
  return low - tolerance <= point <= high + tolerance


def _estimate_consistent(estimate: api.Estimate) -> bool:
  """Whether the point estimate is finite and inside its CI."""
  point, p_value = estimate.point_estimate, estimate.p_value
  low, high = estimate.lower_bound, estimate.upper_bound
  if point is None or p_value is None or math.isnan(low) or math.isnan(high):
    return False
  if not math.isfinite(point + p_value):
    return False
  if not _in_interval(point, low, high):
    return False
  # A CI that excludes zero must agree with the sign of the point estimate.
  return not ((low > 0 and point <= 0) or (high < 0 and point >= 0))


def _effect(estimate: api.Estimate, alpha: float) -> report_text.Effect:
  """What a lift estimate, its CI and its p-value show."""
  if not _estimate_consistent(estimate):
    return report_text.Effect.OUTSIDE_CI
  if estimate.lower_bound <= 0 <= estimate.upper_bound:
    return report_text.Effect.INCONCLUSIVE
  if estimate.p_value >= alpha:
    return report_text.Effect.MIXED
  if estimate.point_estimate > 0:
    return report_text.Effect.LIFT
  return report_text.Effect.DECREASE


def icpd_usable(icpd: api.Estimate | None) -> TypeGuard[api.Estimate]:
  """Whether an iCPD is finite, nonzero and inside its interval.

  A bound may be infinite (one-sided tests), but not NaN.

  Args:
    icpd: The iCPD estimate, if any.

  Returns:
    Whether the iCPD can be shown.
  """
  # TBR divides by the incremental spend; when that is about zero, the
  # interval comes out flipped across zero and the iCPD is not estimable.
  if icpd is None:
    return False
  point, low, high = icpd.point_estimate, icpd.lower_bound, icpd.upper_bound
  if not point or not math.isfinite(point):
    return False
  if math.isnan(low) or math.isnan(high):
    return False
  lo, hi = sorted((low, high))
  return _in_interval(point, lo, hi) and not (low > high and lo < 0 < hi)


def _efficiency(
    metrics: api.AnalysisMetrics,
) -> tuple[float, float, float] | None:
  """iCPD as (point, lower, upper).

  Args:
    metrics: Analysis metrics of one cell.

  Returns:
    The estimate and its CI bounds, or None if the iCPD is not usable.
  """
  icpd = metrics.icpd
  if not icpd_usable(icpd):
    return None
  lower, upper = sorted((icpd.lower_bound, icpd.upper_bound))
  return icpd.point_estimate, lower, upper


@dataclasses.dataclass(frozen=True)
class CellReadout:
  """Numbers and decisions the analysis report shows for one cell.

  Attributes:
    cell: Cell name.
    label: Short cell label, e.g. 'Treatment 1'.
    metrics: Analysis metrics of the cell.
    verdict: Verdict of the cell.
    effect: What the lift estimate and its CI show.
    efficiency: iCPD point and CI bounds, or None if not estimable.
    spend: Incremental spend implied by lift / iCPD, if estimable.
    split: Effect during the test vs. the cooldown; None without a cooldown.
    check: Spend execution check of the cell.
    observed_total: Observed treatment total over the analysis window.
    counterfactual_total: Counterfactual treatment total over the window.
  """

  cell: str
  label: str
  metrics: api.AnalysisMetrics
  verdict: Verdict
  effect: report_text.Effect
  efficiency: tuple[float, float, float] | None
  spend: float | None
  split: EffectSplit | None
  check: ExecutionCheck
  observed_total: float
  counterfactual_total: float

  @property
  def significant(self) -> bool:
    """Whether the effect is a significant lift."""
    return self.effect is report_text.Effect.LIFT

  @property
  def efficiency_value(self) -> float | None:
    """iCPD point, or None when it is not meaningful."""
    if self.efficiency is None or not self.significant:
      return None
    point = self.efficiency[0]
    # icpd_usable() already rejects non-finite iCPDs.
    return point if point > 0 else None


def cell_readouts(
    result: api.AnalysisResult,
    data: pd.DataFrame | None = None,
    names: Mapping[str, str] | None = None,
) -> list[CellReadout]:
  """Returns the readout of each cell, in cell order (`data` adds checks)."""
  window = analysis_window(result)
  # The exact alpha: 1 - confidence_level() carries float error.
  alpha = _alpha(result)
  checks = {c.cell: c for c in execution_checks(result, data, names)}
  readouts = []
  for cell in sorted(result.results, key=util.cell_id_from_cell_name):
    metrics = result.results[cell]
    check = checks[cell]
    totals = window_totals(metrics, window)
    lift = metrics.lift
    effect = _effect(lift, alpha)
    # Spend anomalies do not change the verdict; the report flags them next
    # to it. A significant decrease or an estimate outside its CI needs a
    # review (the v3 NEEDS REVIEW verdict).
    if not window.complete:
      verdict = Verdict.TOO_EARLY
    elif effect is report_text.Effect.LIFT:
      verdict = Verdict.YES
    elif effect in report_text.REVIEW_EFFECTS:
      verdict = Verdict.NEEDS_REVIEW
    else:
      verdict = Verdict.NO
    # The incremental spend implied by lift / iCPD.
    icpd, spend = metrics.icpd, None
    if icpd_usable(icpd):
      spend = float(lift.point_estimate / icpd.point_estimate)
      spend = spend if math.isfinite(spend) else None
    readouts.append(
        CellReadout(
            cell=cell,
            label=check.label,
            metrics=metrics,
            verdict=verdict,
            effect=effect,
            efficiency=_efficiency(metrics),
            spend=spend,
            split=effect_split(metrics, window),
            check=check,
            observed_total=totals.observed if totals else math.nan,
            counterfactual_total=(
                totals.counterfactual if totals else math.nan
            ),
        )
    )
  return readouts
