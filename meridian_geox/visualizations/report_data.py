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

Design reports read the `DesignSet` and `Design` objects that `run_design`
produces; analysis reports read the `AnalysisResult` that `analyze` produces.
No model is re-run and no chart is drawn.
"""

from collections.abc import Collection, Mapping, Sequence
import dataclasses
import enum
import math
import re
import types
from typing import Any

from meridian_geox import api
from meridian_geox import util
from meridian_geox.visualizations import report_text
import pandas as pd

# Relative tolerance of the goal checks, so float noise never misses a goal.
_GOAL_REL_TOL = 1e-9
_MULTICELL_SPEND = re.compile(api.MULTICELL_SPEND_REGEX)
# Go-dark treatment geos may keep at most this share of their pretest spend.
GO_DARK_MAX_SPEND_SHARE = 0.1
# Relative tolerance when comparing observed vs. planned spend changes.
PLAN_TOLERANCE = 0.25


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
  cpic_by_cell = config.cost_per_incremental_conversion
  if isinstance(cpic_by_cell, (int, float)):
    cpic_by_cell = {c: cpic_by_cell for c in holdback}
  constraints = _cell_budgets(design)
  budgets = {
      c: float(b)
      for c in holdback
      if c in constraints and 0 < (b := constraints[c].budget or 0) < math.inf
  }
  cpics = [
      float(x) for c in holdback if 0 < (x := cpic_by_cell.get(c, 0)) < math.inf
  ]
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
    if uses_cell_budgets and cell.budget_goal is not None:
      return cell.budget_goal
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


def geo_split(design: api.Design, data: pd.DataFrame | None = None) -> GeoSplit:
  """Computes group geo counts and conversion shares for a design."""
  source = data if data is not None else design.data
  totals: dict[str, float] = {}
  if (
      source is not None
      and api.LOCATION in source.columns
      and api.CONVERSIONS in source.columns
  ):
    frame = _filter_excluded_dates(source, design.excluded_dates)
    grouped = frame.groupby(frame[api.LOCATION].astype(str))[
        api.CONVERSIONS
    ].sum()
    totals = {
        str(location): float(conversions)
        for location, conversions in grouped.items()
    }

  treatment_geos: set[str] = set()
  cell_counts: list[tuple[str, int]] = []
  cell_conversions: dict[str, float] = {}
  for cell, label in group_labels(design).items():
    geos = {str(geo) for geo in design.designs[cell].treatment_geos}
    treatment_geos.update(geos)
    cell_counts.append((label, len(geos)))
    cell_conversions[label] = sum(totals.get(geo, 0.0) for geo in geos)

  control_geos = {str(geo) for geo in design.control_geos}
  excluded_geos = {str(geo) for geo in design.excluded_geos}
  all_design_geos = treatment_geos | control_geos | excluded_geos
  total_conversions = sum(totals.get(geo, 0.0) for geo in all_design_geos)
  denominator = total_conversions if total_conversions > 0 else None
  return GeoSplit(
      n_treatment=len(treatment_geos),
      n_control=len(control_geos),
      n_excluded=len(excluded_geos),
      treatment_share=(
          sum(totals.get(geo, 0.0) for geo in treatment_geos) / denominator
          if denominator is not None
          else None
      ),
      cell_counts=tuple(cell_counts),
      cell_shares=types.MappingProxyType({
          label: conversions / denominator if denominator is not None else None
          for label, conversions in cell_conversions.items()
      }),
  )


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
  source = data if data is not None else design.data
  if (
      not design.designs
      or design.design_config is None
      or source is None
      or api.LOCATION not in source.columns
      or api.DATE not in source.columns
  ):
    return None

  target_cells = (
      [cell]
      if cell is not None
      else sorted(design.designs, key=util.cell_id_from_cell_name)
  )
  spend_cols_by_cell = spend_columns(source, list(design.designs))
  granularity_spec = api.GRANULARITY_SPECS[
      design.design_config.time_granularity
  ]
  n_periods = granularity_spec.to_periods(
      design.design_config.experiment_duration
  )
  frame = _filter_excluded_dates(source, design.excluded_dates)
  locations = frame[api.LOCATION].astype(str)

  total_bau = 0.0
  for target_cell in target_cells:
    spend_column = spend_cols_by_cell.get(target_cell)
    if spend_column is None:
      return None
    geos = {str(geo) for geo in design.designs[target_cell].treatment_geos}
    by_period = (
        frame[locations.isin(geos)]
        .groupby(api.DATE)[spend_column]
        .sum()
        .sort_index()
    )
    if by_period.empty:
      return None
    total_bau += float(
        by_period.iloc[-n_periods:].sum()
        if len(by_period) >= n_periods
        else by_period.mean() * n_periods
    )
  return total_bau


# --------------------------------------------------------------------------
# Analysis.
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class AnalysisWindow:
  """Planned and observed analysis dates."""

  start: pd.Timestamp
  end: pd.Timestamp
  planned_days: int

  @property
  def observed_days(self) -> int:
    return int((self.end - self.start).days) + 1

  @property
  def planned_end(self) -> pd.Timestamp:
    return self.start + pd.Timedelta(days=self.planned_days - 1)

  @property
  def complete(self) -> bool:
    return self.observed_days >= self.planned_days

  @property
  def cooldown_days(self) -> int:
    return max(0, self.observed_days - self.planned_days)

  @property
  def test_days(self) -> int:
    return min(self.observed_days, self.planned_days)

  @property
  def test_end(self) -> pd.Timestamp:
    return min(self.end, self.planned_end)

  @property
  def cooldown_start(self) -> pd.Timestamp:
    return self.planned_end + pd.Timedelta(days=1)


def analysis_window(result: api.AnalysisResult) -> AnalysisWindow:
  """Returns the analysis window of a result."""
  config = result.analysis_config
  design_config = config.design.design_config
  start = pd.Timestamp(config.analysis_start_date)
  end = pd.Timestamp(config.analysis_end_date)
  planned = (
      design_config.experiment_duration.days
      if design_config
      else int((end - start).days) + 1
  )
  return AnalysisWindow(start, end, planned)


def confidence_level(result: api.AnalysisResult) -> float:
  """Returns the confidence level (1 - alpha) of an analysis."""
  alpha = result.analysis_config.alpha
  if alpha is None:
    config = result.analysis_config.design.design_config
    # 0.1 is the api.DesignConfig default.
    alpha = config.alpha if config is not None else 0.1
  return 1.0 - float(alpha)


class Verdict(enum.Enum):
  """Plain-language verdict of an analysis readout."""

  YES = 'YES'
  NO = 'NO'
  TOO_EARLY = 'TOO EARLY'


def _estimate_consistent(estimate: api.Estimate) -> bool:
  """Whether the point estimate is finite and inside its CI."""
  point, p_value = estimate.point_estimate, estimate.p_value
  low, high = estimate.lower_bound, estimate.upper_bound
  if point is None or p_value is None or math.isnan(low) or math.isnan(high):
    return False
  if not math.isfinite(point + p_value):
    return False
  tolerance = 1e-6 * max(1.0, abs(point))
  return low - tolerance <= point <= high + tolerance


def _is_significant(estimate: api.Estimate, alpha: float) -> bool:
  """Whether the CI excludes zero and the p-value is below alpha."""
  excludes_zero = estimate.lower_bound > 0 or estimate.upper_bound < 0
  return excludes_zero and estimate.p_value < alpha


def icpd_usable(icpd: api.Estimate | None) -> bool:
  """Whether an iCPD is finite, nonzero and inside its interval."""
  # TBR divides by the incremental spend; when that is about zero, the
  # interval comes out flipped across zero and the iCPD is not estimable.
  if icpd is None:
    return False
  point, low, high = icpd.point_estimate, icpd.lower_bound, icpd.upper_bound
  if not point or not all(math.isfinite(v) for v in (point, low, high)):
    return False
  lo, hi = sorted((low, high))
  return lo <= point <= hi and not (low > high and lo < 0 < hi)


def _efficiency(
    metrics: api.AnalysisMetrics, response_is_value: bool = False
) -> tuple[float, float, float] | None:
  """iCPA (the reciprocal of iCPD) or iROAS, as (point, lower, upper).

  Args:
    metrics: Analysis metrics of one cell.
    response_is_value: Whether conversions are monetary value (iROAS).

  Returns:
    The estimate and its CI bounds, or None if the iCPD is not usable.
  """
  icpd = metrics.icpd
  if icpd is None or not icpd_usable(icpd):
    return None
  lower, upper = sorted((icpd.lower_bound, icpd.upper_bound))
  if response_is_value:
    return icpd.point_estimate, lower, upper

  def reciprocal(value: float) -> float:
    return 1.0 / value if value > 0 else float('inf')

  return reciprocal(icpd.point_estimate), reciprocal(upper), reciprocal(lower)


def _effect_split(
    metrics: api.AnalysisMetrics, window: AnalysisWindow
) -> tuple[tuple[float, float | None, float | None], float] | None:
  """Splits the cumulative effect at the planned test end.

  Args:
    metrics: Analysis metrics of one cell.
    window: Analysis window of the result.

  Returns:
    ((effect at the planned test end, its lower and upper CI bounds if
    known), effect added during the cooldown), or None without a cooldown.
  """
  cumulative = metrics.cumulative_lift
  if window.cooldown_days <= 0 or cumulative is None or cumulative.empty:
    return None
  frame = cumulative.astype(float)
  frame.index = pd.to_datetime(frame.index)
  in_test = frame[frame.index <= window.planned_end]
  if in_test.empty or len(in_test) == len(frame):
    return None
  end = in_test.iloc[-1]
  test_effect = float(end['lift'])
  total = float(frame['lift'].iloc[-1])
  lower, upper = (
      float(end[c]) if c in frame else None
      for c in ('lower_bound', 'upper_bound')
  )
  return (test_effect, lower, upper), total - test_effect


@dataclasses.dataclass(frozen=True)
class ExecutionCheck:
  """Observed vs. planned spend change of one cell.

  Attributes:
    cell: Cell name.
    label: Cell label.
    experiment_type: Experiment type of the cell.
    has_spend: Whether the data has the cell's spend column.
    planned_change: Planned spend change, if any.
    status: Whether spend changed as planned (and no geo has issues); None
      when it cannot be judged.
    issue_geos: Treatment geos whose spend did not follow the type.
    treatment_change: Daily treatment spend change vs. pretest.
    control_change: Daily control spend change vs. pretest.
  """

  cell: str
  label: str
  experiment_type: api.ExperimentType
  has_spend: bool
  planned_change: float | None = None
  status: bool | None = None
  issue_geos: tuple[str, ...] = ()
  treatment_change: float | None = None
  control_change: float | None = None



def execution_checks(
    result: api.AnalysisResult,
    data: pd.DataFrame | None,
    names: Mapping[str, str] | None = None,
) -> list[ExecutionCheck]:
  """Checks whether treatment spend changed as planned in each cell.

  Args:
    result: The analysis result.
    data: Analysis input data; without it no cell has spend to check.
    names: Display name per geo location, for the flagged geos.

  Returns:
    One check per cell, in cell order.
  """
  names = names or {}
  design = result.analysis_config.design
  window = analysis_window(result)
  cell_types = experiment_types(design)
  # spend_changes() follows the cell order of experiment_types().
  plans = dict(zip(cell_types, spend_changes(design)))
  if data is None:
    return [
        ExecutionCheck(cell, plans[cell][0], et, has_spend=False)
        for cell, et in cell_types.items()
    ]
  checks = []
  frame = data
  columns = spend_columns(frame, list(design.designs))
  dates = pd.to_datetime(frame[api.DATE])
  pretest = frame[dates < window.start]
  test = frame[(dates >= window.start) & (dates <= window.test_end)]
  control = {str(g) for g in design.control_geos}
  for cell, et in cell_types.items():
    label = plans[cell][0]
    column = columns.get(cell)
    if column is None:
      checks.append(ExecutionCheck(cell, label, et, has_spend=False))
      continue
    geos = {str(g) for g in design.designs[cell].treatment_geos}
    pre_by_geo = _daily_spend(pretest, geos, column)
    test_by_geo = _daily_spend(test, geos, column)
    pre_daily = float(pre_by_geo.sum())
    test_daily = float(test_by_geo.sum())
    # Control geos keep business-as-usual spend, so their change over the
    # same windows captures seasonality; treatment changes are measured
    # relative to it (difference-in-differences on spend).
    pre_control = float(_daily_spend(pretest, control, column).sum())
    test_control = float(_daily_spend(test, control, column).sum())
    trend = (
        test_control / pre_control
        if pre_control > 0 and test_control > 0
        else 1.0
    )
    observed = (
        test_daily / (pre_daily * trend) - 1.0 if pre_daily > 0 else None
    )

    planned = plans[cell][3]
    tolerance = (
        max(PLAN_TOLERANCE * abs(planned), 0.1) if planned is not None else 0.0
    )
    # A partial go-dark (for example -50%) is judged against its plan.
    dark_share = GO_DARK_MAX_SPEND_SHARE
    if planned is not None and planned > -1:
      dark_share = max(dark_share, 1 + planned + tolerance)
    issues = []
    for geo in sorted(geos):
      before = float(pre_by_geo.get(geo, 0.0)) * trend
      during = float(test_by_geo.get(geo, 0.0))
      if et == api.ExperimentType.GO_DARK:
        bad = during > dark_share * before and during > 0
      elif et == api.ExperimentType.HEAVY_UP:
        bad = during <= before
      else:
        bad = during <= 0
      if bad:
        issues.append(names.get(geo, geo))

    status = None
    if observed is not None:
      if issues:
        status = False
      elif planned is not None:
        status = abs(observed - planned) <= tolerance
      elif et == api.ExperimentType.GO_DARK:
        status = observed <= -(1 - GO_DARK_MAX_SPEND_SHARE)
    checks.append(ExecutionCheck(
        cell, label, et, True, planned, status, tuple(issues),
        treatment_change=_change(pre_daily, test_daily),
        # Control geos without spend during the test (for example a holdback
        # whose spend column only tracks the campaign) give no comparison.
        control_change=(
            _change(pre_control, test_control) if test_control > 0 else None
        ),
    ))
  return checks


def _change(before: float, after: float) -> float | None:
  """Relative change from `before` to `after`; None without a baseline."""
  return after / before - 1.0 if before > 0 else None


def _window_totals(
    metrics: api.AnalysisMetrics, window: AnalysisWindow
) -> tuple[float, float]:
  """Observed and counterfactual treatment totals over the analysis window."""
  frame = metrics.counterfactual_conversions
  if frame is None or frame.empty:
    return float('nan'), float('nan')
  dates = pd.to_datetime(frame.index)
  in_window = frame[(dates >= window.start) & (dates <= window.end)]
  return (
      float(in_window['observed'].sum()),
      float(in_window['counterfactual'].sum()),
  )


@dataclasses.dataclass(frozen=True)
class CellReadout:
  """Numbers and decisions the analysis report shows for one cell.

  Attributes:
    cell: Cell name.
    label: Cell label.
    metrics: Analysis metrics of the cell.
    verdict: Verdict of the cell.
    significant: Whether the effect is a significant lift.
    efficiency: iCPA (iROAS) point and CI bounds, or None if not estimable.
    spend: Incremental spend implied by lift / iCPD, if estimable.
    split: Effect at the planned test end (with CI bounds) and effect added
      during the cooldown; None without a cooldown.
    check: Spend execution check of the cell.
    observed_total: Observed treatment total over the analysis window.
    counterfactual_total: Counterfactual treatment total over the window.
  """

  cell: str
  label: str
  metrics: api.AnalysisMetrics
  verdict: Verdict
  significant: bool
  efficiency: tuple[float, float, float] | None
  spend: float | None
  split: tuple[tuple[float, float | None, float | None], float] | None
  check: ExecutionCheck
  observed_total: float
  counterfactual_total: float

  @property
  def efficiency_value(self) -> float | None:
    """iCPA (iROAS) point, or None when it is not meaningful."""
    if self.efficiency is None or not self.significant:
      return None
    point = self.efficiency[0]
    return point if math.isfinite(point) and point > 0 else None


def cell_readouts(
    result: api.AnalysisResult,
    data: pd.DataFrame | None = None,
    names: Mapping[str, str] | None = None,
    response_is_value: bool = False,
) -> list[CellReadout]:
  """Returns the readout of each cell, in cell order (`data` adds checks)."""
  design = result.analysis_config.design
  window = analysis_window(result)
  alpha = 1 - confidence_level(result)
  labels = group_labels(design)
  checks = {c.cell: c for c in execution_checks(result, data, names)}
  multi = len(result.results) > 1
  readouts = []
  for cell in sorted(result.results, key=util.cell_id_from_cell_name):
    metrics = result.results[cell]
    label = labels.get(cell, cell)
    if multi:
      label = label.split(' · ')[0]
    check = checks.get(cell) or ExecutionCheck(
        cell, labels.get(cell, cell), api.ExperimentType.HOLDBACK, False
    )
    observed, counterfactual = _window_totals(metrics, window)
    lift = metrics.lift
    significant = _is_significant(lift, alpha) and lift.point_estimate > 0
    # Spend anomalies do not change the verdict; the report flags them next
    # to it. Only a consistent, significant positive lift is a YES.
    if not window.complete:
      verdict = Verdict.TOO_EARLY
    elif significant and _estimate_consistent(lift):
      verdict = Verdict.YES
    else:
      verdict = Verdict.NO
    # The incremental spend implied by lift / iCPD.
    icpd, spend = metrics.icpd, None
    if icpd is not None and icpd_usable(icpd):
      spend = float(lift.point_estimate / icpd.point_estimate)
    readouts.append(
        CellReadout(
            cell=cell,
            label=label,
            metrics=metrics,
            verdict=verdict,
            significant=significant,
            efficiency=_efficiency(metrics, response_is_value),
            spend=spend,
            split=_effect_split(metrics, window),
            check=check,
            observed_total=observed,
            counterfactual_total=counterfactual,
        )
    )
  return readouts


def _daily_spend(
    frame: pd.DataFrame, geos: set[str], column: str
) -> pd.Series:
  """Average daily spend of each of `geos` in `frame`."""
  rows = frame[frame[api.LOCATION].astype(str).isin(geos)]
  days = max(rows[api.DATE].nunique(), 1)
  return rows.groupby(rows[api.LOCATION].astype(str))[column].sum() / days


@dataclasses.dataclass(frozen=True)
class DailyGap:
  """Daily incremental effect over the analysis window."""

  mean: float
  days: int
  days_above_zero: int | None


def daily_gap(
    metrics: api.AnalysisMetrics, window: AnalysisWindow
) -> DailyGap | None:
  """Mean daily effect and the days whose band stays above zero."""
  frame = metrics.pointwise_difference
  if frame is None or frame.empty:
    return None
  dates = pd.to_datetime(frame.index)
  inside = frame[(dates >= window.start) & (dates <= window.end)]
  if inside.empty:
    return None
  above = (
      int((inside['lower_bound'] > 0).sum())
      if 'lower_bound' in inside
      else None
  )
  return DailyGap(float(inside['difference'].mean()), len(inside), above)


def daily_spend_by_group(
    result: api.AnalysisResult, data: pd.DataFrame, cell: str
) -> pd.DataFrame:
  """Daily total spend of a cell's treatment geos and of control geos."""
  design = result.analysis_config.design
  frame = data
  column = spend_columns(frame, list(design.designs)).get(cell)
  if column is None:
    return pd.DataFrame(columns=['date', 'group', 'spend'])
  labels = group_labels(design)
  treatment = {str(g) for g in design.designs[cell].treatment_geos}
  control = {str(g) for g in design.control_geos}
  locations = frame[api.LOCATION].astype(str)
  group = pd.Series(None, index=frame.index, dtype=object)
  group[locations.isin(control)] = 'Control'
  group[locations.isin(treatment)] = labels[cell]
  frame = frame.assign(group=group)
  frame = frame[frame['group'].notna()]
  frame[api.DATE] = pd.to_datetime(frame[api.DATE])
  out = frame.groupby([api.DATE, 'group'])[column].sum().reset_index()
  return out.rename(columns={api.DATE: 'date', column: 'spend'})
