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

"""Report data derived from GeoX design objects.

Everything here is computed from objects `run_design` already produces
(`DesignSet`, `Design`); no model is re-run and no chart is drawn.
"""

from collections.abc import Mapping
import dataclasses
import math
import types

from meridian_geox import api
from meridian_geox import util
from meridian_geox.visualizations import report_text


# Relative tolerance of the goal checks, so float noise never misses a goal.
_GOAL_REL_TOL = 1e-9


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
