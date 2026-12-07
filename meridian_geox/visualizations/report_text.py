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

"""Narrative copy shared by the GeoX design and analysis reports.

Keeping all user-facing wording here makes the reports consistent and lets the
wording be reviewed and tested in one place.
"""

from collections.abc import Sequence
import dataclasses
import datetime
import math
import types
from typing import NamedTuple, Optional

from meridian_geox import api
from meridian_geox import util


def option_name(rank: int) -> str:
  """Returns the display name of the candidate at the given 1-based rank."""
  if rank < 1:
    raise ValueError(f'rank must be >= 1, got {rank}.')
  return f'Option {rank}' + (' (Recommended)' if rank == 1 else '')


@dataclasses.dataclass(frozen=True)
class SpendTerms:
  """Spend vocabulary for an experiment type.

  Attributes:
    label: Name of the spend amount (for example "Campaign spend").
    treatment_action: Short description of what happens in treatment geos.
    type_label: Name of the experiment type (for example "Holdback").
    explanation: Plain-language description of the treatment geos.
  """

  label: str
  treatment_action: str
  type_label: str = ''
  explanation: str = ''


_SPEND_TERMS = types.MappingProxyType({
    api.ExperimentType.HOLDBACK: SpendTerms(
        label='Campaign spend',
        treatment_action='campaign on',
        type_label='Holdback',
        explanation='ads show only in treatment geos',
    ),
    api.ExperimentType.HEAVY_UP: SpendTerms(
        label='Extra spend',
        treatment_action='spend increased',
        type_label='Heavy-up',
        explanation='extra spend in treatment geos',
    ),
    api.ExperimentType.GO_DARK: SpendTerms(
        label='Paused spend',
        treatment_action='ads paused',
        type_label='Go dark',
        explanation='ads paused in treatment geos',
    ),
})
_MULTI_CELL_TERMS = SpendTerms(
    label='Incremental spend',
    treatment_action='spend changed',
)


def spend_terms(experiment_type: Optional[api.ExperimentType]) -> SpendTerms:
  """Returns spend vocabulary; `None` means a multi-cell experiment."""
  if experiment_type is None:
    return _MULTI_CELL_TERMS
  return _SPEND_TERMS[experiment_type]


# Public GeoX documentation linked from the reports.
_DOCS = 'https://developers.google.com/meridian/geox'
DOCS_INTRO_TO_DESIGN = f'{_DOCS}/intro-to-design'
DOCS_INTRO_TO_ANALYSIS = f'{_DOCS}/analysis-outputs'

CHANCE_LEGEND = 'High ≥ 80% · Medium 50–80% · Low < 50%'


def _non_finite(value: Optional[float]) -> str:
  """'n/a' for a missing or NaN value, '∞' or '-∞' for an infinite one."""
  if value is None or math.isnan(value):
    return 'n/a'
  return '∞' if value > 0 else '-∞'


def _is_zero(text: str) -> bool:
  """Whether a formatted number shows only zeros (so it gets no sign)."""
  return not any(c in '123456789' for c in text)


def plural(count: int, noun: str) -> str:
  """Returns `'1 geo'` / `'3 geos'`."""
  word = noun if count == 1 else noun + 's'
  return f'{count:,} {word}'


def name_list(names: list[str], limit: int = 3) -> str:
  """Returns `'A, B, C and 4 more'`."""
  if not names:
    return ''
  shown = ', '.join(names[:limit])
  rest = len(names) - limit
  return f'{shown} and {rest} more' if rest > 0 else shown


def short_money(value: Optional[float], currency_symbol: str = '') -> str:
  """Formats money compactly: `$8.7k`, `$1.2M`, `$950`."""
  if value is None or not math.isfinite(value):
    return _non_finite(value)
  amount = abs(value)
  # Move to the next unit only when the rounded value reaches 1000, so 951 is
  # '951' and 999,950 is '1.0M', not '1000.0k'.
  text = f'{amount / 1e9:.1f}B'
  if float(f'{amount:.0f}') < 1000:
    text = f'{amount:,.0f}'
  else:
    for scale, unit in ((1e3, 'k'), (1e6, 'M')):
      if float(f'{amount / scale:.1f}') < 1000:
        text = f'{amount / scale:.1f}{unit}'
        break
  sign = '-' if value < 0 and not _is_zero(text) else ''
  return f'{sign}{currency_symbol}{text}'


def date_range(start, end) -> str:
  """Formats a date range like `Jan 1 – Mar 31, 2020`."""
  if start.year == end.year:
    return f'{start:%b} {start.day} – {end:%b} {end.day}, {end.year}'
  return (
      f'{start:%b} {start.day}, {start.year} – {end:%b} {end.day}, {end.year}'
  )


def treatment_label(
    cell: str, experiment_type: api.ExperimentType, multi_cell: bool
) -> str:
  """Returns the legend label of a treatment group."""
  if not multi_cell:
    return 'Treatment'
  action = spend_terms(experiment_type).treatment_action
  return f'Treatment {util.cell_id_from_cell_name(cell)} · {action}'


def format_number(value: Optional[float], digits: int = 0) -> str:
  """Formats a number with thousands separators."""
  if value is None or not math.isfinite(value):
    return _non_finite(value)
  text = f'{abs(value):,.{digits}f}'
  return ('-' if value < 0 and not _is_zero(text) else '') + text


def format_money(
    value: Optional[float], currency_symbol: str = '', digits: int = 0
) -> str:
  """Formats a monetary value with an optional currency symbol."""
  if value is None or not math.isfinite(value):
    return _non_finite(value)
  text = f'{abs(value):,.{digits}f}'
  sign = '-' if value < 0 and not _is_zero(text) else ''
  return f'{sign}{currency_symbol}{text}'


def format_percent(
    value: Optional[float], digits: int = 1, signed: bool = False
) -> str:
  """Formats a fraction (0.05) as a percentage (5.0%)."""
  if value is None or not math.isfinite(value):
    return _non_finite(value)
  text = f'{abs(value) * 100:,.{digits}f}%'
  if _is_zero(text):
    return text
  if value < 0:
    return '-' + text
  return ('+' + text) if signed and value > 0 else text


def change_percent(
    planned_change: Optional[float], signed: bool = False
) -> str:
  """Planned spend change as a whole percent ('34%', or '+34%'), or ''."""
  if planned_change is None:
    return ''
  value = planned_change if signed else abs(planned_change)
  return format_percent(value, 0, signed)


def threshold_number(value: float, threshold: float, digits: int = 2) -> str:
  """Like format_number, but never rounds a value below `threshold` onto it."""
  while (
      digits < 4 and value < threshold
      and float(f'{value:.{digits}f}') >= threshold
  ):
    digits += 1
  return format_number(value, digits)


def chance_text(chance: Optional[float]) -> str:
  """Chance as a percent ('64%') that never rounds onto the 50% or 80% band.

  Adds digits while the rounded value would reach a band threshold the chance
  is below (0.796 -> '79.6%'), like `threshold_number`.

  Args:
    chance: Probability in [0, 1], or None/NaN if unknown.

  Returns:
    The formatted percent, or 'n/a' if unknown.
  """
  if chance is None or not math.isfinite(chance):
    return _non_finite(chance)
  digits = 0
  for threshold in (0.5, 0.8):
    while (
        digits < 2 and chance < threshold
        and float(f'{chance * 100:.{digits}f}') >= threshold * 100
    ):
      digits += 1
  return format_percent(chance, digits)


def fit_detail(r2: float, minimum: float) -> str:
  """'R² 0.93; minimum 0.8'."""
  return f'R² {threshold_number(r2, minimum)}; minimum {minimum:g}'


def aa_detail(p_value: float, alpha: float) -> str:
  """'AA p-value 0.42; passes at ≥ 0.1'."""
  p_text = threshold_number(p_value, alpha)
  return f'AA p-value {p_text}; passes at ≥ {alpha:g}'


def short_label(label: str) -> str:
  """'Treatment 1 · ads paused' -> 'Treatment 1'."""
  return label.split(' · ')[0]


class SpendTile(NamedTuple):
  """Value, detail and formula lines of the spend tile.

  Attributes:
    value: The tile value, e.g. '$8.7k'.
    detail: Line under the value, or None.
    formula: How the value is computed, or None.
  """

  value: str
  detail: Optional[str]
  formula: Optional[str]


@dataclasses.dataclass(frozen=True)
class DesignText:
  """Number formats and sentences of the design report.

  Methods take plain values, so the summarizer only wires report_data
  numbers into them.

  Attributes:
    currency_symbol: Symbol prefixed to monetary values.
  """

  currency_symbol: str = ''

  def money(self, value: Optional[float], digits: int = 0) -> str:
    """Formats a monetary value, e.g. '$1,200'."""
    return format_money(value, self.currency_symbol, digits)

  def short(self, value: Optional[float]) -> str:
    """Compact monetary value, e.g. '$1.2k'."""
    return short_money(value, self.currency_symbol)

  # ------------------------------------------------------------- recommend

  def change_clause(
      self,
      experiment_type: api.ExperimentType,
      amount: float,
      planned_change: Optional[float],
      where: str,
  ) -> str:
    """'adds +€14.1k of extra spend in the treatment geos (+34% …)'."""
    value = self.short(abs(amount))
    pct = change_percent(planned_change)
    if experiment_type == api.ExperimentType.HEAVY_UP:
      share = f' (+{pct} of their BAU spend)' if pct else ''
      return f'adds +{value} of extra spend in {where}{share}'
    if experiment_type == api.ExperimentType.GO_DARK:
      share = f' ({pct} of their BAU spend)' if pct else ''
      return f'pauses {value} of spend in {where}{share}'
    return f'needs about {value} of campaign spend in {where}'

  def spend_sentence(
      self,
      changes: Sequence[tuple[str, api.ExperimentType, float, Optional[float]]],
      total_spend: float,
      spend_label: str,
      days: int,
  ) -> str:
    """How much spend the candidate needs or changes over the test.

    Args:
      changes: (cell label, experiment type, amount, planned change) per cell.
      total_spend: Total spend of the candidate.
      spend_label: Spend term, e.g. 'Campaign spend'.
      days: Test length in days.

    Returns:
      One sentence.
    """
    if changes and all(
        et == api.ExperimentType.HOLDBACK for _, et, _, _ in changes
    ):
      return (
          f'It needs about {self.short(total_spend)} of'
          f' {spend_label.lower()} in the treatment geos over the {days}-day'
          ' test.'
      )
    if len(changes) == 1:
      _, et, amount, planned = changes[0]
      clause = self.change_clause(et, amount, planned, 'the treatment geos')
      return f'It {clause} over the {days}-day test.'
    clauses = '; '.join(
        f'{short_label(label)} '
        f'{self.change_clause(et, amount, planned, "its geos")}'
        for label, et, amount, planned in changes
    )
    return f'Spend over the {days}-day test: {clauses}.'

  def chance_sentence(
      self,
      chance: float,
      cpic: float,
      budget: Optional[float],
      has_holdback: bool,
      has_target_cpic: bool,
  ) -> str:
    """Chance of a significant result at the budget goal or target iCPA."""
    value, pct = self.money(cpic, 2), chance_text(chance)
    if budget is not None and has_holdback:
      return (
          f'Spending your {self.short(budget)} budget goal at an iCPA of'
          f' {value} gives a {pct} chance of a statistically'
          ' significant result.'
      )
    if not has_target_cpic:
      return (
          f'At the planned spend and an iCPA of {value}, the chance of a'
          f' statistically significant result is {pct}.'
      )
    return (
        f'If each incremental conversion costs your target iCPA of {value},'
        f' the chance of a statistically significant result is {pct}.'
    )

  # ----------------------------------------------------------------- tiles

  def spend_tile(
      self,
      *,
      changes: Sequence[tuple[str, api.ExperimentType, float, Optional[float]]],
      total_spend: float,
      budget: Optional[float],
      meets_budget: Optional[bool],
      bau: Optional[float],
      days: int,
      mde_spend: Optional[tuple[float, float]],
  ) -> SpendTile:
    """Spend tile lines; changes are (label, type, amount, planned change)."""
    value, detail, formula = self.short(total_spend), None, None
    if budget is not None and meets_budget is not None:
      # Like meets_budget, the budget goal covers holdback spend only.
      holdback = sum(
          abs(amount)
          for _, et, amount, _ in changes
          if et == api.ExperimentType.HOLDBACK
      )
      goal = self.short(budget)
      if meets_budget:
        detail = f'within your {goal} goal'
      elif holdback > budget:
        detail = f'{self.short(holdback - budget)} over your {goal} goal'
      else:
        # A cell misses its own budget while the total is within the goal.
        detail = f'over a cell budget; {goal} total goal'
    if len(changes) > 1:
      parts = []
      for label, et, amount, planned in changes:
        sign = '-' if amount < 0 or et == api.ExperimentType.GO_DARK else '+'
        pct = change_percent(planned, signed=True)
        pct = f' ({pct})' if pct else ''
        spend = self.short(abs(amount))
        parts.append(f'{short_label(label)}: {sign}{spend}{pct}')
      formula = ' · '.join(parts)
    elif changes and changes[0][1] in (
        api.ExperimentType.HEAVY_UP, api.ExperimentType.GO_DARK
    ):
      _, experiment_type, amount, planned = changes[0]
      pct = change_percent(planned)
      if experiment_type == api.ExperimentType.HEAVY_UP:
        value = '+' + self.short(abs(amount))
      detail = f'{pct} of treatment BAU spend'
      if bau is not None:
        formula = BAU_FORMULA.format(self.short(bau), days, pct)
    elif mde_spend is not None:
      mde_abs, cpic = mde_spend
      formula = MDE_SPEND_FORMULA.format(
          format_number(mde_abs), self.money(cpic, 2)
      )
    return SpendTile(value, detail, formula)


def goals_sentence(
    any_goal: bool, missed: Sequence[str], n_feasible: int, n: int
) -> str:
  """Whether the candidate meets the goals, and how many do."""
  if not any_goal:
    return 'Set goals to rank candidates against them.'
  if missed:
    names = ' and '.join(f'{m} goal' for m in missed)
    return (
        f'This candidate misses your {names}; {n_feasible} of {n}'
        ' candidates meet all of them.'
    )
  return (
      f'This candidate meets your goals; {n_feasible} of {n} candidates meet'
      ' all of them.'
  )


def chance_detail(
    chance: float, has_budget: bool, has_target_cpic: bool
) -> str:
  """Detail line of the Feasibility tile."""
  pct = chance_text(chance)
  if has_budget:
    return f'{pct} chance at your budget goal'
  if has_target_cpic:
    return f'{pct} chance at your target iCPA'
  return f'{pct} chance at the planned spend'


def mde_detail(mde_goal: Optional[float], meets: Optional[bool]) -> str:
  """Detail line of the MDE tile."""
  if mde_goal is None:
    return 'Smallest lift the test reliably detects'
  verb = 'meets' if meets else 'misses'
  return f'{verb} your {format_percent(mde_goal)} goal'


def mde_formula(
    cell_mdes: Sequence[tuple[str, float]], mde_abs: float, days: int
) -> str:
  """Per-cell MDEs, or the MDE in incremental conversions."""
  if len(cell_mdes) > 1:
    return ' · '.join(
        f'{short_label(label)}: {format_percent(mde)}'
        for label, mde in cell_mdes
    )
  return f'≈ {format_number(mde_abs)} incremental conversions over {days} days'


def aa_text(
    passed: bool,
    window: Optional[tuple[datetime.date, datetime.date]],
) -> str:
  """A/A check sentence."""
  span = f' over {date_range(*window)}' if window is not None else ''
  if passed:
    return (
        'No pre-existing difference between treatment and control'
        f' geos{span}.'
    )
  return f'Treatment and control geos already differed{span}.'


def split_detail(share: float, cell_counts: Sequence[tuple[str, int]]) -> str:
  """'Treatment geos hold 25.0% of conversions (Treatment 1: 10, …)'."""
  text = f'Treatment geos hold {format_percent(share)} of conversions'
  if len(cell_counts) > 1:
    text += ' (' + ', '.join(
        f'{short_label(label)}: {n}' for label, n in cell_counts
    ) + ')'
  return text


DESIGN_REPORT_SUBTITLE = (
    'Compare candidate geo splits against your goals, then pick one to '
    'launch.'
)

CHECK_GOOD_FIT = (
    'Control geos predict treatment-geo conversions closely before the test.'
)

CHECK_WEAK_FIT = (
    'Control geos predict treatment geos less closely than required.'
)

# Recommended card wording; FIT_VALUE is (tile value, check line).
DETECTION_SENTENCE = (
    'It detects a lift of {} or more in treatment-geo conversions {:.0%} of'
    ' the time (alpha {:g}, {}).'
)
CHANCE_TITLE = ': {} chance of a conclusive result'
FIT_VALUE = types.MappingProxyType({
    True: ('✓ Good fit', CHECK_GOOD_FIT),
    False: ('⚠ Weak fit', CHECK_WEAK_FIT),
})
AA_VALUE = types.MappingProxyType({True: '✓ Passed', False: '✗ Failed'})
BAU_FORMULA = '= {} BAU spend in treatment geos over {} days × {}'
MDE_SPEND_FORMULA = '= {} incremental conversions (MDE) × {} iCPA'

RECOMMENDED_SUBTITLE = (
    'Which design to run, why, and whether it meets your goals.'
)


# --------------------------------------------------------------------------
# Analysis readout.
# --------------------------------------------------------------------------

ANALYSIS_REPORT_TITLE = 'GeoX experiment analysis'
EXECUTIVE_SUMMARY_TITLE = 'Executive summary'


CI_LINE = '{level:.0%} CI: {lower} – {upper}'
ICPD_METRIC = 'iCPD (extra conversions per unit of spend; iCPA = 1 / iCPD)'
INCOMPLETE_NOTE = (
    'The analysis window covers {} of the {} planned test days. Re-run'
    ' analyze() with analysis_end_date on or after {:%Y-%m-%d} for the full'
    ' result.'
)
IMPLIED_SPEND_DETAIL = 'implied by the estimates, no interval'
ESTIMATES_TOGGLE = 'Show confidence intervals and p-values'
ESTIMATES_NOTE = 'Key metrics first.'
_EXECUTION_TITLE = 'Observed spend during the test'
# AnalysisText wording, keyed by response_is_value.
_VALUE_TEXT = types.MappingProxyType({
    False: dict(
        kpi='conversions', label='iCPA', efficiency_name='incremental CPA',
        efficiency_metric='iCPA (cost per incremental conversion)',
        efficiency_tile='Cost per extra conversion',
        formula='iCPA = campaign spend ÷ extra conversions.',
    ),
    True: dict(
        kpi='conversion value', label='iROAS',
        efficiency_name='incremental ROAS',
        efficiency_metric='iROAS (conversion value per unit of spend)',
        efficiency_tile='Return per unit of spend',
        formula='iROAS = conversion value ÷ campaign spend.',
    ),
})


def test_objective(
    experiment_types: Sequence[api.ExperimentType],
    counts: tuple[int, int],
    dates: tuple[datetime.date, datetime.date],
    test_days: int,
    cooldown_days: int = 0,
    response_is_value: bool = False,
) -> str:
  """Test objective shown above the Executive summary.

  Args:
    experiment_types: Experiment type of each cell.
    counts: Numbers of treatment and control geos.
    dates: First test day and last planned test day.
    test_days: Test days covered by the analysis window.
    cooldown_days: Cooldown days after the planned end.
    response_is_value: Whether conversions are monetary value.

  Returns:
    'Test objective: Measure incremental conversions from a 30-day …'.
  """
  start, planned_end = dates
  planned_days = (planned_end - start).days + 1
  if len(experiment_types) == 1:
    test = spend_terms(experiment_types[0]).type_label.lower() + ' test'
  else:
    test = f'{len(experiment_types)}-cell geo test'
  period = date_range(start, planned_end)
  if test_days < planned_days:
    period += f'; interim readout, day {test_days} of {planned_days}'
  elif cooldown_days:
    period += f' + {cooldown_days}-day cooldown'
  kpi = _VALUE_TEXT[response_is_value]['kpi']
  return (
      f'Test objective: Measure incremental {kpi} from a {planned_days}-day'
      f' {test} ({period}) across {counts[0]} treatment and {counts[1]}'
      ' control regions.'
  )


@dataclasses.dataclass(frozen=True)
class CellResult:
  """What the Executive summary says about one cell.

  Attributes:
    label: Cell label, e.g. 'Treatment 1'.
    experiment_type: Experiment type of the cell.
    confirmed: Whether the cell's verdict is YES (a significant lift over
      the full test).
    lift: Incremental conversions (or value).
    percent_upper: Upper CI bound of the relative lift.
    efficiency: iCPA (iROAS) point, or None when not meaningful.
    significant: Whether the effect is a significant lift.
    anomaly: Whether spend did not change as the experiment type requires.
  """

  label: str
  experiment_type: api.ExperimentType
  confirmed: bool
  lift: float
  percent_upper: float
  efficiency: float | None
  significant: bool
  anomaly: bool = False


@dataclasses.dataclass(frozen=True)
class AnalysisText:
  """Number formats and wording of the analysis readout.

  Methods take plain numbers, so the summarizer only wires report_data
  values into them.

  Attributes:
    response_is_value: Whether conversions are monetary value (iROAS).
    currency_symbol: Symbol prefixed to monetary values.
    target_cpic: Target iCPA of the design, if any.
    kpi: 'conversions' or 'conversion value'.
    label: Efficiency label, 'iCPA' or 'iROAS'.
    efficiency_name: Efficiency name in sentences, e.g. 'incremental CPA'.
    efficiency_metric: Name of the efficiency row of the estimates table.
    efficiency_tile: Title of the efficiency tile.
    formula: How the efficiency metric is defined.
  """

  response_is_value: bool = False
  currency_symbol: str = ''
  target_cpic: float | None = None
  kpi: str = dataclasses.field(init=False)
  label: str = dataclasses.field(init=False)
  efficiency_name: str = dataclasses.field(init=False)
  efficiency_metric: str = dataclasses.field(init=False)
  efficiency_tile: str = dataclasses.field(init=False)
  formula: str = dataclasses.field(init=False)

  def __post_init__(self):
    for name, value in _VALUE_TEXT[self.response_is_value].items():
      object.__setattr__(self, name, value)

  def short(self, value: float | None) -> str:
    """Compact monetary value, e.g. '$1.2k'."""
    return short_money(value, self.currency_symbol)

  def count(self, value: float) -> str:
    """Compact count (or value), e.g. '34.0k'."""
    return short_money(
        value, self.currency_symbol if self.response_is_value else ''
    )

  def efficiency(self, value: float) -> str:
    """Formats an iCPA (money) or iROAS (ratio)."""
    if self.response_is_value:
      return format_number(value, 2)
    return format_money(value, self.currency_symbol, 2)

  def lift(self, value: float, signed: bool = True) -> str:
    """Formats incremental conversions (or value)."""
    if self.response_is_value:
      text = format_money(value, self.currency_symbol)
    else:
      text = format_number(value)
    plus = signed and value > 0 and not _is_zero(text)
    return ('+' + text) if plus else text

  def meets_target(self, value: float) -> bool | None:
    """Whether an iCPA is at or below the target; None without a target."""
    if self.target_cpic is None or self.response_is_value:
      return None
    return value <= self.target_cpic

  def _target_phrase(self, value: float) -> str:
    """'within your $1.00 target' (or '' without a target)."""
    met = self.meets_target(value)
    if met is None:
      return ''
    assert self.target_cpic is not None
    target = self.efficiency(self.target_cpic)
    return f'{"within" if met else "above"} your {target} target'

  def banner(
      self, cells: Sequence[CellResult], level: float,
      days: tuple[int, int], planned_end: datetime.date,
  ) -> tuple[str, str]:
    """Headline and body of the verdict banner.

    Args:
      cells: Result of each cell, in cell order.
      level: Confidence level.
      days: Test days covered by the analysis window and planned test days.
      planned_end: Last planned test day.

    Returns:
      (headline, body): for example 'Your Holdback campaign drove ~33.3k
      incremental conversions, at $0.36 incremental CPA' and the suggested
      next step.
    """
    test_days, planned_days = days
    too_early = test_days < planned_days
    confirmed = all(c.confirmed for c in cells)
    kpi = f'incremental {self.kpi}'
    sentences = []
    if len(cells) > 1:
      clauses = []
      for i, cell in enumerate(cells):
        if not cell.significant:
          clauses.append(f'{cell.label}: no statistically significant {kpi}')
        else:
          per = ''
          if cell.efficiency is not None:
            per = f', {self.efficiency(cell.efficiency)} {self.label}'
          clauses.append(
              f'{cell.label}{"" if i else " ads"} drove'
              f' ~{self.count(cell.lift)} {kpi}{per}'
          )
      prefix = 'Too early to call · ' if too_early else ''
      title = prefix + '; '.join(clauses)
      step = (
          'Compare each cell’s incremental efficiency against your targets'
          ' and use the experiment findings to inform future budget'
          ' allocation and MMM calibration.'
          if confirmed
          else 'Use each cell’s confidence interval to inform future budget'
          ' decisions, or plan a larger spend change, longer test, or more'
          ' treatment regions to detect smaller effects.'
      )
    else:
      (cell,) = cells
      eff = cell.efficiency
      amount = f'~{self.count(cell.lift)}'
      at = '' if eff is None else (
          f', at {self.efficiency(eff)} {self.efficiency_name}'
      )
      campaign = f'{spend_terms(cell.experiment_type).type_label} campaign'
      if too_early:
        title = f'Too early to call · {amount} estimated {kpi} so far{at}'
      elif not confirmed:
        title = (
            f'No statistically significant {kpi} detected for your'
            f' {campaign}'
        )
        sentences.append(
            'The estimated effect is not statistically significant, so the'
            ' data are consistent with no effect. Lifts larger than about'
            f' {format_percent(cell.percent_upper, 1)} are unlikely (the top'
            f' of the {level:.0%} CI); smaller effects cannot be ruled out.'
        )
      else:
        title = f'Your {campaign} drove {amount} {kpi}{at}'
      if not (too_early or confirmed):
        step = (
            'Use this bound to inform future budget decisions, or plan a'
            ' larger spend change, longer test, or more treatment regions to'
            ' detect smaller effects.'
        )
      else:
        step = (
            'Use these findings and confidence intervals to inform future'
            ' budget decisions and MMM calibration.'
        )
        target = self._target_phrase(eff) if eff is not None else ''
        if target and eff is not None:
          name = self.efficiency_name
          step = (
              f'{name[0].upper()}{name[1:]} ({self.efficiency(eff)}) is'
              f' {target}. {step}'
          )
    if too_early:
      step = (
          f'Wait until the planned test end ({planned_end:%Y-%m-%d}) and'
          ' re-run analyze() before making budget decisions or calibrating'
          ' your MMM.'
      )
    sentences.append(f'Suggested next step: {step}')
    if too_early:
      sentences.append(
          f'Results cover {test_days} of {planned_days} planned test days and'
          ' may change.'
      )
    flagged = [c.label for c in cells if c.anomaly]
    if flagged:
      where = f' in {", ".join(flagged)}' if len(cells) > 1 else ''
      sentences.append(
          f'⚠ Observed spend anomaly{where}; review "{_EXECUTION_TITLE}"'
          ' below before acting on this.'
      )
    return title, ' '.join(sentences)

  def verdict_tile(
      self, cell: CellResult, multi: bool, days: tuple[int, int]
  ) -> tuple[str, str]:
    """Title and detail of the verdict tile, with the spend anomaly note.

    Args:
      cell: Result of the cell.
      multi: Whether the test has several cells.
      days: Test days covered by the analysis window and planned test days.

    Returns:
      For example ('Did it drive extra conversions?', 'A statistically
      significant lift in conversions.').
    """
    title = (
        f'{cell.label}: extra {self.kpi}?' if multi
        else f'Did it drive extra {self.kpi}?'
    )
    if days[0] < days[1]:
      detail = (
          f'Day {days[0]} of {days[1]}:'
          f' {"a" if cell.significant else "no"} significant lift so far.'
      )
    elif cell.confirmed:
      detail = f'A statistically significant lift in {self.kpi}.'
    else:
      detail = 'No statistically significant effect.'
    if cell.anomaly:
      detail += ' ⚠ Observed spend anomaly (see below).'
    return title, detail

  def effect_details(
      self, cell: CellResult, observed_days: int
  ) -> tuple[str, str]:
    """Detail lines of the extra conversions and lift tiles."""
    if cell.significant:
      extra = f'over {observed_days} analysed days'
    else:
      extra = 'not statistically significant'
    if cell.experiment_type == api.ExperimentType.GO_DARK:
      lift = f'share of treatment-geo {self.kpi} driven by ads'
    else:
      lift = 'vs. expected without the change'
    return extra, lift

  def efficiency_detail(self, value: float | None) -> str:
    """Detail line of the efficiency tile (None: not estimable)."""
    if value is None:
      return 'needs a significant lift'
    return self._target_phrase(value) or self.label

  def execution_lines(
      self, experiment_type: api.ExperimentType, has_spend: bool,
      changes: tuple[float | None, float | None],
      planned_change: float | None, issue_geos: Sequence[str],
  ) -> list[str]:
    """Observed spend sentence of one cell, then the flagged geos, if any.

    Args:
      experiment_type: Experiment type of the cell.
      has_spend: Whether spend data was passed.
      changes: Daily spend change vs. pretest of treatment and control geos.
      planned_change: Planned spend change, if any.
      issue_geos: Names of treatment geos whose spend did not follow the type.

    Returns:
      One or two sentences.
    """
    if not has_spend:
      return [
          'No spend data was passed, so the report cannot show how spend'
          ' changed during the test.'
      ]
    treatment, control = changes
    if treatment is None:
      return ['Treatment geos had no pretest spend to compare against.']
    if experiment_type == api.ExperimentType.HEAVY_UP:
      move = f'changed {format_percent(treatment, 0, signed=True)}'
    elif treatment < 0:
      move = f'fell {format_percent(abs(treatment), 0)}'
    else:
      move = f'rose {format_percent(treatment, 0, signed=True)}'
    if issue_geos:
      problem = {
          api.ExperimentType.GO_DARK: 'kept spending',
          api.ExperimentType.HEAVY_UP: 'did not increase spend',
      }.get(experiment_type, 'had no campaign spend')
      return [
          f'Treatment daily spend {move} overall, but some treatment geos'
          f' {problem}.',
          f'{plural(len(issue_geos), "treatment geo")} {problem}:'
          f' {name_list(list(issue_geos), 5)}.',
      ]
    sentence = f'Treatment daily spend {move} vs. pretest'
    if control is not None:
      change = format_percent(control, 0, signed=True)
      sentence += ' while control ' + (
          'stayed flat' if _is_zero(change) else f'changed {change}'
      )
    if planned_change is not None:
      if planned_change < 0:
        plan = f'{format_percent(abs(planned_change), 0)} reduction'
      else:
        plan = format_percent(planned_change, 0, signed=True)
      sentence += f' (planned {plan})'
    return [sentence + '.']

  def execution_callout(
      self, icon: str, cells: Sequence[tuple[str, list[str]]],
      unverified: bool,
  ) -> tuple[str, list[str]]:
    """Title and lines of 'Observed spend during the test'.

    Args:
      icon: Status icon of the callout.
      cells: (label prefix, execution lines) per cell.
      unverified: Whether some spend change has no plan to verify against.

    Returns:
      (title, lines).
    """
    lines = []
    for prefix, (first, *rest) in cells:
      lines += [prefix + first, *rest]
    if unverified:
      lines.append(
          'Observed from input spend data; verify against your original test'
          ' plan.'
      )
    return f'{icon} {_EXECUTION_TITLE}', lines

  def totals_framing(
      self, cell: CellResult, multi: bool, totals: tuple[float, float],
      lift: api.Estimate, level: float,
  ) -> tuple[str, str, str]:
    """Title, reading guide and takeaway of the effect totals chart.

    Args:
      cell: Result of the cell.
      multi: Whether the test has several cells.
      totals: Observed and counterfactual treatment totals.
      lift: Incremental conversions estimate.
      level: Confidence level.

    Returns:
      (title, reading guide, takeaway).
    """
    title = f'How many extra {self.kpi} did the campaign drive?'
    if multi:
      title += f' — {cell.label}'
    guide = (
        f'Left: total {self.kpi} in treatment geos during the test, as'
        ' expected without the change (counterfactual) and as observed.'
        f' Right: the difference, i.e. incremental {self.kpi}, with its'
        ' confidence interval. An interval that crosses zero means the'
        ' effect is not statistically significant.'
    )
    expected = (
        'expected had ads kept running'
        if cell.experiment_type == api.ExperimentType.GO_DARK
        else 'expected without the change'
    )
    if not cell.significant:
      ending = (
          '; the interval includes zero, so the effect is not statistically'
          ' significant.'
      )
    else:
      ending = '.'
    observed, counterfactual = totals
    takeaway = (
        f'Treatment geos converted {self.count(observed)} against'
        f' {self.count(counterfactual)} {expected}:'
        f' {self.lift(lift.point_estimate)} incremental {self.kpi}'
        f' ({level:.0%} CI {self.lift(lift.lower_bound)} to'
        f' {self.lift(lift.upper_bound)}){ending}'
    )
    return title, guide, takeaway

  def cooldown_note(
      self, test_effect: tuple[float, float | None, float | None],
      cooldown_effect: float, days: tuple[int, int], dates: str,
      level: float,
  ) -> str:
    """Effect during the test (with its CI) vs. during the cooldown.

    Args:
      test_effect: Effect at the planned test end and its CI bounds.
      cooldown_effect: Effect added during the cooldown.
      days: Planned test days and cooldown days.
      dates: Cooldown dates, e.g. 'May 1 – May 7, 2020'.
      level: Confidence level.

    Returns:
      'Includes ~32.9k extra conversions during the 30-day test (…'.
    """
    point, lower, upper = test_effect
    interval = ''
    if lower is not None and upper is not None:
      interval = ' ({})'.format(CI_LINE.format(
          level=level, lower=self.count(lower), upper=self.count(upper)
      ))
    return (
        f'Includes ~{self.count(point)} extra {self.kpi} during the'
        f' {days[0]}-day test{interval} and ~{self.count(cooldown_effect)}'
        f' delayed {self.kpi} captured in the {days[1]}-day cooldown'
        f' ({dates}).'
    )

  def equation(
      self,
      experiment_type: api.ExperimentType,
      totals: tuple[float, float],
      lift: api.Estimate,
      level: float,
  ) -> str:
    """Equation strip of the Detailed results card.

    Args:
      experiment_type: Experiment type of the cell.
      totals: Observed and counterfactual treatment totals.
      lift: Incremental conversions estimate.
      level: Confidence level.

    Returns:
      For example '921.4k Observed in treatment geos − 888.1k Counterfactual
      (expected) = 33.3k Incremental · 90% CI [12.2k, 36.6k]'.
    """
    observed = f'{self.count(totals[0])} Observed in treatment geos'
    if experiment_type == api.ExperimentType.GO_DARK:
      expr = (
          f'{self.count(totals[1])} Counterfactual (expected had ads kept'
          f' running) − {observed}'
      )
    else:
      expr = f'{observed} − {self.count(totals[1])} Counterfactual (expected)'
    return (
        f'{expr} = {self.count(lift.point_estimate)} Incremental ·'
        f' {level:.0%} CI [{self.count(lift.lower_bound)},'
        f' {self.count(lift.upper_bound)}]'
    )

  def density_framing(
      self,
      kind: str,
      estimate: tuple[float, float, float],
      level: float,
      label: str | None = None,
  ) -> tuple[str, str, str, str]:
    """Title, x-axis title, reading guide and takeaway of a likelihood chart.

    Args:
      kind: 'icpa' (cost per incremental conversion), 'icpd' (incremental
        conversions, or value, per unit of spend) or 'lift' (relative lift).
      estimate: Point estimate and CI bounds in the displayed units.
      level: Confidence level.
      label: Cell label of a multi-cell test, appended to the title.

    Returns:
      (title, x-axis title, reading guide, takeaway).
    """
    point, lower, upper = estimate
    unit = f'{self.currency_symbol}1' if self.currency_symbol else 'unit'
    ci = f'{level:.0%} CI'
    if kind == 'icpa':
      title = 'What did each incremental conversion cost?'
      currency = f' ({self.currency_symbol})' if self.currency_symbol else ''
      x_title = f'Cost per incremental conversion{currency}'
      guide = (
          'Curve: the likely values of the cost per incremental conversion'
          f' (iCPA); shaded: its {ci}; solid line: the point estimate'
      )
      guide += '; green dashed: your target.' if self.target_cpic else '.'
      versus = ''
      if self.target_cpic is not None:
        target = self.efficiency(self.target_cpic)
        if upper <= self.target_cpic:
          versus = f', within your {target} target even in the worst case'
        elif point <= self.target_cpic:
          versus = (
              f', within your {target} target, but its interval reaches above'
              ' it'
          )
        else:
          versus = f', above your {target} target'
      takeaway = (
          f'Most likely {self.efficiency(point)} per incremental conversion'
          f' ({ci} {self.efficiency(lower)}–{self.efficiency(upper)}){versus}.'
      )
    elif kind == 'lift':
      title = 'How large is the lift, and how sure are we?'
      x_title = 'Lift (% of counterfactual)'
      guide = (
          'Curve: the likely values of the percentage lift (incremental'
          f' {self.kpi} as a share of the counterfactual); shaded: its {ci};'
          ' solid line: the point estimate; grey dashed: zero. The cost per'
          ' incremental conversion is shown only when the lift is'
          ' significantly positive.'
      )
      if lower <= 0 <= upper:
        ending = '; the interval includes zero, so no effect can be confirmed.'
      else:
        ending = '.'
      takeaway = (
          f'Most likely {format_percent(point, 1, signed=True)} ({ci}'
          f' {format_percent(lower, 1, signed=True)} to'
          f' {format_percent(upper, 1, signed=True)}){ending}'
      )
    else:
      if self.response_is_value:
        title = 'What did each unit of spend return?'
        x_title = f'Incremental {self.kpi} per {unit} (iROAS)'
        name = 'iROAS'
      else:
        title = 'How many conversions did each unit of spend buy?'
        x_title = f'Incremental conversions per {unit} (iCPD)'
        name = 'iCPD'
      guide = (
          f'Curve: the likely values of {name}; shaded: its {ci}; solid line:'
          ' the point estimate; grey dashed: zero'
      )
      guide += '.' if self.response_is_value or not self.target_cpic else (
          '; green dashed: your target iCPA expressed per unit of spend'
          ' (1 ÷ iCPA).'
      )
      takeaway = f'Most likely {point:.3f} ({ci} {lower:.3f} to {upper:.3f}).'
    if label:
      title += f' — {label}'
    return title, x_title, guide, takeaway


  def equation_text(
      self,
      label: str,
      experiment_type: api.ExperimentType,
      observed: float,
      counterfactual: float,
  ) -> str:
    """'Treatment: Observed 917,512 − counterfactual 883,600 = +33,912 …'."""
    if experiment_type == api.ExperimentType.GO_DARK:
      effect = counterfactual - observed
      expr = (
          f'Counterfactual {format_number(counterfactual)} − observed'
          f' {format_number(observed)}'
      )
    else:
      effect = observed - counterfactual
      expr = (
          f'Observed {format_number(observed)} − counterfactual'
          f' {format_number(counterfactual)}'
      )
    return f'{label}: {expr} = {self.lift(effect)} extra {self.kpi}.'

  def counterfactual_intro(self, cooldown: bool, has_spend: bool) -> str:
    """Intro of the Observed vs. counterfactual card."""
    intro = (
        'Before the test start marker the counterfactual should track observed'
        f' {self.kpi} closely; after it, the gap is the estimated effect.'
    )
    if cooldown:
      intro += (
          ' Shaded days after the planned test end (cooldown) capture delayed'
          f' {self.kpi} and are included in the estimates.'
      )
    if has_spend:
      intro += (
          ' The spend pacing charts check that spend changed as planned in'
          ' treatment geos and stayed at business as usual in control geos.'
      )
    return intro

  def fit_guide(self, cooldown: bool) -> str:
    """Reading guide of the observed vs. counterfactual chart."""
    guide = (
        f'Blue: observed {self.kpi} in treatment geos. Green dashed: the'
        ' counterfactual, i.e. what the model expects without the change, with'
        ' its band. Before "Test start" the lines should overlap; after it,'
        ' the gap is the estimated effect.'
    )
    if cooldown:
      guide += (
          ' Shaded days after the test are the cooldown, still counted for'
          f' delayed {self.kpi}.'
      )
    return guide

  def gap_guide(self, experiment_type: api.ExperimentType) -> str:
    """Reading guide of the daily gap chart."""
    gap = (
        'counterfactual − observed'
        if experiment_type == api.ExperimentType.GO_DARK
        else 'observed − counterfactual'
    )
    return (
        f'Purple: {gap} {self.kpi} per day, with its band. Days whose band'
        ' stays above zero point to an effect; the cumulative chart adds them'
        ' up.'
    )

  def gap_takeaway(
      self, mean: float, days: int, days_above_zero: int | None
  ) -> str:
    """'Daily … averaged +918 …; on 28 of 37 days the band stayed above 0'."""
    average = format_number(mean)
    if mean > 0 and not _is_zero(average):
      average = '+' + average
    text = (
        f'Daily incremental {self.kpi} averaged {average} during the analysis'
        ' window'
    )
    if days_above_zero is not None:
      text += (
          f'; on {days_above_zero} of {days} days the band stayed above zero'
      )
    return text + '.'


  def cumulative_takeaway(
      self, end: datetime.date, lift: api.Estimate, level: float
  ) -> str:
    """Takeaway of the cumulative effect chart."""
    interval = CI_LINE.format(
        level=level, lower=self.lift(lift.lower_bound),
        upper=self.lift(lift.upper_bound),
    )
    return (
        f'By {end:%b} {end.day}, cumulative extra {self.kpi} reached'
        f' {self.lift(lift.point_estimate)} ({interval}).'
    )


DETAILS_TITLE = 'Detailed results'
DETAILS_INTRO = (
    'How the observed and counterfactual totals give the effect, and how'
    ' certain each estimate is ({:.0%} CIs in brackets and in the charts). The'
    ' headline numbers, their intervals and the effect over time are in the'
    ' Executive summary.'
)

COUNTERFACTUAL_TITLE = 'Observed vs. counterfactual'
GAP_TITLE = 'How big was the daily gap?'
SPEND_PACING_TITLE = 'Did spend change as planned?'


def fit_title(experiment_type: api.ExperimentType) -> str:
  """Title of the observed vs. counterfactual chart."""
  if experiment_type == api.ExperimentType.GO_DARK:
    return 'Did treatment geos fall below the expected trend once ads paused?'
  return 'Did treatment geos beat the expected trend after launch?'


SPEND_PACING_GUIDE = (
    'Daily spend of treatment and control geos from the input data, indexed '
    'to their pretest level (100 = business as usual). A go-dark should drop '
    'treatment spend to about 0 and a heavy-up should lift it to the dashed '
    'planned level, while control stays near 100.'
)


CUMULATIVE_TITLE = 'Cumulative effect'


CUMULATIVE_GUIDE = 'The band is the confidence interval.'


CUMULATIVE_ICPD_GUIDE = (
    'iCPD is extra conversions per unit of spend (the statistical estimand '
    'behind iCPA).'
)


REGIONS_TITLE = 'Regions split'
MAP_TITLE = 'Where the test ran'
MAP_GUIDE = (
    'Colours show which geos get the change (treatment), stay as they are '
    '(control) or are left out (excluded). TBR estimates one pooled effect '
    'across all treatment geos, so there is no per-geo lift. Hover a geo for '
    'its pretest volume and stratum.'
)


# TODO: Use the Methodology enum instead of assuming TBR
# once the enum refactor is submitted.
POOLED_EFFECT_NOTE = (
    'TBR estimates one pooled effect across treatment geos, so there is no '
    'per-geo lift. Hover a region for its group and pretest volume.'
)


def date_list(dates: Sequence[datetime.date], empty: str = '') -> str:
  """'2024-01-01, 2024-01-08' (or `empty`)."""
  return ', '.join(f'{d:%Y-%m-%d}' for d in dates) or empty
