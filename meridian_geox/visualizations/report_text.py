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

CHANCE_LEGEND = 'High ≥ 80% · Medium 50–80% · Low < 50%'


def _non_finite(value: Optional[float]) -> str:
  """'n/a' for a missing or NaN value, '∞' or '-∞' for an infinite one."""
  if value is None or math.isnan(value):
    return 'n/a'
  return '∞' if value > 0 else '-∞'


def _is_zero(text: str) -> bool:
  """Whether a formatted number shows only zeros (so it gets no sign)."""
  return not any(c in '123456789' for c in text)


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


def _sign(value: float, text: str, signed: bool) -> str:
  """Returns `'-'`, `'+'` (when `signed` and positive), or `''`."""
  if _is_zero(text):
    return ''
  if value < 0:
    return '-'
  return '+' if signed and value > 0 else ''


def format_number(
    value: Optional[float], digits: int = 0, signed: bool = False
) -> str:
  """Formats a number with thousands separators."""
  if value is None or not math.isfinite(value):
    return _non_finite(value)
  text = f'{abs(value):,.{digits}f}'
  return _sign(value, text, signed) + text


def format_money(
    value: Optional[float],
    currency_symbol: str = '',
    digits: int = 0,
    signed: bool = False,
) -> str:
  """Formats a monetary value with an optional currency symbol."""
  if value is None or not math.isfinite(value):
    return _non_finite(value)
  text = f'{abs(value):,.{digits}f}'
  return f'{_sign(value, text, signed)}{currency_symbol}{text}'


def format_percent(
    value: Optional[float], digits: int = 1, signed: bool = False
) -> str:
  """Formats a fraction (0.05) as a percentage (5.0%)."""
  if value is None or not math.isfinite(value):
    return _non_finite(value)
  text = f'{abs(value) * 100:,.{digits}f}%'
  return _sign(value, text, signed) + text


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

_CI_LINE = '{level:.0%} CI: {lower} – {upper}'

_MAX_ISSUE_GEO_NAMES = 5
_STATUS_ICONS = types.MappingProxyType({True: '✓', False: '⚠', None: ''})
SPEND_PACING_TITLE = 'How did spend behave during the test?'


def fit_title(experiment_type: api.ExperimentType) -> str:
  """Returns the question title for the observed vs. counterfactual chart."""
  if experiment_type == api.ExperimentType.GO_DARK:
    return 'Did treatment geos fall below the expected trend once ads paused?'
  return 'Did treatment geos beat the expected trend after launch?'


def _cadence(period_unit: str) -> str:
  return 'weekly' if period_unit == 'week' else 'daily'


def gap_title(period_unit: str = 'day') -> str:
  """Returns the question title for the pointwise gap chart."""
  return f'How big was the {_cadence(period_unit)} gap?'


def format_name_sample(names: Sequence[str], max_items: int = 5) -> str:
  """Formats up to `max_items` names with a trailing `and N more` suffix."""
  if len(names) <= max_items:
    return ', '.join(names)
  shown = ', '.join(names[:max_items])
  return f'{shown}, and {len(names) - max_items} more'


@dataclasses.dataclass(frozen=True)
class AnalysisText:
  """Number formats and narrative copy for GeoX analysis report cards.

  Attributes:
    response_is_value: Whether conversions represent monetary value.
    currency_symbol: Symbol prefixed to monetary values (e.g. `'$'`).
    period_unit: Singular period unit (`'day'` or `'week'`).
  """

  response_is_value: bool = False
  currency_symbol: str = ''
  period_unit: str = 'day'

  @property
  def kpi(self) -> str:
    """Plain-language KPI name (`'conversions'` or `'conversion value'`)."""
    return 'conversion value' if self.response_is_value else 'conversions'

  def _plural_unit(self, count: int) -> str:
    return self.period_unit if count == 1 else f'{self.period_unit}s'

  def _cadence(self) -> str:
    return _cadence(self.period_unit).capitalize()

  def _approx(self, value: float) -> str:
    formatted = self.count(value)
    if formatted.startswith('-'):
      return f'about {formatted}'
    return f'~{formatted}'

  def count(self, value: Optional[float]) -> str:
    """Formats a compact count or monetary value (e.g. `'32.5k'`, `'$1.5k'`)."""
    return short_money(
        value, self.currency_symbol if self.response_is_value else ''
    )

  def lift(self, value: Optional[float], signed: bool = True) -> str:
    """Formats incremental conversions (or monetary value when value-mode)."""
    if self.response_is_value:
      return format_money(value, self.currency_symbol, signed=signed)
    return format_number(value, signed=signed)

  def cooldown_note(
      self,
      test_effect: tuple[float, Optional[float], Optional[float]],
      cooldown_effect: float,
      periods: tuple[int, int],
      dates: str,
      level: float,
  ) -> str:
    """Summarizes incremental effect during the planned test vs. cooldown.

    Args:
      test_effect: `(point, lower, upper)` cumulative effect at planned end.
      cooldown_effect: Effect added during the cooldown window.
      periods: `(planned_test_periods, cooldown_periods)` in `period_unit`.
      dates: Formatted cooldown date span, e.g. `'May 1 – May 7, 2020'`.
      level: Confidence level in `(0, 1)`.

    Returns:
      One sentence describing the test vs. cooldown split.
    """
    point, lower, upper = test_effect
    interval = ''
    if lower is not None and upper is not None:
      interval = ' ({})'.format(
          _CI_LINE.format(
              level=level,
              lower=self.count(lower),
              upper=self.count(upper),
          )
      )
    return (
        f'Includes {self._approx(point)} extra {self.kpi} during the'
        f' {periods[0]}-{self.period_unit} test{interval} and'
        f' {self._approx(cooldown_effect)} delayed {self.kpi} captured in the'
        f' {periods[1]}-{self.period_unit} cooldown ({dates}).'
    )

  def counterfactual_intro(
      self,
      cooldown: bool,
      has_spend: bool,
      cooldown_notes: Sequence[str] = (),
  ) -> str:
    """Returns the intro callout for the Observed vs. counterfactual card."""
    parts = [
        'Before the Test start marker the counterfactual should track observed'
        f' {self.kpi} closely; after it, the gap is the estimated effect.'
    ]
    if cooldown:
      units = self._plural_unit(2)
      parts.append(
          f'Shaded {units} after the planned test end (Cooldown) capture'
          f' delayed {self.kpi} and are included in the estimates.'
      )
    parts.extend(note for note in cooldown_notes if note)
    if has_spend:
      parts.append(
          'The spend pacing charts show observed'
          f' {self._cadence().lower()} spend in treatment and control geos.'
      )
    return ' '.join(parts)

  def fit_guide(self, cooldown: bool) -> str:
    """Returns the reading guide for the observed vs. counterfactual chart."""
    guide = (
        f'Blue: observed {self.kpi} in treatment geos. Green dashed: the'
        ' counterfactual, i.e. what the model expects without the change, with'
        ' its band. Before "Test start" the lines should overlap; after it,'
        ' the gap is the estimated effect.'
    )
    if cooldown:
      units = self._plural_unit(2)
      guide += (
          f' Shaded {units} after the test are the cooldown, still counted for'
          f' delayed {self.kpi}.'
      )
    return guide

  def fit_takeaway(
      self,
      experiment_type: api.ExperimentType,
      observed: float,
      counterfactual: float,
      observed_periods: int,
  ) -> str:
    """Returns the takeaway sentence under the trajectory chart."""
    if experiment_type == api.ExperimentType.GO_DARK:
      effect = counterfactual - observed
      expected = 'expected had ads kept running'
    else:
      effect = observed - counterfactual
      expected = 'expected without the change'
    units = self._plural_unit(observed_periods)
    if (
        math.isfinite(observed)
        and math.isfinite(counterfactual)
        and counterfactual > 0
    ):
      rel_diff = (observed - counterfactual) / counterfactual
      return (
          f'Over the {observed_periods} analysed {units}, treatment geos'
          f' converted {format_percent(rel_diff, 1, signed=True)} versus the'
          f' counterfactual ({expected}): the effect is {self.lift(effect)}'
          f' {self.kpi}.'
      )
    verb = 'was' if self.response_is_value else 'were'
    return (
        f'Over the {observed_periods} analysed {units}, observed {self.kpi}'
        f' {verb} {self.lift(observed, signed=False)} versus counterfactual'
        f' {self.lift(counterfactual, signed=False)} ({expected}): the effect'
        f' is {self.lift(effect)} {self.kpi}.'
    )

  def gap_guide(self, experiment_type: api.ExperimentType) -> str:
    """Returns the reading guide for the pointwise gap chart."""
    gap = (
        'counterfactual − observed'
        if experiment_type == api.ExperimentType.GO_DARK
        else 'observed − counterfactual'
    )
    units_cap = self._plural_unit(2).capitalize()
    return (
        f'Purple: {gap} {self.kpi} per {self.period_unit}, with its band.'
        f' {units_cap} whose band stays above zero point to an effect; the'
        ' cumulative chart adds them up.'
    )

  def gap_takeaway(
      self, mean: float, periods: int, periods_above_zero: Optional[int]
  ) -> str:
    """Returns the takeaway sentence under the pointwise gap chart."""
    text = (
        f'{self._cadence()} incremental {self.kpi} averaged {self.lift(mean)}'
        ' during the analysis window'
    )
    if periods_above_zero is not None:
      units = self._plural_unit(periods)
      text += (
          f'; on {periods_above_zero} of {periods} {units} the band stayed'
          ' above zero'
      )
    return text + '.'

  def spend_pacing_guide(self) -> str:
    """Returns the reading guide for the spend pacing chart."""
    return (
        f'{self._cadence()} spend of treatment and control geos from the input'
        ' data, indexed to their pretest level (100 = business as usual). A'
        ' go-dark should drop treatment spend to about 0 and a heavy-up should'
        ' lift it to the dashed planned level, while control stays near 100.'
        ' For holdback tests, compare the observed spend shift against your'
        ' original campaign budget.'
    )

  def spend_pacing_takeaway(
      self,
      experiment_type: api.ExperimentType,
      *,
      observed_change: Optional[float],
      planned_change: Optional[float],
      status: Optional[bool],
      issue_geos: Sequence[str],
      has_control_baseline: bool = True,
  ) -> str:
    """Returns the takeaway sentence under a cell's spend pacing chart.

    Args:
      experiment_type: Experiment type of the cell.
      observed_change: Treatment spend shift relative to control (or pretest
        when `has_control_baseline` is `False`), or `None` when treatment geos
        had no positive pretest spend to compare against.
      planned_change: Planned relative spend change (e.g. `-1.0` for go-dark,
        `+0.5` for heavy-up), or `None` when the experiment type has no plan.
      status: Check outcome (`True` pass, `False` warn, `None` when the check
        could not be judged).
      issue_geos: Sorted display names of flagged treatment geos.
      has_control_baseline: Whether control geos had a positive pretest spend
        baseline for difference-in-differences framing.

    Returns:
      One-sentence spend pacing takeaway.
    """
    if observed_change is not None:
      abs_pct = format_percent(abs(observed_change), 0)
      if _is_zero(abs_pct):
        move = 'stayed flat (0%)'
      elif observed_change < 0:
        move = f'fell {abs_pct}'
      else:
        move = f'rose {format_percent(observed_change, 0, signed=True)}'
    else:
      move = ''

    comparison = (
        'relative to control' if has_control_baseline else 'vs. pretest'
    )

    if issue_geos:
      problem = {
          api.ExperimentType.GO_DARK: 'kept spending',
          api.ExperimentType.HEAVY_UP: 'did not increase spend',
      }.get(experiment_type, 'had no campaign spend')
      noun = 'treatment geo' if len(issue_geos) == 1 else 'treatment geos'
      sample = format_name_sample(issue_geos, max_items=_MAX_ISSUE_GEO_NAMES)
      if observed_change is None:
        return f'⚠ {len(issue_geos)} {noun} {problem}: {sample}.'
      return (
          f'⚠ Treatment spend {move} {comparison}, but'
          f' {len(issue_geos)} {noun} {problem}: {sample}.'
      )

    if observed_change is None:
      return 'Treatment geos had no pretest spend to compare against.'

    icon = _STATUS_ICONS[status]
    prefix = f'{icon} ' if icon else ''
    if (
        experiment_type == api.ExperimentType.GO_DARK
        and planned_change == -1.0
        and status
    ):
      return f'✓ Treatment spend {move}, as a go-dark requires.'
    if plan := change_percent(planned_change, signed=True):
      return f'{prefix}Treatment spend {move} {comparison} (planned {plan}).'
    return (
        f'{prefix}Treatment spend {move} {comparison} while the campaign ran.'
    )
