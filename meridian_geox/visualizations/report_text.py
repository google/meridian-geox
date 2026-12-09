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
DOCS_EXPERIMENT_TYPES = f'{_DOCS}/types-of-experiments'
DOCS_DATA_QUALITY = f'{_DOCS}/data-validation-and-quality-checks'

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


def short_date(value: datetime.date, *, include_year: bool = False) -> str:
  """Formats a date like `'Apr 1'`, or `'Apr 1, 2020'` when `include_year`."""
  if include_year:
    return f'{value:%b} {value.day}, {value.year}'
  return f'{value:%b} {value.day}'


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


# Digits past which a float carries no more precision.
_MAX_FLOAT_DIGITS = 17


def icpd_digits(value: float, *, min_digits: int = 3) -> int:
  """Picks decimal digits so small non-zero iCPD values do not round to zero."""
  magnitude = abs(value)
  if (
      not math.isfinite(magnitude)
      or magnitude == 0
      or magnitude >= 10.0 ** (-min_digits)
  ):
    return min_digits
  return max(min_digits, min(6, -math.floor(math.log10(magnitude))))


def icpd_pair_digits(
    value: float, target: float, *, meets_target: bool
) -> tuple[int, int]:
  """Returns `(value_digits, target_digits)` for an iCPD next to its target.

  Both start from `icpd_digits`. When `value` misses `target`, digits are added
  until the rounded value prints strictly below the rounded target, so a miss
  never reads as a tie. Only float precision caps this, because
  `meets_target` uses a much finer tolerance than a fixed digit count.

  Args:
    value: Finite cumulative iCPD (or iROAS).
    target: Finite positive target on the same scale.
    meets_target: Whether `value` meets `target`.
  """
  target_digits = icpd_digits(target)
  value_digits = icpd_digits(value, min_digits=target_digits)
  while (
      not meets_target
      and value_digits < _MAX_FLOAT_DIGITS
      and round(value, value_digits) >= round(target, target_digits)
  ):
    if round(value, value_digits) >= target:
      value_digits += 1
    else:
      target_digits += 1
      value_digits = max(value_digits, target_digits)
  return value_digits, target_digits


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


def plural(count: int, noun: str) -> str:
  """Returns `'1 geo'` / `'3 geos'`."""
  word = noun if count == 1 else noun + 's'
  return f'{count:,} {word}'


def name_list(names: Sequence[str], limit: int = 3) -> str:
  """Returns `'A, B, C and 4 more'`."""
  if limit < 1:
    raise ValueError(f'limit must be >= 1, got {limit}.')
  if not names:
    return ''
  shown = ', '.join(names[:limit])
  rest = len(names) - limit
  return f'{shown} and {rest} more' if rest > 0 else shown


def date_list(dates: Sequence[datetime.date], empty: str = '') -> str:
  """'2024-01-01, 2024-01-08' (or `empty`)."""
  return ', '.join(f'{d:%Y-%m-%d}' for d in dates) or empty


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

  def market_spend_check(
      self,
      changes: Sequence[tuple[str, api.ExperimentType, float, Optional[float]]],
      market_bau: float,
      days: int,
      *,
      is_weekly: bool = False,
  ) -> str:
    """Relates non-holdback spend changes (ignoring holdback) to market BAU."""
    if not math.isfinite(market_bau) or market_bau <= 0:
      raise ValueError(
          f'market_bau must be finite and positive, got {market_bau}.'
      )
    dur = duration_label(days, is_weekly=is_weekly)
    prefix = (
        f'The whole market spends about {self.short(market_bau)} over {dur}'
        ' at its recent pace.'
    )
    non_holdback = [
        c for c in changes if c[1] != api.ExperimentType.HOLDBACK
    ]
    if not non_holdback:
      return prefix
    is_single = (
        len(non_holdback) == 1
        and short_label(non_holdback[0][0]) == 'Treatment'
    )
    clauses = []
    for label, experiment_type, amount, _ in non_holdback:
      spend_name = spend_terms(experiment_type).label
      subject = (
          spend_name
          if is_single
          else f'{short_label(label)} {spend_name.lower()}'
      )
      share = format_percent(abs(amount) / market_bau, 0)
      clauses.append(
          f'{subject} of {self.short(abs(amount))} is {share} of it'
      )
    return f'{prefix} {"; ".join(clauses)}.'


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
RECOMMENDED_TITLE = 'Recommended design'
DESIGN_CHECKS_TITLE = 'Design checks and next steps'
DESIGN_REPORT_TITLE = 'GeoX experiment design'
CHANCE_TILE_TITLE = 'Feasibility'
CALENDAR_TITLE = 'When does the test run?'
CHANCE_HELP = (
    'Chance that the test returns a statistically significant result if your'
    ' goals hold, i.e. its power at the effect your goals imply. Assumes'
    ' conversions respond linearly to spend. Anchor the target iCPA (cost per'
    ' incremental conversion) to evidence: your historical iCPA, prior lift'
    ' tests (GeoX or Conversion Lift) or a marketing mix model (MMM), not an'
    ' aspirational goal. A lower iCPA makes the same spend look more powerful'
    ' on paper only.'
)
MDE_HELP = (
    'Smallest relative change in treatment-geo conversions that the design'
    ' detects at the configured power and alpha.'
)
FIT_HELP = (
    'Out-of-sample R² of the counterfactual on held-out pretest periods: how'
    ' closely control geos predict treatment-geo conversions. The design search'
    ' drops candidates below the minimum.'
)
AA_HELP = (
    'A placebo (AA) test on the last pretest periods, when nothing changed: it'
    ' compares treatment and control geos as if the test had run. A high'
    ' p-value is good, since it means no pre-existing difference was found.'
    ' The design search drops candidates that fail it.'
)
SPLIT_HELP = (
    'Number of geos per group. The treatment share of pretest conversions'
    ' includes all design geos (treatment, control, and excluded).'
)
NON_RECOMMENDED_PREFIX = (
    'You selected this option in the comparison below; the recommended design'
    ' is Option 1.'
)
CALENDAR_READING_GUIDE = (
    'One calendar per month; weeks start on Monday. Yellow at the start:'
    ' ramp-up days at the beginning of the test while delivery stabilizes.'
    ' Blue: main test days, when treatment geos change the campaign while'
    ' control geos keep business as usual. Yellow at the end: cooldown days,'
    ' when every geo is back to business as usual while conversions caused'
    ' during the test are still counted. Hover a day for its date and phase.'
)

_SPEND_DEFINITIONS = types.MappingProxyType({
    api.ExperimentType.HOLDBACK: (
        'Holdback: new campaign spend in the treatment geos during the test,'
        ' while ads stay off in control geos. The minimum is the spend that'
        ' buys the minimum detectable effect at your expected cost per'
        ' incremental conversion (MDE × iCPA).'
    ),
    api.ExperimentType.GO_DARK: (
        'Go-dark: business-as-usual (BAU) spend you stop in the treatment geos'
        ' during the test, i.e. their BAU spend × the share paused (100% for a'
        ' full go-dark). It is spend held back, not new budget.'
    ),
    api.ExperimentType.HEAVY_UP: (
        'Heavy-up: extra spend added on top of business-as-usual (BAU) spend in'
        ' the treatment geos during the test, i.e. their BAU spend × the'
        ' planned increase. It is incremental spend, not your total campaign'
        ' budget.'
    ),
    None: (
        'Multi-cell: the size of the spend change summed over cells (campaign'
        ' spend for holdback cells, extra spend for heavy-up cells and paused'
        ' spend for go-dark cells).'
    ),
})


def _plural(count: int, singular: str) -> str:
  return f'{count} {singular}' if count == 1 else f'{count} {singular}s'


def spend_definition(
    experiment_type: Optional[api.ExperimentType],
) -> tuple[str, str]:
  """Returns `(title, explanation)` defining spend for an experiment type."""
  return spend_terms(experiment_type).label, _SPEND_DEFINITIONS[experiment_type]


def chance_tier(chance: float) -> str:
  """Returns `'high'`, `'medium'`, or `'low'` for a probability in `[0, 1]`."""
  if not math.isfinite(chance):
    raise ValueError(f'chance must be finite, got {chance}.')
  if chance >= 0.8:
    return 'high'
  if chance >= 0.5:
    return 'medium'
  return 'low'


def duration_label(days: int, is_weekly: bool = False) -> str:
  """Formats an experiment duration as weeks (when weekly) or days."""
  if is_weekly and days > 0 and days % 7 == 0:
    return _plural(days // 7, 'week')
  return _plural(days, 'day')


def _duration_modifier(days: int, is_weekly: bool = False) -> str:
  """Formats a duration as a modifier, e.g. `'30-day'`, `'4-week'`."""
  return (
      duration_label(days, is_weekly=is_weekly).rstrip('s').replace(' ', '-')
  )


def day_date(value: datetime.date) -> str:
  """Formats a date with weekday, e.g. `'Wed, Apr 1, 2020'`."""
  return f'{value:%a}, {value:%b} {value.day}, {value:%Y}'


def _day_range(start: datetime.date, end: datetime.date) -> str:
  """Formats a weekday date range, omitting the first year when shared."""
  if start.year == end.year:
    return f'{start:%a}, {start:%b} {start.day} – {day_date(end)}'
  return f'{day_date(start)} – {day_date(end)}'


def method_summary(
    methodology: api.Methodology, assignment_rule: api.GeoAssignmentRule
) -> str:
  """Formats methodology and geo assignment rule for a header chip."""
  rule = assignment_rule.name.replace('_', ' ').capitalize()
  return f'{methodology.name} · {rule}'


def schedule_takeaway(
    *,
    duration_days: int,
    ramp_days: int = 0,
    cooldown_days: int = 0,
    pretest: Optional[tuple[datetime.date, datetime.date]] = None,
    start: Optional[datetime.date] = None,
    is_weekly: bool = False,
) -> str:
  """Formats the test schedule summary shown under or instead of a calendar."""
  parts: list[str] = []
  test_label = 'main test' if ramp_days > 0 else 'test'
  for name, offset, length, weekly in (
      ('ramp-up', 0, ramp_days, False),
      (test_label, ramp_days, duration_days - ramp_days, is_weekly),
      ('cooldown', duration_days, cooldown_days, False),
  ):
    if length <= 0:
      continue
    dur = duration_label(length, is_weekly=weekly)
    if start is not None:
      phase_start = start + datetime.timedelta(days=offset)
      phase_end = phase_start + datetime.timedelta(days=length - 1)
      parts.append(
          f'{name[0].upper()}{name[1:]}:'
          f' {_day_range(phase_start, phase_end)} ({dur})'
      )
    else:
      parts.append(f'{name}: {dur}')
  if start is not None:
    if pretest is not None:
      parts.append(f'Pretest data: {date_range(*pretest)}')
    return '\n'.join(parts)
  sentences: list[str] = []
  if parts:
    joined = '; '.join(parts)
    sentences.append(joined[0].upper() + joined[1:] + '.')
  if pretest is not None:
    sentences.append(f'Pretest data: {date_range(*pretest)}.')
  sentences.append('Pass test_start to plot the dated launch calendar.')
  return ' '.join(sentences)


def goals_chip_value(
    *,
    target_mde: Optional[float],
    target_budget: Optional[float],
    target_cpic: Optional[float],
    currency_symbol: str = '',
) -> str:
  """Formats active design goals for the header `Goals` chip."""
  parts: list[str] = []
  if target_mde is not None:
    parts.append(f'MDE ≤ {format_percent(target_mde)}')
  if target_budget is not None:
    parts.append(f'budget ≤ {short_money(target_budget, currency_symbol)}')
  if target_cpic is not None:
    parts.append(
        f'target iCPA {format_money(target_cpic, currency_symbol, 2)}'
    )
  return ', '.join(parts)


def national_budget_note(
    budget: float,
    treatment_spend: float,
    share: float,
    chance: float,
    currency_symbol: str = '',
) -> str:
  """Explains the power loss if a holdback budget goal is spent nationally."""
  return (
      'Enter the spend planned for the treatment geos only. If'
      f' {short_money(budget, currency_symbol)} were a national budget, only'
      f' about {short_money(treatment_spend, currency_symbol)} would run in'
      f' the treatment geos ({format_percent(share, 0)} of conversions), for a'
      f' {chance_text(chance)} chance of a conclusive result.'
  )


def how_test_isolates(
    n_treatment: int,
    n_control: int,
    share: Optional[float],
    duration_days: int,
    *,
    is_weekly: bool = False,
) -> tuple[str, str]:
  """Returns the two plain-language methodology overview paragraphs."""
  share_text = (
      f', {format_percent(share, 0)} of baseline volume'
      if share is not None and math.isfinite(share)
      else ''
  )
  para_1 = (
      'This study divides your market into matched treatment'
      f' ({_plural(n_treatment, "region")}{share_text}) and control'
      f' ({_plural(n_control, "region")}) groups whose historical conversion'
      ' trends move together.'
  )
  window_phrase = 'during the test window'
  if duration_days > 0:
    window_phrase = (
        f'over the {_duration_modifier(duration_days, is_weekly=is_weekly)}'
        ' test window'
    )
  para_2 = (
      'Pre-test validation confirms that the control group closely tracks'
      ' treatment regions with no pre-existing bias, so comparing the two'
      f' groups {window_phrase} isolates true incremental lift from seasonality'
      ' and market-wide shifts.'
  )
  return para_1, para_2


def launch_plan_steps(
    *,
    cell_actions: Sequence[
        tuple[str, api.ExperimentType, int, float, Optional[float]]
    ],
    n_control: int,
    duration_days: int,
    ramp_days: int = 0,
    cooldown_days: int = 0,
    start: Optional[datetime.date] = None,
    chance: Optional[float] = None,
    currency_symbol: str = '',
    is_weekly: bool = False,
    readout_step: Optional[str] = None,
) -> tuple[str, ...]:
  """Returns launch steps; `readout_step` overrides default (`''` omits)."""
  multi = len(cell_actions) > 1
  ctrl_label = _plural(n_control, 'control region')
  steps: list[str] = []
  for label, experiment_type, n_geos, amount, planned_change in cell_actions:
    trt_label = _plural(n_geos, 'treatment region')
    money = short_money(abs(amount), currency_symbol)
    pct = change_percent(planned_change)
    if experiment_type == api.ExperimentType.GO_DARK:
      pct_clause = f', {pct} of BAU' if pct else ''
      action = (
          f'Pause campaign spend in the {trt_label} (about {money}{pct_clause})'
          f' while keeping normal spend in the {ctrl_label}.'
      )
    elif experiment_type == api.ExperimentType.HEAVY_UP:
      pct_clause = f' by {pct}' if pct else ''
      action = (
          f'Increase campaign spend in the {trt_label}{pct_clause} (about'
          f' +{money}) while keeping normal spend in the {ctrl_label}.'
      )
    else:
      only = '' if multi else 'only '
      action = (
          f'Deliver the campaign {only}in the {trt_label} (about {money}'
          f' planned spend) and hold back the {ctrl_label}.'
      )
    steps.append(f'{short_label(label)}: {action}' if multi else action)

  dur_text = (
      duration_label(duration_days, is_weekly=is_weekly)
      if duration_days > 0
      else ''
  )
  if start is not None and duration_days > 0:
    test_end = start + datetime.timedelta(days=duration_days - 1)
    ramp_text = ''
    if ramp_days > 0:
      ramp_end = day_date(start + datetime.timedelta(days=ramp_days - 1))
      ramp_text = f', including a {ramp_days}-day ramp-up to {ramp_end}'
    timing = (
        f'Run the test from {day_date(start)} to {day_date(test_end)}'
        f' ({dur_text}{ramp_text})'
    )
    if cooldown_days > 0:
      cooldown_end = test_end + datetime.timedelta(days=cooldown_days)
      timing += (
          f', followed by a {cooldown_days}-day cooldown to'
          f' {day_date(cooldown_end)}'
      )
  elif dur_text:
    ramp_text = (
        f', including a {ramp_days}-day ramp-up' if ramp_days > 0 else ''
    )
    modifier = _duration_modifier(duration_days, is_weekly=is_weekly)
    timing = f'Run the {modifier} test window{ramp_text}'
    if cooldown_days > 0:
      timing += f', followed by a {cooldown_days}-day cooldown'
  else:
    timing = 'Run the test window'
  timing += (
      '. Hold the regional split steady without running other geo-specific'
      ' promotions'
  )
  if cooldown_days > 0:
    timing += ', then return all regions to business-as-usual for the cooldown'
  steps.append(timing + '.')

  if chance is not None and chance < 0.8:
    steps.append(
        'To increase the chance of a clear readout before launch, consider a'
        ' larger spend change, a longer test window, or relaxing your'
        ' statistical thresholds.'
    )
  if readout_step is None:
    readout_step = (
        'After the test window finishes, review the post-test analysis'
        ' readout to confirm incremental conversions and efficiency.'
    )
  if readout_step:
    steps.append(readout_step)
  return tuple(steps)


_CI_LINE = '{level:.0%} CI: {lower} – {upper}'

_MAX_ISSUE_GEO_NAMES = 5
_STATUS_ICONS = types.MappingProxyType({True: '✓', False: '⚠', None: ''})
SPEND_PACING_TITLE = 'How did spend behave during the test?'
CUMULATIVE_TITLE = 'Cumulative effect'
REGIONS_SPLIT_TITLE = 'Regions split'
ANALYSIS_GEO_MAP_TITLE = 'Where did the test run?'
_MAX_DISPLAY_DATES = 10


def cumulative_lift_title(is_interim: bool) -> str:
  """Returns the question title for the cumulative lift chart."""
  if is_interim:
    return 'Is the result conclusive yet?'
  return 'Is the result conclusive?'


def cumulative_efficiency_title(has_target: bool) -> str:
  """Returns the question title for the cumulative efficiency chart."""
  if has_target:
    return 'Is efficiency on target?'
  return 'How has efficiency evolved?'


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


def _date_banner(prefix: str, dates: Sequence[datetime.date]) -> str:
  if not dates:
    return ''
  formatted = [f'{d:%Y-%m-%d}' for d in dates]
  return f'{prefix}{format_name_sample(formatted, _MAX_DISPLAY_DATES)}'


def outlier_dates_warning(
    dates: Sequence[datetime.date],
    *,
    excluded: bool | None = None,
) -> str:
  """Returns the data-quality warning banner for flagged outlier dates."""
  if excluded is None:
    prefix = 'Outlier dates flagged by analysis data quality checks: '
  elif excluded:
    prefix = (
        'Outlier dates flagged by analysis data quality checks'
        ' (excluded automatically): '
    )
  else:
    prefix = (
        'Outlier dates flagged by analysis data quality checks'
        ' (not excluded from analysis): '
    )
  return _date_banner(prefix, dates)


def excluded_dates_note(dates: Sequence[datetime.date]) -> str:
  """Returns the exclusion banner for dates dropped from the analysis."""
  return _date_banner('Excluded dates: ', dates)


def geo_map_takeaway(
    cells: Sequence[
        tuple[str, int, Optional[float], Optional[str], Optional[float]]
    ],
    n_control: int,
    *,
    kpi: str = 'conversions',
) -> str:
  """Returns the takeaway summary under the analysis regions-split map."""
  parts: list[str] = []
  for label, n_geos, share, largest_geo, largest_share in cells:
    name = short_label(label)
    geo_desc = (
        f'1 geo ({largest_geo})'
        if n_geos == 1 and largest_geo
        else _plural(n_geos, 'geo')
    )
    part = f'{name}: {geo_desc}'
    if share is not None and math.isfinite(share):
      part += f' with {format_percent(share, 0)} of pretest {kpi}'
      if (
          n_geos != 1
          and largest_geo
          and largest_share is not None
          and math.isfinite(largest_share)
      ):
        part += (
            f' (largest, {largest_geo}, is'
            f' {format_percent(largest_share, 0)} of the group)'
        )
    parts.append(part)
  parts.append(_plural(n_control, 'control geo'))
  return '; '.join(parts) + '.'


def _spend_move(observed_change: float) -> str:
  """Returns the spend movement verb phrase for a finite `observed_change`."""
  abs_pct = format_percent(abs(observed_change), 0)
  if _is_zero(abs_pct):
    return 'stayed flat (0%)'
  if observed_change < 0:
    return f'fell {abs_pct}'
  return f'rose {format_percent(observed_change, 0, signed=True)}'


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
        had no positive pretest spend to compare against; non-finite values are
        treated as `None`.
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
    if observed_change is not None and not math.isfinite(observed_change):
      observed_change = None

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
      move = _spend_move(observed_change)
      return (
          f'⚠ Treatment spend {move} {comparison}, but'
          f' {len(issue_geos)} {noun} {problem}: {sample}.'
      )

    if observed_change is None:
      return 'Treatment geos had no pretest spend to compare against.'

    move = _spend_move(observed_change)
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

  @property
  def per_spend_unit(self) -> str:
    """Plain-language spend denominator (`'per $1'` or `'per unit spend'`)."""
    if self.currency_symbol:
      return f'per {self.currency_symbol}1'
    return 'per unit spend'

  def target_icpd_label(
      self, target_cpic: float, *, digits: Optional[int] = None
  ) -> str:
    """Returns the target reference-line label on the cumulative iCPD chart.

    Args:
      target_cpic: Finite positive target iCPA (or `1 / target iROAS`).
      digits: Decimal digits for the target iCPD. Defaults to `icpd_digits`;
        pass the takeaway's target digits from `icpd_pair_digits` so the line
        and the takeaway show the same number.
    """
    target_icpd = 1.0 / target_cpic
    if digits is None:
      digits = icpd_digits(target_icpd)
    icpd_text = format_number(target_icpd, digits)
    if self.response_is_value:
      return f'Target iROAS = {icpd_text}'
    cpic_text = format_money(
        target_cpic,
        self.currency_symbol,
        icpd_digits(target_cpic, min_digits=2),
    )
    return f'Target iCPA {cpic_text} = {icpd_text} {self.per_spend_unit}'

  def cumulative_lift_guide(self, cooldown: bool) -> str:
    """Returns the reading guide for the cumulative lift chart."""
    guide = (
        f'Purple: running total of incremental {self.kpi} from the start of'
        ' the test, with its confidence band. Once the entire band stays clear'
        ' of zero, the cumulative effect is statistically significant.'
    )
    if cooldown:
      units = self._plural_unit(2)
      guide += (
          f' Shaded {units} after the test are the cooldown, still included in'
          ' the running total.'
      )
    return guide

  def cumulative_lift_takeaway(
      self,
      *,
      final_date: datetime.date,
      final_lift: float,
      direction: Optional[int],
      conclusive_since: Optional[datetime.date] = None,
      include_year: bool = False,
      is_interim: bool = False,
  ) -> str:
    """Returns the takeaway sentence under the cumulative lift chart.

    Args:
      final_date: Last analysed date in the window.
      final_lift: Cumulative incremental KPI at `final_date`.
      direction: Side of zero of the final confidence band: `1` above, `-1`
        below, `0` including zero, or `None` when the band is unavailable.
      conclusive_since: Start of the trailing run where the band stayed on the
        `direction` side of zero. Defaults to `final_date`.
      include_year: Whether dates show the year (windows crossing a new year).
      is_interim: Whether the test is still running, so a band that includes
        zero may still clear it.
    """
    end = short_date(final_date, include_year=include_year)
    if direction in (1, -1):
      since = short_date(
          final_date if conclusive_since is None else conclusive_since,
          include_year=include_year,
      )
      side, verdict = (
          ('above', 'conclusive')
          if direction == 1
          else ('below', 'conclusively negative')
      )
      return (
          f'The band has stayed {side} zero since {since}: the cumulative'
          f' effect is {verdict}.'
      )
    if direction == 0 and is_interim:
      return (
          f'The band still includes zero on {end}: the cumulative effect is not'
          ' yet conclusive.'
      )
    if direction == 0:
      return (
          f'The band includes zero on {end}: the cumulative effect is'
          ' inconclusive.'
      )
    return (
        f'By {end}, cumulative incremental {self.kpi} reached'
        f' {self.lift(final_lift)}.'
    )

  def cumulative_efficiency_guide(
      self, *, has_target: bool, cooldown: bool
  ) -> str:
    """Returns the reading guide for the cumulative efficiency chart."""
    per_unit = self.per_spend_unit
    if self.response_is_value:
      guide = (
          f'Purple: cumulative incremental {self.kpi} {per_unit} (iROAS) over'
          ' time, with its confidence band. Higher is more efficient.'
      )
      if has_target:
        guide += ' The dashed horizontal line shows your target iROAS.'
    else:
      guide = (
          f'Purple: cumulative incremental {self.kpi} {per_unit} (iCPD) over'
          ' time, with its confidence band. Higher is more efficient because'
          ' iCPA = 1 ÷ iCPD.'
      )
      if has_target:
        guide += (
            ' The dashed horizontal line shows the iCPD implied by your target'
            ' iCPA.'
        )
    if cooldown:
      units = self._plural_unit(2)
      guide += (
          f' Shaded {units} after the test are the cooldown, still included in'
          ' the cumulative estimate.'
      )
    return guide

  def cumulative_efficiency_takeaway(
      self,
      final_icpd: float,
      *,
      target_icpd: Optional[float] = None,
      meets_target: Optional[bool] = None,
  ) -> str:
    """Returns the takeaway sentence under the cumulative efficiency chart.

    iROAS is already a return per unit of spend, so it is shown without the
    `per_spend_unit` denominator that iCPD needs.

    Args:
      final_icpd: Finite cumulative iCPD (or iROAS) at the end of the window.
      target_icpd: Target on the same scale (`1 / target_cpic`), if set.
      meets_target: Whether `final_icpd` meets `target_icpd`. Set together with
        `target_icpd`, as in `report_data.CumulativeEfficiencySummary`.
    """
    if self.response_is_value:
      metric, unit = 'Cumulative iROAS', ''
    else:
      metric, unit = 'Cumulative iCPD', f' {self.per_spend_unit}'
    if target_icpd is not None and meets_target is not None:
      value_digits, target_digits = icpd_pair_digits(
          final_icpd, target_icpd, meets_target=meets_target
      )
      value = format_number(final_icpd, value_digits)
      target = format_number(target_icpd, target_digits)
      comparison = 'at or above' if meets_target else 'below'
      if self.response_is_value:
        return f'{metric} is {value}, {comparison} your {target} target iROAS.'
      return (
          f'{metric} is {value}{unit}, {comparison} the {target} that your'
          ' target iCPA implies.'
      )
    value = format_number(final_icpd, icpd_digits(final_icpd))
    implied_icpa = 1.0 / final_icpd if final_icpd > 0 else math.inf
    if not self.response_is_value and math.isfinite(implied_icpa):
      icpa = format_money(
          implied_icpa,
          self.currency_symbol,
          icpd_digits(implied_icpa, min_digits=2),
      )
      return f'{metric} is {value}{unit} (implied iCPA: {icpa}).'
    return f'{metric} is {value}{unit}.'

  def _regions_split_note(
      self,
      methodology: Optional[api.Methodology],
      multi_cell: bool,
      has_pretest_data: bool,
      *,
      treatment_scope: str,
      hover_noun: str,
      has_hover: bool = True,
  ) -> str:
    """Formats the shared pooled-effect and hover copy for Regions split."""
    subject = methodology.name if methodology is not None else 'The experiment'
    scope = 'per treatment group' if multi_cell else treatment_scope
    note = (
        f'{subject} estimates one pooled effect {scope}, so there is no'
        ' per-geo lift.'
    )
    if not has_hover:
      return note
    suffix = f' and pretest {self.kpi}' if has_pretest_data else ''
    return f'{note} Hover a {hover_noun} for its group{suffix}.'

  def regions_split_intro(
      self,
      *,
      methodology: Optional[api.Methodology] = None,
      multi_cell: bool = False,
      has_map: bool = True,
      has_pretest_data: bool = True,
  ) -> str:
    """Returns the intro callout for the Regions split card."""
    return self._regions_split_note(
        methodology,
        multi_cell,
        has_pretest_data,
        treatment_scope='across treatment geos',
        hover_noun='region',
        has_hover=has_map,
    )

  def regions_split_guide(
      self,
      *,
      methodology: Optional[api.Methodology] = None,
      multi_cell: bool = False,
      has_pretest_data: bool = True,
  ) -> str:
    """Returns the reading guide for the analysis regions-split map."""
    prefix = (
        'Colours show which geos get the change (treatment), stay as they are'
        ' (control) or are left out (excluded). '
    )
    return prefix + self._regions_split_note(
        methodology,
        multi_cell,
        has_pretest_data,
        treatment_scope='across all treatment geos',
        hover_noun='geo',
    )


# --------------------------------------------------------------------------
# Pretest data quality card.
# --------------------------------------------------------------------------

QUALITY_TITLE = 'Pretest data quality'
USABLE_GEOS_TITLE = 'Which geos have usable data?'
TRACKING_GAPS_TITLE = 'Are there tracking gaps?'
UNUSUAL_WEEKS_TITLE = 'Which geo-weeks behave unusually?'
FLAGGED_TABLE_TITLE = 'Flagged geos and dates'
FLAGGED_TABLE_HEADERS = ('Type', 'Geo or date', 'Finding', 'Status')
GEO_ROW_TYPE = 'Geo'
DATE_ROW_TYPE = 'Date'

# Legend labels of the geo statuses on the usable-data map.
HAS_DATA_LABEL = 'Has data'
FLAGGED_LABEL = 'Flagged by quality checks'
NO_CONVERSIONS_LABEL = 'No conversions'
USER_EXCLUDED_LABEL = 'Excluded by you'

FLAGGED_GEOS_NOTE = 'Geos flagged by data quality checks: {}'
FLAGGED_DATES_NOTE = 'Outlier dates flagged by data quality checks: {}'
USER_EXCLUDED_GEOS_NOTE = 'User-excluded geos: {}'
EXCLUDED_DATES_NOTE = 'Dates excluded from the design: {}'

FLAGGED_GEO_FINDING = (
    'Spend but no conversions in the pretest, so the geo cannot inform the'
    ' counterfactual.'
)
EMPTY_GEO_FINDING = 'No conversions at all in the pretest.'
AUTO_EXCLUDED_STATUS = 'Excluded automatically'
NOT_EXCLUDED_STATUS = 'Flagged, not excluded'
SUGGESTED_STATUS = 'Suggested'
QUALITY_TABLE_NOTE = (
    'The data quality checks run before the design search and, by default,'
    ' exclude what they flag.'
)
SUGGESTION_LEAD = (
    'To exclude the suggested items, keep your other settings and use'
)
COPY_CONSTRAINTS_LABEL = 'Copy geox.Constraints()'

USABLE_GEOS_GUIDE = (
    'Blue: geos with pretest data. Amber: flagged by the data quality checks'
    ' (spend without conversions). Red: no conversions at all. Grey: excluded'
    ' by you. Any flagged geos or geos without conversions are listed in a'
    ' table below.'
)
TRACKING_GAPS_GUIDE = (
    'Weekly conversions of the largest geos and of the geos with empty or'
    ' unusual weeks. Pink cells marked 0 are weeks without any conversion,'
    ' often a tracking gap. Such geos make the model unstable and are'
    ' candidates for exclusion.'
)
UNUSUAL_WEEKS_GUIDE = (
    "Each cell compares a geo's weekly conversions with what its typical level"
    " and the weekly pattern across geos predict, in units of the geo's usual"
    ' deviation (a robust z-score). Dark red or blue cells (|z| > 3) are'
    ' unusual weeks worth checking or excluding.'
)


def _period_unit(is_weekly: bool) -> str:
  """'week' for weekly data, else 'day'."""
  return 'week' if is_weekly else 'day'


def unusual_periods_title(is_weekly: bool) -> str:
  """'Were there unusual days in the pretest?' (or weeks for weekly data)."""
  return f'Were there unusual {_period_unit(is_weekly)}s in the pretest?'


def totals_guide(is_weekly: bool) -> str:
  """Reading guide of the pretest totals chart."""
  cadence = 'Weekly' if is_weekly else 'Daily'
  return (
      f'{cadence} totals over the geos that the data quality checks see. Red'
      ' dots: dates flagged as outliers by the data quality checks or excluded'
      ' from the design.'
  )


def flagged_date_finding(is_weekly: bool) -> str:
  """Finding of a flagged date in the flagged geos and dates table."""
  return (
      'Total conversions far from the pretest trend (leave-one-out gap above'
      f' Q3 + 3 × IQR of all {_period_unit(is_weekly)}s).'
  )


def usable_geos_takeaway(
    n_geos: int, n_flagged: int, n_empty: int, n_user_excluded: int
) -> str:
  """How many geos have usable data, and why the others don't."""
  n_usable = n_geos - n_flagged - n_empty - n_user_excluded
  if n_usable == n_geos:
    return f'All {n_geos:,} geos have usable pretest data.'
  issues = ', '.join(
      f'{count:,} {issue}'
      for count, issue in (
          (n_flagged, 'flagged by the quality checks'),
          (n_empty, 'without conversions'),
          (n_user_excluded, 'excluded by you'),
      )
      if count
  )
  verb = 'has' if n_usable == 1 else 'have'
  return f'{n_usable:,} of {n_geos:,} geos {verb} usable data; {issues}.'


def unusual_periods_takeaway(
    dates: Sequence[datetime.date], is_weekly: bool
) -> str:
  """How many pretest dates were flagged or excluded, and why that helps."""
  unit = _period_unit(is_weekly)
  if not dates:
    return f'No pretest {unit}s were flagged or excluded.'
  pronoun = 'it' if len(dates) == 1 else 'them'
  if len({date.year for date in dates}) > 1:
    labels = [f'{date:%b} {date.day}, {date.year}' for date in dates]
  else:
    labels = [f'{date:%b} {date.day}' for date in dates]
  shown = name_list(labels)
  return (
      f'{plural(len(dates), f"pretest {unit}")} flagged or excluded ({shown});'
      f' leaving {pronoun} out keeps the model from learning one-off spikes or'
      ' drops.'
  )


def tracking_gaps_takeaway(names: Sequence[str], n_excluded: int) -> str:
  """How many geos miss whole weeks of conversions, and what to do."""
  if not names:
    return 'Every geo has conversions in every pretest week.'
  n_geos = len(names)
  subject = f"{plural(n_geos, 'geo')} {'has' if n_geos == 1 else 'have'}"
  if n_excluded <= 0:
    pronoun = 'it' if n_geos == 1 else 'them'
    advice = f'check {pronoun} before the test'
  elif n_excluded < n_geos:
    remaining = n_geos - n_excluded
    others = 'the other one' if remaining == 1 else f'the other {remaining:,}'
    advice = f'{n_excluded:,} already excluded, check {others} before the test'
  else:
    advice = 'already excluded' if n_geos == 1 else 'all already excluded'
  return (
      f'{subject} weeks without any conversion ({name_list(list(names), 4)}),'
      f' often a tracking gap; {advice}.'
  )


_MAX_UNUSUAL_GEO_NAMES = 3
_DEFAULT_MAX_CONVERSIONS_PERCENT = 0.3


def unusual_weeks_takeaway(n_weeks: int, names: Sequence[str]) -> str:
  """How many geo-weeks are unusual, and in which geos most often."""
  if n_weeks <= 0:
    return (
        'No geo-week deviates strongly (|z| > 3) from what its geo and week'
        ' predict.'
    )
  if not names:
    verb = 'deviates' if n_weeks == 1 else 'deviate'
    return f"{plural(n_weeks, 'geo-week')} {verb} strongly (|z| > 3)."
  if n_weeks == 1:
    return f'1 geo-week deviates strongly (|z| > 3), in {names[0]}.'
  if len(names) == 1:
    return (
        f"{plural(n_weeks, 'geo-week')} deviate strongly (|z| > 3), all in"
        f' {names[0]}.'
    )
  if len(names) <= _MAX_UNUSUAL_GEO_NAMES:
    shown = ', '.join(names)
    return (
        f"{plural(n_weeks, 'geo-week')} deviate strongly (|z| > 3), in"
        f' {shown}.'
    )
  shown = ', '.join(names[:_MAX_UNUSUAL_GEO_NAMES])
  return (
      f"{plural(n_weeks, 'geo-week')} deviate strongly (|z| > 3), most often"
      f' in {shown}.'
  )


def _format_budget(budget: api.Budget) -> str:
  """Python code for a `geox.Budget(...)` value."""
  if budget.budget is not None:
    return f'geox.Budget(budget={budget.budget!r})'
  return f'geox.Budget(budget_pct={budget.budget_pct!r})'


def constraints_snippet(
    geos: Sequence[str],
    dates: Sequence[datetime.date],
    existing: api.Constraints | None = None,
) -> str:
  """Python code for `geox.Constraints` that excludes `geos` and `dates`.

  Geo IDs are written with `repr`, so the code is valid for any ID. When
  `existing` is provided, its non-default `included_control_geos`,
  `budget_constraint`, and `max_conversions_percent` are preserved.

  Args:
    geos: Geos to exclude.
    dates: Dates to exclude.
    existing: Optional existing constraints whose other settings to preserve.

  Returns:
    The code, e.g. `geox.Constraints(excluded_geos={'650'})`.
  """
  args = []
  if geos:
    geo_set = ', '.join(repr(geo) for geo in geos)
    args.append(f'excluded_geos={{{geo_set}}}')
  if dates:
    date_set = ', '.join(f"pd.Timestamp('{date:%Y-%m-%d}')" for date in dates)
    args.append(f'excluded_dates={{{date_set}}}')
  if existing is not None:
    if existing.included_control_geos:
      control_set = ', '.join(
          repr(geo) for geo in sorted(existing.included_control_geos)
      )
      args.append(f'included_control_geos={{{control_set}}}')
    bc = existing.budget_constraint
    if isinstance(bc, api.Budget):
      args.append(f'budget_constraint={_format_budget(bc)}')
    elif bc:
      items = ', '.join(
          f'{cell!r}: {_format_budget(budget)}'
          for cell, budget in sorted(bc.items())
      )
      args.append(f'budget_constraint={{{items}}}')
    if existing.max_conversions_percent != _DEFAULT_MAX_CONVERSIONS_PERCENT:
      args.append(
          f'max_conversions_percent={existing.max_conversions_percent!r}'
      )
  return f"geox.Constraints({', '.join(args)})"
