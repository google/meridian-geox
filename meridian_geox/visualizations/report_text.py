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

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import datetime
import enum
import math
import types
import typing
from typing import Literal, NamedTuple, Optional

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
DOCS_INTRO_TO_ANALYSIS = f'{_DOCS}/analysis-outputs'
DOCS_TROUBLESHOOTING = f'{_DOCS}/troubleshooting'
DOCS_GLOSSARY_CPIC = (
    f'{_DOCS}/glossary#cost_per_incremental_conversion_cpic'
)

CHANCE_LEGEND = 'High ≥ 80% · Medium 50–80% · Low < 50%'


def _non_finite(value: Optional[float]) -> str:
  """'n/a' for a missing or NaN value, '∞' or '-∞' for an infinite one."""
  if value is None or math.isnan(value):
    return 'n/a'
  return '∞' if value > 0 else '-∞'


def _is_zero(text: str) -> bool:
  """Whether a formatted number shows only zeros ('n/a' and '∞' do not)."""
  return '0' in text and not any(c in '123456789' for c in text)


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


def threshold_number(
    value: Optional[float], threshold: float, digits: int = 2
) -> str:
  """Like format_number, but never rounds a value below `threshold` onto it."""
  if value is None or not math.isfinite(value):
    return _non_finite(value)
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


def efficiency_pair_digits(
    value: float,
    target: float,
    *,
    meets_target: bool,
    higher_is_better: bool,
    min_digits: int = 2,
) -> tuple[int, int]:
  """Returns `(value_digits, target_digits)` for an iCPA or iROAS by its target.

  Both start at `min_digits`. When `value` misses `target`, digits are added
  until the rounded value prints on the missing side of the rounded target
  (above it for an iCPA, below it for an iROAS), so a miss never reads as a
  tie or a pass, e.g. '$1.004' against a '$1.00' target. Only float precision
  caps this, as in `icpd_pair_digits`.

  Args:
    value: Finite iCPA (or iROAS).
    target: Finite positive target on the same scale.
    meets_target: Whether `value` meets `target`.
    higher_is_better: True for an iROAS, False for an iCPA.
    min_digits: Decimals shown when the rounded values already disagree.
  """
  # Compare on a scale where higher is better, as for an iCPD.
  sign = 1.0 if higher_is_better else -1.0
  signed_value, signed_target = sign * value, sign * target
  value_digits = target_digits = min_digits
  while (
      not meets_target
      and value_digits < _MAX_FLOAT_DIGITS
      and round(signed_value, value_digits)
      >= round(signed_target, target_digits)
  ):
    if round(signed_value, value_digits) >= signed_target:
      value_digits += 1
    else:
      target_digits += 1
      value_digits = max(value_digits, target_digits)
  return value_digits, target_digits


# Feasibility band thresholds and float tolerance, shared with design_charts.
CHANCE_HIGH = 0.8
CHANCE_MEDIUM = 0.5
CHANCE_TOL = 1e-9
CHANCE_HIGH_CUT = CHANCE_HIGH - CHANCE_TOL
CHANCE_MEDIUM_CUT = CHANCE_MEDIUM - CHANCE_TOL
# One unit of the 2nd decimal of a percent (0.01 percentage points).
_CHANCE_CLAMP_STEP = 1e-4


def chance_text(chance: Optional[float]) -> str:
  """Chance as a percent ('64%') that never rounds onto the 50% or 80% band.

  Values within `CHANCE_TOL` of a band threshold format at the threshold
  ('80%' / '50%'), matching `chance_tier`. Values strictly below the cutoff add
  up to two decimal digits while rounding would reach the band (0.796 ->
  '79.6%') and clamp to 0.01 percentage points below it ('79.99%' / '49.99%')
  when two decimals would still round onto the threshold.

  Args:
    chance: Probability in [0, 1], or None/NaN if unknown.

  Returns:
    The formatted percent, or 'n/a' if unknown.
  """
  if chance is None or not math.isfinite(chance):
    return _non_finite(chance)
  for threshold, cutoff in (
      (CHANCE_MEDIUM, CHANCE_MEDIUM_CUT),
      (CHANCE_HIGH, CHANCE_HIGH_CUT),
  ):
    if cutoff <= chance < threshold:
      return format_percent(threshold, 0)
    if chance < cutoff:
      digits = 0
      while (
          digits < 2
          and float(f'{chance * 100:.{digits}f}') >= threshold * 100
      ):
        digits += 1
      if digits == 2 and float(f'{chance * 100:.2f}') >= threshold * 100:
        return format_percent(threshold - _CHANCE_CLAMP_STEP, 2)
      if digits > 0:
        return format_percent(chance, digits)
  return format_percent(chance, 0)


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
          f'Spending your {self.short(budget)} budget goal at a CpIC of'
          f' {value} gives a {pct} chance of a statistically'
          ' significant result.'
      )
    if not has_target_cpic:
      return (
          f'At the planned spend and a CpIC of {value}, the chance of a'
          f' statistically significant result is {pct}.'
      )
    return (
        f'If each incremental conversion costs your target CpIC of {value},'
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

  def candidate_spend_cell(
      self,
      changes: Sequence[tuple[str, api.ExperimentType, float, Optional[float]]],
      total_spend: float,
  ) -> str:
    """Formats a candidate's spend summary for the ranked candidates table."""
    if len(changes) > 1 or (
        changes
        and changes[0][1]
        in (api.ExperimentType.HEAVY_UP, api.ExperimentType.GO_DARK)
    ):
      parts = []
      for _, et, amount, planned in changes:
        if not math.isfinite(amount):
          parts.append(self.short(amount))
          continue
        sign = '-' if amount < 0 or et == api.ExperimentType.GO_DARK else '+'
        money = self.short(abs(amount))
        pct = change_percent(planned, signed=True)
        pct_text = f' ({pct})' if pct else ''
        prefix = '' if _is_zero(money) else sign
        parts.append(f'{prefix}{money}{pct_text}')
      return ' · '.join(parts)
    return self.short(total_spend)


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


def _chance_basis(has_budget: bool, has_target_cpic: bool) -> str:
  """What spend or iCPA assumption the conclusive-chance calculation uses."""
  if has_budget:
    return 'at your budget goal'
  if has_target_cpic:
    return 'at your target CpIC'
  return 'at the planned spend'


def chance_detail(
    chance: float, has_budget: bool, has_target_cpic: bool
) -> str:
  """Detail line of the Feasibility tile."""
  basis = _chance_basis(has_budget, has_target_cpic)
  return f'{chance_text(chance)} chance {basis}'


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
MDE_SPEND_FORMULA = '= {} incremental conversions (MDE) × {} CpIC'

RECOMMENDED_SUBTITLE = (
    'Which design to run, why, and whether it meets your goals.'
)
RECOMMENDED_TITLE = 'Recommended design'
EXECUTIVE_VISUALS_TITLE = 'Where the test runs and what it can detect'
EXECUTIVE_VISUALS_INTRO = (
    'Matched treatment and control regions run side by side while the'
    ' sensitivity curve shows the smallest campaign lift this design can'
    ' reliably confirm.'
)
GEO_MAP_TITLE = 'Where does the test run?'
SENSITIVITY_TITLE = 'What lift size can this test reliably detect?'
DESIGN_CHECKS_TITLE = 'Design checks and next steps'
CANDIDATE_DETAILS_TITLE = 'Candidate details and export'
CANDIDATES_TABLE_TITLE = 'All candidate designs (ranked)'
SHOW_ALL_GEOS_SUMMARY = 'Show all geos'
COPY_DESIGN_ID_LABEL = 'Copy design ID'
GEOS_CSV_LABEL = 'Geos CSV'
TARGETING_CSV_LABEL = 'Targeting CSV'
DESIGN_REPORT_TITLE = 'GeoX experiment design'
CHANCE_TILE_TITLE = 'Feasibility'
CALENDAR_TITLE = 'When does the test run?'
_ICPA_ANCHOR_GUIDANCE = (
    'Anchor the target cost per incremental conversion, CpIC (= 1 / iROAS'
    ' for sales; = iCPA for orders), to evidence: your historical CpIC, prior'
    ' lift tests (GeoX or Conversion Lift) or a marketing mix model (MMM), not'
    ' an aspirational goal. A lower CpIC makes the same spend look more'
    ' powerful on paper only.'
)
_DIMINISHING_RETURNS_NOTE = (
    'Extra spend usually converts less efficiently than average spend'
    ' (diminishing returns), so plan for a CpIC above your historical average.'
)
CHANCE_HELP = (
    'Chance that the test returns a statistically significant result if your'
    ' goals hold, i.e. its power at the effect your goals imply. Assumes'
    f' conversions respond linearly to spend. {_ICPA_ANCHOR_GUIDANCE}'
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
        ' incremental conversion (MDE × CpIC).'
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


def chance_tier(chance: float) -> Literal['high', 'medium', 'low']:
  """Returns `'high'`, `'medium'`, or `'low'` for a probability in `[0, 1]`.

  Values within `CHANCE_TOL` below 0.8 or 0.5 count as that band, matching
  `chance_text` and the Power Simulator.

  Args:
    chance: Finite detection probability in `[0, 1]`.
  """
  if not math.isfinite(chance):
    raise ValueError(f'chance must be finite, got {chance}.')
  if chance >= CHANCE_HIGH_CUT:
    return 'high'
  if chance >= CHANCE_MEDIUM_CUT:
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
        f'target CpIC {format_money(target_cpic, currency_symbol, 2)}'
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

  if (
      chance is not None
      and math.isfinite(chance)
      and chance_tier(chance) != 'high'
  ):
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


def roster_note(name: str, rank: int) -> str:
  """Context note above the per-candidate geo roster table."""
  if rank == 1:
    return f'Showing {name}. Pick another option below to see its geos.'
  return f'Showing {name}. The recommended design is Option 1.'


def roster_title(name: str) -> str:
  """Heading for one candidate's collapsible geo roster table."""
  return f'Geo roster of {name}'


def chance_cell(chance: Optional[float]) -> str:
  """Formats feasibility tier and percentage for a candidate table cell."""
  if chance is None or not math.isfinite(chance):
    return 'n/a'
  return f'{chance_tier(chance).capitalize()} · {chance_text(chance)}'


def candidate_goals_status(
    meets_mde: Optional[bool],
    meets_budget: Optional[bool],
    meets_cpic: Optional[bool],
) -> str:
  """Summarizes goal status for a candidate table row."""
  checks = (
      ('MDE', meets_mde),
      ('budget', meets_budget),
      ('CpIC', meets_cpic),
  )
  if all(met is None for _, met in checks):
    return ''
  missed = [name for name, met in checks if met is not None and not met]
  if not missed:
    return 'Meets goals'
  return 'Misses ' + ' & '.join(missed)


def candidates_table_description(
    *, has_chance: bool, has_targeting: bool
) -> str:
  """Footer glossary explaining columns and export buttons on Card 5."""
  parts: list[str] = []
  if has_chance:
    parts.append('Chance: probability of a conclusive result at your goals.')
  parts.append(
      'Copy design ID: copies the full design ID to pick this design in your'
      ' notebook.'
  )
  parts.append('Geos CSV: one row per geo with its group and stratum.')
  if has_targeting:
    parts.append(
        'Targeting CSV: your targeting map rows for each geo with its group;'
        ' filter by group before uploading to your ad platform.'
    )
  return ' '.join(parts)


def sensitivity_pair_digits(
    mde: float,
    target_mde: Optional[float] = None,
    *,
    meets_mde: Optional[bool] = None,
) -> int:
  """Returns percent digits for an MDE/goal pair so a miss never looks tied."""
  digits = 1
  if (
      target_mde is not None
      and 0 < target_mde < math.inf
      and math.isfinite(mde)
  ):
    met = (mde <= target_mde) if meets_mde is None else meets_mde
    while (
        not met
        and digits < 4
        and mde > target_mde
        and format_percent(mde, digits) == format_percent(target_mde, digits)
    ):
      digits += 1
  return digits


def sensitivity_takeaway(
    mde: float,
    target_power: float,
    target_mde: Optional[float] = None,
    meets_mde: Optional[bool] = None,
) -> str:
  """Returns the takeaway sentence under the detection sensitivity curve."""
  has_goal = target_mde is not None and 0 < target_mde < math.inf
  digits = sensitivity_pair_digits(mde, target_mde, meets_mde=meets_mde)
  base = (
      f'Reliably confirms lifts of {format_percent(mde, digits)} or larger'
      f' ({format_percent(target_power, 0)} chance)'
  )
  if not has_goal:
    return base + '.'
  met = (mde <= target_mde) if meets_mde is None else meets_mde
  verb = 'meeting' if met else 'missing'
  return (
      f'{base}, {verb} your {format_percent(target_mde, digits)}'
      ' sensitivity goal.'
  )


def geo_map_reading_guide(*, has_pretest_data: bool = True) -> str:
  """Returns the reading guide for the design geo-assignment map."""
  suffix = ' and pretest conversions' if has_pretest_data else ''
  return (
      'Colours show which geos get the change (treatment), stay as they are'
      ' (control) or are left out (excluded). The experiment estimates one'
      ' pooled effect per treatment group, so there is no per-geo lift. Hover a'
      f' geo for its group{suffix}.'
  )


def sensitivity_reading_guide(
    mde: float,
    target_power: float,
    target_mde: Optional[float] = None,
    meets_mde: Optional[bool] = None,
) -> str:
  """Returns the plain-language reading guide for the sensitivity curve."""
  digits = sensitivity_pair_digits(mde, target_mde, meets_mde=meets_mde)
  return (
      'The blue curve shows how likely this geo test is to confirm a true'
      ' campaign lift of each size. Once the lift reaches'
      f' {format_percent(mde, digits)} or higher (inside the green ≥'
      f' {format_percent(target_power, 0)} zone), the test is well-powered to'
      ' separate ad impact from everyday market variation.'
  )


_CI_LINE = '{level:.0%} CI: {lower} – {upper}'

_MAX_ISSUE_GEO_NAMES = 5
# Relative tolerance of efficiency target checks, as in report_data.
_GOAL_REL_TOL = 1e-9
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


def _issue_problem(experiment_type: api.ExperimentType) -> str:
  """What flagged treatment geos did wrong, e.g. 'kept spending'."""
  return {
      api.ExperimentType.GO_DARK: 'kept spending',
      api.ExperimentType.HEAVY_UP: 'did not increase spend',
  }.get(experiment_type, 'had no campaign spend')


def _spend_move(observed_change: float) -> str:
  """Returns the spend movement verb phrase for a finite `observed_change`."""
  abs_pct = format_percent(abs(observed_change), 0)
  if _is_zero(abs_pct):
    return 'stayed flat (0%)'
  if observed_change < 0:
    return f'fell {abs_pct}'
  return f'rose {format_percent(observed_change, 0, signed=True)}'


# --------------------------------------------------------------------------
# Analysis readout.
# --------------------------------------------------------------------------

ANALYSIS_REPORT_TITLE = 'GeoX experiment analysis'
EXECUTIVE_SUMMARY_TITLE = 'Executive summary'
DETAILS_TITLE = 'Detailed results'
DETAILS_INTRO = (
    'How the observed and counterfactual totals give the effect, and how'
    ' certain each estimate is ({:.0%} CIs in brackets and in the charts). The'
    ' headline numbers and their intervals are in the Executive summary.'
)


INCOMPLETE_NOTE = (
    'The analysis window covers {observed} of the {planned} planned test'
    ' {unit}. Re-run analyze() with analysis_end_date on or after'
    ' {rerun_from:%Y-%m-%d} for the full result.'
)
IMPLIED_SPEND_DETAIL = 'implied by the estimates, no interval'
EFFICIENCY_NOT_ESTIMABLE = 'needs a significant lift'
# A significant lift with a negative iCPD has no meaningful iCPA.
EFFICIENCY_NEEDS_POSITIVE_ICPD = 'needs a positive iCPD'
ESTIMATES_TOGGLE = 'Show confidence intervals and p-values'
ESTIMATES_NOTE = 'Key metrics first.'
EXECUTION_TITLE = 'Observed spend during the test'
UNVERIFIED_SPEND_NOTE = (
    'Observed from input spend data; verify against your original test plan.'
)
_REVIEW_STEP = (
    'Review the estimate and the checks below before using this result for'
    ' budget decisions or MMM calibration.'
)
_DETECT_STEP = (
    'plan a larger spend change, longer test, or more treatment regions to'
    ' detect smaller effects.'
)


class Effect(enum.Enum):
  """What a cell's lift estimate and its confidence interval (CI) show.

  MIXED: the CI excludes zero but the p-value is not significant.
  """

  LIFT = 'lift'
  DECREASE = 'decrease'
  OUTSIDE_CI = 'outside CI'
  INCONCLUSIVE = 'inconclusive'
  MIXED = 'mixed'


# Effects to review before use (the v3 'NEEDS REVIEW' verdict).
REVIEW_EFFECTS = frozenset({Effect.DECREASE, Effect.OUTSIDE_CI})
# Detail of the extra conversions tile, by effect ('{} {}': the analysed
# periods and their unit, e.g. '37' and 'days').
EXTRA_DETAIL = types.MappingProxyType({
    Effect.LIFT: 'over {count} analysed {unit}',
    Effect.DECREASE: 'significant decrease',
    Effect.OUTSIDE_CI: 'outside its confidence interval',
})
NOT_SIGNIFICANT_DETAIL = 'not statistically significant'
LIFT_DETAIL = 'vs. expected without the change'
GO_DARK_LIFT_DETAIL = 'share of treatment-geo {} driven by ads'


@dataclasses.dataclass(frozen=True)
class _ValueText:
  """Wording that depends on whether conversions are monetary value.

  The KPI name itself is `AnalysisText.kpi`.

  Attributes:
    label: Efficiency label, 'iCPA' or 'iROAS'.
    efficiency_name: Efficiency name in sentences, e.g. 'incremental CPA'.
    efficiency_metric: Name of the efficiency row of the estimates table.
    efficiency_tile: Title of the efficiency tile.
    formula: Efficiency definition; '{spend}' takes the spend term.
    icpd_metric: Name of the iCPD row of the estimates table.
    icpd_metric_no_icpa: Name of the iCPD row when the iCPA is not
      estimable, without the 'iCPA = 1 / iCPD' hint.
    how: 'How many' or 'How much', for the effect totals chart title.
    totals_verb: Verb for the observed total, e.g. 'converted'.
  """

  label: str
  efficiency_name: str
  efficiency_metric: str
  efficiency_tile: str
  formula: str
  icpd_metric: str
  icpd_metric_no_icpa: str
  how: str
  totals_verb: str


_IROAS_METRIC = 'iROAS (incremental conversion value per unit of spend)'
_VALUE_TEXT: Mapping[bool, _ValueText] = types.MappingProxyType({
    False: _ValueText(
        label='iCPA', efficiency_name='incremental CPA',
        efficiency_metric='iCPA (cost per incremental conversion)',
        efficiency_tile='Cost per extra conversion',
        formula='iCPA = {spend} ÷ extra conversions.',
        icpd_metric=(
            'iCPD (incremental conversions per unit of spend; iCPA = 1 / iCPD)'
        ),
        icpd_metric_no_icpa='iCPD (incremental conversions per unit of spend)',
        how='How many',
        totals_verb='converted',
    ),
    True: _ValueText(
        label='iROAS', efficiency_name='incremental ROAS',
        efficiency_metric=_IROAS_METRIC,
        efficiency_tile='Return per unit of spend',
        formula='iROAS = incremental conversion value ÷ {spend}.',
        icpd_metric=_IROAS_METRIC,
        icpd_metric_no_icpa=_IROAS_METRIC,
        how='How much',
        totals_verb='generated',
    ),
})


def ci_line(
    level: float, lower: float, upper: float, fmt: Callable[[float], str]
) -> str:
  """'90% CI: 600 – 1.4k'; a one-sided CI reads '90% CI: at least 600'."""
  # Only a one-sided CI (an unbounded side in its own direction).
  if upper == math.inf and math.isfinite(lower):
    return f'{level:.0%} CI: at least {fmt(lower)}'
  if lower == -math.inf and math.isfinite(upper):
    return f'{level:.0%} CI: at most {fmt(upper)}'
  return _CI_LINE.format(level=level, lower=fmt(lower), upper=fmt(upper))


def _expected(experiment_type: api.ExperimentType | None) -> str:
  """How the counterfactual reads: 'expected without the change'."""
  if experiment_type == api.ExperimentType.GO_DARK:
    return 'expected had ads kept running'
  return 'expected without the change'


# The Detailed results likelihood charts: cost per incremental conversion,
# incremental conversions (or value) per unit of spend, and relative lift.
DensityKind = Literal['icpa', 'icpd', 'lift']
_DENSITY_KINDS = typing.get_args(DensityKind)


def _check_density_kind(kind: str) -> None:
  if kind not in _DENSITY_KINDS:
    raise ValueError(f'kind must be one of {_DENSITY_KINDS}, got {kind!r}.')


def _finite(value: float | None) -> float | None:
  """`value`, or None when it is missing or not finite."""
  return value if value is not None and math.isfinite(value) else None


def _progress(
    days: tuple[int, int], weekly: bool
) -> tuple[int, int, str]:
  """(done, planned, unit) of an interim readout, in weeks when weekly."""
  done, planned = days
  if weekly and done % 7 == 0 and planned % 7 == 0:
    return done // 7, planned // 7, 'week'
  return done, planned, 'day'


@dataclasses.dataclass(frozen=True)
class CellResult:
  """What the Executive summary says about one cell.

  Attributes:
    label: Cell label, e.g. 'Treatment 1'.
    experiment_type: Experiment type of the cell.
    effect: What the lift estimate and its CI show.
    lift: Incremental conversions (or value).
    percent_upper: Upper CI bound of the relative lift.
    efficiency: iCPA (iROAS) point, or None when not meaningful.
    anomaly: Whether spend did not change as the experiment type requires.
  """

  label: str
  experiment_type: api.ExperimentType
  effect: Effect
  lift: float
  percent_upper: float
  efficiency: float | None
  anomaly: bool = False


@dataclasses.dataclass(frozen=True)
class AnalysisText:
  """Number formats and narrative copy for GeoX analysis report cards.

  Attributes:
    response_is_value: Whether conversions represent monetary value.
    currency_symbol: Symbol prefixed to monetary values (e.g. `'$'`).
    period_unit: Singular period unit (`'day'` or `'week'`).
    target_cpic: Target iCPA (cost per incremental conversion), if any; in
      value mode the target iROAS is `1 / target_cpic`.
  """

  response_is_value: bool = False
  currency_symbol: str = ''
  period_unit: str = 'day'
  target_cpic: float | None = None

  @property
  def kpi(self) -> str:
    """Plain-language KPI name (`'conversions'` or `'conversion value'`)."""
    return 'conversion value' if self.response_is_value else 'conversions'

  def _plural_unit(self, count: int) -> str:
    return self.period_unit if count == 1 else f'{self.period_unit}s'

  def _cadence(self) -> str:
    return _cadence(self.period_unit).capitalize()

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
    test = self._about(point, f'extra {self.kpi}')
    cooldown = f'{periods[1]}-{self.period_unit} cooldown ({dates})'
    if cooldown_effect < 0 and not _is_zero(self.count(cooldown_effect)):
      less = 'less' if self.response_is_value else 'fewer'
      after = f'~{self.count(-cooldown_effect)} {less} {self.kpi} in'
    else:
      after = f'~{self.count(cooldown_effect)} delayed {self.kpi} captured in'
    return (
        f'Includes {test} during the {periods[0]}-{self.period_unit}'
        f' test{interval} and {after} the {cooldown}.'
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
    else:
      effect = observed - counterfactual
    expected = _expected(experiment_type)
    units = self._plural_unit(observed_periods)
    if (
        math.isfinite(observed)
        and math.isfinite(counterfactual)
        and counterfactual > 0
    ):
      rel_diff = (observed - counterfactual) / counterfactual
      rel = format_percent(rel_diff, 1, signed=True)
      clause = (
          f'treatment-geo {self.kpi} was {rel}'
          if self.response_is_value
          else f'treatment geos converted {rel}'
      )
      return (
          f'Over the {observed_periods} analysed {units}, {clause} versus the'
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
      problem = _issue_problem(experiment_type)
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

  def test_objective(
      self,
      experiment_types: Sequence[api.ExperimentType],
      counts: tuple[int, int],
      start: datetime.date,
      days: tuple[int, int],
      cooldown_days: int = 0,
  ) -> str:
    """Test objective shown above the Executive summary.

    Args:
      experiment_types: Experiment type of each cell.
      counts: Numbers of treatment and control geos.
      start: First test day.
      days: Calendar test days covered by the analysis window and planned
        test days (as in `banner` and `verdict_tile`).
      cooldown_days: Calendar cooldown days after the planned end.

    Returns:
      'Test objective: Measure incremental conversions from a 30-day …'.

    Raises:
      ValueError: If `experiment_types` is empty.
    """
    if not experiment_types:
      raise ValueError('test_objective() needs at least one cell.')
    test_days, planned_days = days
    weekly = self.period_unit == 'week'
    if len(experiment_types) == 1:
      test = spend_terms(experiment_types[0]).type_label.lower() + ' test'
    else:
      test = f'{len(experiment_types)}-cell geo test'
    planned_end = start + datetime.timedelta(days=planned_days - 1)
    period = date_range(start, planned_end)
    if test_days < planned_days:
      done, planned, unit = _progress(days, weekly)
      period += f'; interim readout, {unit} {done} of {planned}'
    elif cooldown_days > 0:
      period += f' + {_duration_modifier(cooldown_days, weekly)} cooldown'
    return (
        f'Test objective: Measure incremental {self.kpi} from a'
        f' {_duration_modifier(planned_days, weekly)} {test} ({period}) across'
        f' {counts[0]} treatment and {counts[1]} control regions.'
    )

  @property
  def words(self) -> _ValueText:
    """Wording of the conversions (or conversion value) mode."""
    return _VALUE_TEXT[self.response_is_value]

  def short(self, value: float | None) -> str:
    """Compact monetary value, e.g. '$1.2k'."""
    return short_money(value, self.currency_symbol)

  def efficiency(self, value: float, digits: int = 2) -> str:
    """Formats an iCPA (money) or iROAS (ratio)."""
    if self.response_is_value:
      return format_number(value, digits)
    return format_money(value, self.currency_symbol, digits)

  def formula(self, experiment_type: api.ExperimentType | None) -> str:
    """'iCPA = campaign spend ÷ extra conversions.' (None: multi-cell)."""
    spend = spend_terms(experiment_type).label.lower()
    return self.words.formula.format(spend=spend)

  def _target_efficiency(self) -> float | None:
    """Target iCPA, or target iROAS (`1 / target_cpic`) in value mode."""
    if self.target_cpic is None:
      return None
    return 1 / self.target_cpic if self.response_is_value else self.target_cpic

  def meets_target(self, value: float) -> bool | None:
    """Whether an iCPA (iROAS) meets the target (None: no check).

    As in `report_data.cumulative_efficiency_summary`, the target is the iCPA
    `target_cpic`, or the iROAS `1 / target_cpic` in value mode, compared
    within a relative float tolerance.

    Args:
      value: iCPA, or iROAS in value mode.

    Returns:
      Whether `value` meets the target, or None without a target or for NaN.
    """
    target = self._target_efficiency()
    if target is None or math.isnan(value):
      return None
    if self.response_is_value:
      return value >= target * (1 - _GOAL_REL_TOL)
    return value <= target * (1 + _GOAL_REL_TOL)

  def _pair_digits(self, value: float) -> tuple[int, int]:
    """Decimals of an iCPA (iROAS) and its target next to each other."""
    target = self._target_efficiency()
    met = self.meets_target(value)
    if target is None or met is None or not math.isfinite(value):
      return 2, 2
    return efficiency_pair_digits(
        value, target, meets_target=met,
        higher_is_better=self.response_is_value,
    )

  def efficiency_vs_target(self, value: float) -> str:
    """Formats an iCPA (iROAS) shown next to its target.

    Like `efficiency`, with more decimals when 2 would make a missed target
    read as met or tied (for example '$1.004' against a '$1.00' target).

    Args:
      value: iCPA, or iROAS in value mode.

    Returns:
      The formatted value.
    """
    return self.efficiency(value, self._pair_digits(value)[0])

  def target_phrase(self, value: float) -> str:
    """'within your $1.00 target' (or '' without a target).

    The target gets the decimals that `efficiency_vs_target(value)` needs.

    Args:
      value: iCPA, or iROAS in value mode.

    Returns:
      The phrase, or '' without a target.
    """
    met = self.meets_target(value)
    target = self._target_efficiency()
    if met is None or target is None:
      return ''
    if self.response_is_value:
      where = 'at or above' if met else 'below'
    else:
      where = 'within' if met else 'above'
    digits = self._pair_digits(value)[1]
    return f'{where} your {self.efficiency(target, digits)} target'

  def incomplete_note(
      self, observed: int, planned: int, rerun_from: datetime.date
  ) -> str:
    """Note that the analysis window ends before the planned test does.

    Args:
      observed: Test periods covered by the analysis window.
      planned: Planned test periods.
      rerun_from: First `analysis_end_date` that covers the whole test.

    Returns:
      For example 'The analysis window covers 14 of the 30 planned test days.
      Re-run analyze() ...'.
    """
    return INCOMPLETE_NOTE.format(
        observed=observed, planned=planned,
        unit=self._plural_unit(planned), rerun_from=rerun_from,
    )

  def extra_detail(self, effect: Effect, periods: int) -> str:
    """Detail line of the Extra conversions tile.

    Args:
      effect: Effect of the cell.
      periods: Analysed periods.

    Returns:
      For example 'over 37 analysed days' for a lift.
    """
    return EXTRA_DETAIL.get(effect, NOT_SIGNIFICANT_DETAIL).format(
        count=periods, unit=self._plural_unit(periods)
    )

  def _about(self, value: float, kpi: str) -> str:
    """'~1.0k {kpi}', or 'a decrease of ~1.0k conversions' below zero."""
    if value < 0 and not _is_zero(self.count(value)):
      return f'a decrease of ~{self.count(-value)} {self.kpi}'
    return f'~{self.count(value)} {kpi}'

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
      (headline, body), e.g. 'Your Holdback campaign drove ~33.3k incremental
      conversions, at $0.36 incremental CPA' and the suggested next step.

    Raises:
      ValueError: If `cells` is empty.
    """
    if not cells:
      raise ValueError('banner() needs at least one cell.')
    test_days, planned_days = days
    too_early = test_days < planned_days
    title, sentences = self._headline(cells, level, too_early)
    step = self._next_step(cells, too_early, planned_end)
    sentences.append(f'Suggested next step: {step}')
    if too_early:
      done, planned, unit = _progress(days, self.period_unit == 'week')
      sentences.append(
          f'Results cover {done} of {planned} planned test {unit}s and may'
          ' change.'
      )
    flagged = [c.label for c in cells if c.anomaly]
    if flagged:
      where = f' in {", ".join(flagged)}' if len(cells) > 1 else ''
      sentences.append(
          f'⚠ Observed spend anomaly{where}; review "{EXECUTION_TITLE}"'
          ' below before acting on this.'
      )
    return title, ' '.join(sentences)

  def _headline(
      self, cells: Sequence[CellResult], level: float, too_early: bool
  ) -> tuple[str, list[str]]:
    """Banner headline and the sentences that explain it."""
    kpi = f'incremental {self.kpi}'
    if len(cells) > 1:
      prefix = ''
      if too_early:
        prefix = 'Too early to call · '
      elif any(c.effect in REVIEW_EFFECTS for c in cells):
        prefix = 'Needs review · '
      clauses = [self._cell_clause(c, kpi, too_early) for c in cells]
      return prefix + '; '.join(clauses), []
    (cell,) = cells
    eff = cell.efficiency
    at = '' if eff is None else (
        f', at {self.efficiency(eff)} {self.words.efficiency_name}'
    )
    campaign = f'{spend_terms(cell.experiment_type).type_label} campaign'
    if too_early:
      amount = self._about(cell.lift, f'estimated {kpi}')
      return f'Too early to call · {amount} so far{at}', []
    if cell.effect is Effect.LIFT:
      return f'Your {campaign} drove ~{self.count(cell.lift)} {kpi}{at}', []
    if cell.effect is Effect.DECREASE:
      return (
          f'Needs review · your {campaign} showed a statistically'
          f' significant decrease of ~{self.count(-cell.lift)}'
          f' {self.kpi}'
      ), []
    if cell.effect is Effect.OUTSIDE_CI:
      return (
          f'Needs review · the {kpi} estimate for your {campaign} falls'
          ' outside its confidence interval'
      ), []
    if cell.effect is Effect.MIXED:
      sentence = (
          'The confidence interval excludes zero, but the p-value is not'
          ' significant, so the effect is not statistically significant.'
      )
    else:
      sentence = (
          'The estimated effect is not statistically significant, so the'
          ' data are consistent with no effect.'
      )
    sentences = [sentence]
    upper = cell.percent_upper
    if upper == math.inf:
      sentences.append(
          'The confidence interval sets no upper bound on the lift.'
      )
    elif upper > 0:
      sentences.append(
          f'Lifts larger than about {format_percent(upper, 1)} are unlikely'
          f' (the top of the {level:.0%} CI); smaller effects cannot be ruled'
          ' out.'
      )
    return (
        f'No statistically significant {kpi} detected for your {campaign}',
        sentences,
    )

  def _cell_clause(self, cell: CellResult, kpi: str, too_early: bool) -> str:
    """One cell's part of a multi-cell headline."""
    ads = cell.experiment_type == api.ExperimentType.GO_DARK
    if cell.effect is Effect.LIFT:
      per = '' if cell.efficiency is None else (
          f', {self.efficiency(cell.efficiency)} {self.words.label}'
      )
      verb = 'drove'
      if too_early:
        verb = 'are driving' if ads else 'is driving'
      amount = f'~{self.count(cell.lift)} {kpi}' + (
          ' so far' if too_early else ''
      )
      return f'{cell.label}{" ads" if ads else ""} {verb} {amount}{per}'
    if too_early:
      amount = self._about(cell.lift, f'estimated {kpi}')
      return f'{cell.label}: {amount} so far'
    if cell.effect is Effect.DECREASE:
      return (
          f'{cell.label}: statistically significant decrease of'
          f' ~{self.count(-cell.lift)} {self.kpi}'
      )
    if cell.effect is Effect.OUTSIDE_CI:
      return f'{cell.label}: estimate outside its confidence interval'
    return f'{cell.label}: no statistically significant {kpi}'

  def _next_step(
      self, cells: Sequence[CellResult], too_early: bool,
      planned_end: datetime.date,
  ) -> str:
    """The suggested next step of the banner."""
    if too_early:
      return (
          f'Wait until the planned test end ({planned_end:%Y-%m-%d}) and'
          ' re-run analyze() before making budget decisions or calibrating'
          ' your MMM.'
      )
    effects = {c.effect for c in cells}
    if effects & REVIEW_EFFECTS:
      return _REVIEW_STEP
    if len(cells) > 1:
      if effects == {Effect.LIFT}:
        return (
            'Compare each cell’s incremental efficiency against your targets'
            ' and use the experiment findings to inform future budget'
            ' allocation and MMM calibration.'
        )
      if Effect.LIFT in effects:
        return (
            'Use the confirmed cells’ results for budget decisions and MMM'
            ' calibration; treat the inconclusive cells’ confidence intervals'
            ' as bounds.'
        )
      return (
          'Use each cell’s confidence interval to inform future budget'
          f' decisions, or {_DETECT_STEP}'
      )
    (cell,) = cells
    if cell.effect is not Effect.LIFT:
      if 0 < cell.percent_upper < math.inf:
        return (
            'Use this bound to inform future budget decisions, or'
            f' {_DETECT_STEP}'
        )
      return _DETECT_STEP[0].upper() + _DETECT_STEP[1:]
    step = (
        'Use these findings and confidence intervals to inform future budget'
        ' decisions and MMM calibration.'
    )
    eff = cell.efficiency
    target = self.target_phrase(eff) if eff is not None else ''
    if not target or eff is None:
      return step
    name = self.words.efficiency_name
    return (
        f'{name[0].upper()}{name[1:]} ({self.efficiency_vs_target(eff)}) is'
        f' {target}.'
        f' {step}'
    )

  def verdict_tile(
      self, cell: CellResult, multi: bool, days: tuple[int, int]
  ) -> tuple[str, str]:
    """Title and detail of the verdict tile.

    Args:
      cell: Result of the cell.
      multi: Whether the report has several cells (the title names the cell).
      days: Test periods covered by the analysis window and planned periods.

    Returns:
      (title, detail), e.g. ('Did it drive extra conversions?', 'A
      statistically significant lift in conversions.').
    """
    kpi = self.kpi
    title = f'{cell.label}: extra {kpi}?' if multi else (
        f'Did it drive extra {kpi}?'
    )
    if days[0] < days[1]:
      lift = 'a' if cell.effect is Effect.LIFT else 'no'
      done, planned, unit = _progress(days, self.period_unit == 'week')
      detail = (
          f'{unit.capitalize()} {done} of {planned}: {lift} significant lift'
          ' so far.'
      )
    else:
      detail = {
          Effect.LIFT: f'A statistically significant lift in {kpi}.',
          Effect.DECREASE: f'A statistically significant decrease in {kpi}.',
          Effect.OUTSIDE_CI: (
              'The estimate falls outside its confidence interval; review'
              ' before use.'
          ),
          Effect.MIXED: (
              'No statistically significant effect (the interval and the'
              ' p-value disagree).'
          ),
      }.get(cell.effect, 'No statistically significant effect.')
    if cell.anomaly:
      detail += ' ⚠ Observed spend anomaly (see below).'
    return title, detail

  def execution_lines(
      self, experiment_type: api.ExperimentType, has_spend: bool,
      changes: tuple[float | None, float | None],
      planned_change: float | None, issue_geos: Sequence[str],
  ) -> list[str]:
    """Observed spend sentence of one cell, then the flagged geos, if any.

    The arguments mirror `report_data.ExecutionCheck`; a missing or
    non-finite change gives no comparison.

    Args:
      experiment_type: Experiment type of the cell.
      has_spend: Whether spend data was passed.
      changes: Treatment and control spend change vs. pretest.
      planned_change: Planned treatment spend change, if any.
      issue_geos: Display names of flagged treatment geos.

    Returns:
      The lines shown under "Observed spend during the test".
    """
    if not has_spend:
      return [
          'No spend data was passed, so the report cannot show how spend'
          ' changed during the test.'
      ]

    def pct(value: float, signed: bool = False) -> str:
      return format_percent(value, 0, signed)

    treatment, control = _finite(changes[0]), _finite(changes[1])
    planned = _finite(planned_change)
    problem = _issue_problem(experiment_type)
    sample = format_name_sample(issue_geos, _MAX_ISSUE_GEO_NAMES)
    flagged = [
        f'{_plural(len(issue_geos), "treatment geo")} {problem}: {sample}.'
    ] if issue_geos else []
    if treatment is None:
      return [
          'Treatment geos had no pretest spend to compare against.', *flagged
      ]
    if _is_zero(pct(treatment)):
      move = 'stayed flat'
    elif experiment_type == api.ExperimentType.HEAVY_UP:
      move = f'changed {pct(treatment, True)}'
    else:
      move = _spend_move(treatment)
    spend = f'Treatment {_cadence(self.period_unit)} spend'
    if issue_geos:
      return [
          f'{spend} {move} overall, but some treatment geos {problem}.',
          *flagged,
      ]
    sentence = f'{spend} {move} vs. pretest'
    if control is not None:
      sentence += ' while control ' + (
          'stayed flat' if _is_zero(pct(control))
          else f'changed {pct(control, True)}'
      )
    if planned is not None:
      plan = pct(planned, True)
      if _is_zero(plan):
        plan = 'no change'
      elif planned < 0:
        plan = f'{pct(-planned)} reduction'
      sentence += f' (planned {plan})'
    return [sentence + '.']

  def totals_title(self, label: str | None = None) -> str:
    """Title of the totals chart (`label`: the cell of a multi-cell test)."""
    title = f'{self.words.how} extra {self.kpi} did the campaign drive?'
    return f'{title} — {label}' if label else title

  def totals_guide(self, experiment_type: api.ExperimentType) -> str:
    """'How to read' text of the totals chart."""
    kpi = self.kpi
    return (
        f'Left: total {kpi} in treatment geos during the test, as'
        f' {_expected(experiment_type)} (counterfactual) and as observed.'
        f' Right: the difference, i.e. incremental {kpi}, with its confidence'
        ' interval. An interval that crosses zero means the effect is not'
        ' statistically significant.'
    )

  def totals_takeaway(
      self, cell: CellResult, totals: tuple[float, float],
      lift: api.Estimate, level: float,
  ) -> str:
    """Takeaway under the totals chart (`totals`: observed, counterfactual)."""
    low, high = lift.lower_bound, lift.upper_bound
    interval = (ci_line(level, low, high, self.lift)
                if math.isinf(low) or math.isinf(high)
                else f'{level:.0%} CI {self.lift(low)} to {self.lift(high)}')
    ending = '.'
    if cell.effect is Effect.OUTSIDE_CI:
      ending = '; the estimate falls outside its interval, so review it first.'
    elif low <= 0 <= high:
      ending = (
          '; the interval includes zero, so the effect is not statistically'
          ' significant.'
      )
    elif cell.effect is Effect.MIXED:
      ending = (
          '; the interval excludes zero, but the p-value is not significant.'
      )
    elif cell.effect is Effect.DECREASE:
      ending = '; the whole interval is below zero (a significant decrease).'
    return (
        f'Treatment geos {self.words.totals_verb} {self.count(totals[0])}'
        f' against {self.count(totals[1])}'
        f' {_expected(cell.experiment_type)}:'
        f' {self.lift(lift.point_estimate)} incremental {self.kpi}'
        f' ({interval}){ending}'
    )

  def density_title(self, kind: DensityKind, label: str | None = None) -> str:
    """Question title of a Detailed results chart (`label`: multi-cell)."""
    _check_density_kind(kind)
    if kind == 'icpa':
      title = 'What did each incremental conversion cost?'
    elif kind == 'lift':
      title = 'How large is the lift, and how sure are we?'
    elif self.response_is_value:
      title = 'What did each unit of spend return?'
    else:
      title = 'How many conversions did each unit of spend buy?'
    return f'{title} — {label}' if label else title

  def density_x_title(self, kind: DensityKind) -> str:
    """X-axis title of a Detailed results chart."""
    _check_density_kind(kind)
    if kind == 'icpa':
      currency = f' ({self.currency_symbol})' if self.currency_symbol else ''
      return f'Cost per incremental conversion{currency}'
    if kind == 'lift':
      return 'Lift (% of counterfactual)'
    name = 'iROAS' if self.response_is_value else 'iCPD'
    return f'Incremental {self.kpi} {self.per_spend_unit} ({name})'

  def density_guide(
      self, kind: DensityKind, level: float, mentions_icpa: bool
  ) -> str:
    """'How to read' text of a Detailed results chart.

    Args:
      kind: The chart.
      level: Confidence level.
      mentions_icpa: Whether the lift guide notes when the iCPA chart shows
        (count mode with a usable iCPD).

    Returns:
      The reading guide.
    """
    _check_density_kind(kind)
    ci = f'{level:.0%} CI'
    if kind == 'lift':
      guide = (
          'Curve: the likely values of the percentage lift (incremental'
          f' {self.kpi} as a share of the counterfactual); shaded: its {ci};'
          ' solid line: the point estimate; grey dashed: zero.'
      )
      if mentions_icpa:
        guide += (
            ' The cost per incremental conversion is shown only when the lift'
            ' is significantly positive.'
        )
      return guide
    target = self.target_cpic is not None
    if kind == 'icpa':
      guide = (
          'Curve: the likely values of the cost per incremental conversion'
          f' (iCPA); shaded: its {ci}; solid line: the point estimate'
      )
      return guide + ('; green dashed: your target.' if target else '.')
    name = 'iROAS' if self.response_is_value else 'iCPD'
    guide = (
        f'Curve: the likely values of {name}; shaded: its {ci}; solid line:'
        ' the point estimate; grey dashed: zero'
    )
    if not target:
      return guide + '.'
    if self.response_is_value:
      return guide + '; green dashed: your target iROAS (1 ÷ target iCPA).'
    return guide + (
        '; green dashed: your target iCPA expressed per unit of spend'
        ' (1 ÷ iCPA).'
    )

  def density_takeaway(
      self,
      kind: DensityKind,
      estimate: tuple[float, float, float],
      level: float,
  ) -> str:
    """Takeaway of a Detailed results chart.

    Args:
      kind: The chart.
      estimate: Point estimate and CI bounds in the displayed units.
      level: Confidence level.

    Returns:
      For example 'Most likely $0.36 per incremental conversion (90% CI
      $0.33–$0.98), within your $1.00 target even in the worst case.'.
    """
    _check_density_kind(kind)
    point, lower, upper = estimate
    ci = f'{level:.0%} CI'
    # An estimate outside its own interval (Card 1's NEEDS REVIEW), with the
    # same relative tolerance as report_data's interval check.
    tolerance = 1e-6 * abs(point)
    if not lower - tolerance <= point <= upper + tolerance:
      digits = 2 if self.response_is_value else icpd_digits(point)

      def fmt(value: float) -> str:
        if kind == 'icpa':
          return self.efficiency(value)
        if kind == 'lift':
          return format_percent(value, 1, signed=True)
        return format_number(value, digits)

      return (
          f'Most likely {fmt(point)}, outside its {ci} ({fmt(lower)} to'
          f' {fmt(upper)}), so review it first.'
      )
    if kind == 'icpa':
      versus = ''
      digits = 2
      if self.target_cpic is not None:
        # Enough decimals that a missed target never reads as met or tied.
        digits = max(self._pair_digits(v)[1] for v in (point, upper))
        target = self.efficiency(self.target_cpic, digits)
        # As displayed and as on the iCPA tile (meets_target()).
        if self.meets_target(upper):
          versus = f', within your {target} target even in the worst case'
        elif self.meets_target(point):
          versus = (
              f', within your {target} target, but its interval reaches above'
              ' it'
          )
        else:
          versus = f', above your {target} target'
      mid = self.efficiency(point, max(self._pair_digits(point)[0], digits))
      low = self.efficiency(lower, digits)
      high = self.efficiency(upper, max(self._pair_digits(upper)[0], digits))
      return (
          f'Most likely {mid} per incremental conversion'
          f' ({ci} {low}–{high}){versus}.'
      )
    if kind == 'lift':
      ending = '.'
      if lower <= 0 <= upper:
        ending = '; the interval includes zero, so no effect can be confirmed.'
      pct = [format_percent(v, 1, signed=True) for v in (point, lower, upper)]
      return f'Most likely {pct[0]} ({ci} {pct[1]} to {pct[2]}){ending}'
    # iROAS like the efficiency tile (2 decimals); iCPD with enough decimals
    # that small values do not round to zero.
    digits = 2 if self.response_is_value else icpd_digits(point)
    low, mid, high = (format_number(v, digits) for v in (lower, point, upper))
    versus = ''
    target = self._target_efficiency()
    # Value mode has no iCPA chart, so the iROAS chart gives the verdict.
    if self.response_is_value and target is not None:
      digits = max(self._pair_digits(v)[1] for v in (point, lower))
      goal = self.efficiency(target, digits)
      mid = self.efficiency(point, max(self._pair_digits(point)[0], digits))
      low = self.efficiency(lower, max(self._pair_digits(lower)[0], digits))
      high = self.efficiency(upper, digits)
      if self.meets_target(lower):
        versus = f', at or above your {goal} target even in the worst case'
      elif self.meets_target(point):
        versus = (
            f', at or above your {goal} target, but its interval reaches'
            ' below it'
        )
      else:
        versus = f', below your {goal} target'
    return f'Most likely {mid} ({ci} {low} to {high}){versus}.'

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


# --------------------------------------------------------------------------
# Maps.
# --------------------------------------------------------------------------


def missing_boundaries_warning(n_missing: int, geo_list: str) -> str:
  """Warning that `n_missing` geos, named in `geo_list`, are off the map."""
  verb = 'has' if n_missing == 1 else 'have'
  return (
      f'{plural(n_missing, "geo")} {verb} no matching boundary polygon and'
      f' will be omitted from the map: {geo_list}.'
  )


# --------------------------------------------------------------------------
# Compare candidate designs card.
# --------------------------------------------------------------------------

COMPARISON_TITLE = 'Compare candidate designs'
COMPARISON_CUE = (
    'Click a row in the table or a bubble in the chart to inspect a candidate:'
    ' the summary above and the charts below follow. ★ marks the recommended'
    ' design.'
)
RANKED_TABLE_TITLE = 'Select a candidate to view its geo split and tradeoffs'
AA_CELLS = types.MappingProxyType({True: '✓', False: '✗', None: 'n/a'})
TRADEOFF_TITLE = 'Which design detects the smallest lift for the least spend?'
# Toggle label, option labels and axis titles of the tradeoff chart's two
# views.
TRADEOFF_VIEW_PROMPT = 'Show:'
TRADEOFF_VIEW_LABELS = ('MDE (%)', 'Max detectable CpIC')
TRADEOFF_AXIS_TITLES = (
    '↓ Minimum detectable effect (lower is better)',
    '↑ Max detectable CpIC (higher is better)',
)
IDEAL_ZONE_LABEL = 'Ideal zone'
CANDIDATE_MAP_TITLE = 'Where would the test run?'
CANDIDATE_MAP_GUIDE = (
    'Map of the selected candidate. Colours show which geos get the change'
    ' (treatment), stay as they are (control) or are left out (excluded). Look'
    ' for treatment geos spread across the region rather than clustered in one'
    ' area, and for no single geo dominating the treatment group.'
)
FIT_CHART_TITLE = 'Does the model track treatment geos before the test?'
AA_CHART_TITLE = 'Would noise alone have looked like a lift before the test?'
NO_PRETEST_SERIES_NOTE = (
    'The pretest fit and AA drift charts need the counterfactual pretest'
    ' series that run_design returns; designs loaded from JSON leave them'
    ' out.'
)
# Drift from the counterfactual of at least this share of the MDE is a sizeable
# share of what the test can detect.
_SIZEABLE_NOISE_SHARE = 0.5


def option_label(rank: int) -> str:
  """Short candidate name for tables and charts: '★ Option 1', 'Option 2'."""
  if rank < 1:
    raise ValueError(f'rank must be >= 1, got {rank}.')
  return f'★ Option {rank}' if rank == 1 else f'Option {rank}'


def bubble_label(rank: int, treatment_share: Optional[float]) -> str:
  """Tradeoff bubble label, e.g. '★ Option 1 · 30%'."""
  if treatment_share is None or not math.isfinite(treatment_share):
    return option_label(rank)
  return f'{option_label(rank)} · {format_percent(treatment_share, 0)}'


class CandidateCells(NamedTuple):
  """Metrics of a candidate as its ranked table row and tooltips show them.

  Attributes:
    mde: Largest MDE of its cells, e.g. '1.3%'.
    spend: Its spend, e.g. '$8.9k'.
    max_cpic: Its max detectable iCPA, e.g. '$1.35'.
    share: Treatment geos' share of pretest conversions, e.g. '30%'.
    fit: Pretest fit R², e.g. '0.81'.
  """

  mde: str
  spend: str
  max_cpic: str
  share: str
  fit: str


def candidate_cells(
    *,
    mde: float,
    spend: float,
    max_cpic: float,
    treatment_share: Optional[float],
    r2: Optional[float],
    min_r2: float,
    currency_symbol: str = '',
) -> CandidateCells:
  """Formats the metrics of a candidate; missing ones show as 'n/a'."""
  return CandidateCells(
      mde=format_percent(mde),
      spend=short_money(spend, currency_symbol),
      max_cpic=format_money(max_cpic, currency_symbol, digits=2),
      share=format_percent(treatment_share, digits=0),
      # Never rounds an R² below the minimum onto it.
      fit=threshold_number(r2, min_r2),
  )


# Shared wording for the Max CpIC column and the tradeoff chart's CpIC view.
_MAX_CPIC_DEFINITION = (
    'highest cost per incremental conversion at which the effect is still'
    ' detectable'
)


def ranked_table_headers(
    spend_label: str, *, with_chance: bool
) -> tuple[str, ...]:
  """Column headers of the ranked candidates table."""
  chance = ('Chance',) if with_chance else ()
  return (
      'Option',
      *chance,
      'MDE',
      spend_label,
      'Max CpIC',
      'Share',
      'Fit R²',
      'AA',
  )


def ranked_table_guide(
    *,
    with_chance: bool,
    has_budget: bool = False,
    has_target_cpic: bool = False,
) -> str:
  """Reading guide of the ranked candidates table: what its columns show."""
  basis = _chance_basis(has_budget, has_target_cpic)
  chance = (
      f'Chance: chance of a conclusive result {basis} ({CHANCE_LEGEND}). '
      if with_chance
      else ''
  )
  return (
      f'{chance}MDE: smallest lift the test detects. Max CpIC:'
      f' {_MAX_CPIC_DEFINITION}. Share: treatment geos\' share of pretest'
      ' conversions. Fit R²: how closely control geos predict treatment geos'
      ' before the test. AA: ✓ when the pretest AA check finds no difference'
      ' between the groups.'
  )


def inspect_takeaway(
    rank: int,
    chance: Optional[float],
    *,
    has_budget: bool = False,
    has_target_cpic: bool = False,
) -> str:
  """Which candidate the ranked table selects, and its chance."""
  lead = f'Inspecting {option_name(rank)}'
  lead += '.' if rank == 1 else '; the recommended design is Option 1.'
  if chance is None or not math.isfinite(chance):
    return lead
  basis = _chance_basis(has_budget, has_target_cpic)
  return (
      f'{lead} {chance_tier(chance).capitalize()} chance'
      f' ({chance_text(chance)}) of a conclusive result {basis}.'
  )


def tradeoff_guide(
    spend_label: str,
    spend_help: str,
    *,
    cpic_view: bool,
    mde_zone: bool,
    cpic_zone: bool,
    cpic_partial: bool = False,
) -> str:
  """Reading guide of the tradeoff chart.

  Args:
    spend_label: Name of the candidates' spend (the x axis).
    spend_help: Definition of that spend.
    cpic_view: Whether the chart can show the max detectable iCPA.
    mde_zone: Whether the MDE view shades an ideal zone.
    cpic_zone: Whether the iCPA view shades an ideal zone.
    cpic_partial: Whether the iCPA view leaves out candidates without a max
      detectable iCPA.

  Returns:
    The guide.
  """
  y_axis = (
      'the smallest lift the test detects, as the minimum detectable effect'
      ' (MDE, lower is better)'
  )
  if cpic_view:
    y_axis += (
        f' or, with "{TRADEOFF_VIEW_LABELS[1]}", as the'
        f' {_MAX_CPIC_DEFINITION} (higher is better)'
    )
  guide = (
      f'Each bubble is a candidate design. x: {spend_label}. {spend_help} y:'
      f" {y_axis}. Bubble size and label: treatment geos' share of pretest"
      ' conversions. Colour: pretest fit (R², darker is better).'
  )
  if cpic_view and cpic_partial:
    guide += (
        ' Candidates without a max detectable CpIC are left out of the'
        f' "{TRADEOFF_VIEW_LABELS[1]}" view.'
    )
  zoned = [
      name
      for name, shown in (
          ('MDE', mde_zone),
          ('max detectable CpIC', cpic_view and cpic_zone),
      )
      if shown
  ]
  if zoned:
    # The zone covers the y axis only; the budget goal is not drawn.
    guide += (
        f' Green area: the ideal zone, where the {" or ".join(zoned)} meets'
        ' your goal.'
    )
  return (
      f'{guide} ★ marks the recommended design; click a bubble to inspect it.'
  )


def tradeoff_takeaway(
    rank: int,
    *,
    mde: float,
    spend: float,
    spend_label: str,
    meets_goals: Optional[bool],
    currency_symbol: str = '',
) -> str:
  """What a candidate detects for its spend, and whether it meets the goals.

  Args:
    rank: Rank of the candidate.
    mde: Largest MDE of its cells, a fraction.
    spend: Total spend of the candidate.
    spend_label: Name of the spend, e.g. 'Campaign spend'.
    meets_goals: Whether the candidate meets every goal, or None unless a user
      goal was checked.
    currency_symbol: Currency prefix of `spend`.

  Returns:
    One sentence.
  """
  if not math.isfinite(mde) or not math.isfinite(spend):
    return (
        f'{option_name(rank)}: its MDE or {spend_label.lower()} is unknown, so'
        ' the chart leaves it out.'
    )
  sentence = (
      f'{option_name(rank)} detects lifts of {format_percent(mde)} or more with'
      f' {short_money(spend, currency_symbol)} of {spend_label.lower()}'
  )
  if meets_goals is None:
    return sentence + '.'
  if meets_goals:
    return sentence + ', meeting your goals.'
  return sentence + ', missing at least one of your goals.'


def largest_geos_title(has_spend: bool) -> str:
  """Title of the largest-geos chart; it asks about spend only with spend."""
  if has_spend:
    return 'Do the biggest geos split sensibly, and does spend follow?'
  return 'Do the biggest geos split sensibly?'


def largest_geos_guide(
    n_geos: int, has_spend: bool, gap_ratio: float
) -> str:
  """Reading guide of the largest-geos chart.

  Args:
    n_geos: Number of geos in the chart.
    has_spend: Whether the chart shows spend shares.
    gap_ratio: Ratio between the spend and conversion shares from which a gap
      is marked.

  Returns:
    The guide.
  """
  guide = (
      f'The {plural(n_geos, "geo")} with the most pretest conversions. Bar:'
      " each geo's share of all pretest conversions, coloured by its group in"
      ' the selected candidate.'
  )
  if has_spend:
    guide += (
        ' ◆: its share of ad spend. A ◆ far from the end of its bar means spend'
        ' and conversions disagree, for example a local campaign or a tracking'
        f' issue; ⚠ marks gaps of {gap_ratio:g}× or more.'
    )
  return guide


def _spend_gap_text(name: str, ratio: float) -> str:
  """'Berlin (spend share 0.62× its conversion share)'."""
  if ratio <= 0:
    return f'{name} (no spend)'
  formatted = format_number(ratio, icpd_digits(ratio, min_digits=2))
  return f'{name} (spend share {formatted}× its conversion share)'


def largest_geos_takeaway(
    rank: int,
    *,
    n_treatment: int,
    n_geos: int,
    gaps: Optional[Sequence[tuple[str, float]]],
) -> str:
  """How a candidate splits the largest geos, and where spend disagrees.

  Args:
    rank: Rank of the candidate.
    n_treatment: Number of the largest geos in its treatment groups.
    n_geos: Number of largest geos.
    gaps: (geo name, spend share / conversion share) of the largest geos
      whose spend and conversion shares disagree, largest geo first (only the
      first three are named), or None without spend data.

  Returns:
    The takeaway.
  """
  head = (
      f'{option_name(rank)} puts {n_treatment} of the {n_geos} largest geos in'
      ' treatment.'
  )
  if gaps is None:
    return head
  if not gaps:
    return f'{head} Spend tracks conversions in all of them.'
  shown = name_list([_spend_gap_text(name, ratio) for name, ratio in gaps])
  return (
      f'{head} Spend does not follow conversions in {shown}: check for local'
      ' campaigns or tracking issues before launch.'
  )


def fit_chart_guide(multi_cell: bool) -> str:
  """Reading guide of the pretest fit chart."""
  guide = (
      "Blue: observed conversions in the selected candidate's treatment geos"
      ' before the test. Green: the counterfactual, what the model predicts'
      ' from control geos. The closer they track, the more reliable the'
      ' measured lift. R² sums up the fit on held-out pretest periods.'
  )
  if multi_cell:
    guide += ' Treatment 1 is drawn solid and the other cells dashed.'
  return guide


def fit_takeaway(
    rank: int,
    *,
    r2: Optional[float],
    min_r2: float,
    passed: Optional[bool],
) -> str:
  """Whether control geos predict a candidate's treatment geos closely."""
  if r2 is None or not math.isfinite(r2) or passed is None:
    return f'{option_name(rank)}: the pretest fit could not be evaluated.'
  check = FIT_VALUE[passed][1].removesuffix('.')
  return f'{option_name(rank)}: {check} ({fit_detail(r2, min_r2)}).'


def aa_chart_guide(window: str, alpha: float, multi_cell: bool) -> str:
  """Reading guide of the AA drift chart; `window` is e.g. '30 days'."""
  band = "Shaded band (in each cell's colour)" if multi_cell else 'Grey band'
  guide = (
      f'AA (placebo) check on the last {window} of the pretest, when nothing'
      ' changed. Line: cumulative observed minus counterfactual conversions'
      f' in treatment geos, i.e. noise. {band}: ± the effect that a lift of'
      ' exactly the MDE adds up to over the same periods.'
  )
  if multi_cell:
    guide += (
        ' Each cell has its own line and band, named at the end of the line.'
    )
  return (
      f'{guide} A trustworthy design keeps the line near zero and well inside'
      ' the band. The AA p-value tests whether the drift differs from zero;'
      f' it passes at ≥ {alpha:g}.'
  )


def _mde_share(share: float) -> str:
  """Drift as a percent of the MDE, e.g. '-38%'.

  Like `chance_text`, it never rounds a share below the sizeable share onto it
  (0.496 -> '49.6%').

  Args:
    share: Drift as a finite fraction of the MDE.

  Returns:
    The formatted percent.
  """
  text = threshold_number(abs(share) * 100, _SIZEABLE_NOISE_SHARE * 100, 0)
  return f'{_sign(share, text, signed=False)}{text}%'


def _drift_text(
    drift: float, share: float, p_value: float, alpha: float
) -> str:
  """'+832 conversions (9% of the MDE; AA p = 0.82)'."""
  share_text = ''
  if math.isfinite(share):
    share_text = f'{_mde_share(share)} of the MDE; '
  p_text = threshold_number(p_value, alpha)
  return (
      f'{format_number(drift, signed=True)} conversions'
      f' ({share_text}AA p = {p_text})'
  )


def drift_label(drift: float, share: float) -> str:
  """End label of an AA drift line, e.g. '+832 (9% of MDE)'."""
  drift_text = format_number(drift, signed=True)
  if not math.isfinite(share):
    return drift_text
  return f'{drift_text} ({_mde_share(share)} of MDE)'


def aa_drift_takeaway(
    rank: int,
    window: tuple[datetime.date, datetime.date],
    drifts: Sequence[tuple[str, float, float, float]],
    passed: Optional[bool],
    alpha: float,
) -> str:
  """How far a candidate's treatment geos drifted in the AA window.

  Args:
    rank: Rank of the candidate.
    window: First and last date of the AA window.
    drifts: (cell label, drift, drift as a share of the MDE, AA p-value) of
      each cell.
    passed: Whether the candidate passes the AA check, or None if unknown.
    alpha: Significance level of the AA check.

  Returns:
    The takeaway.

  Raises:
    ValueError: If `drifts` is empty.
  """
  if not drifts:
    raise ValueError('drifts must hold at least one cell.')
  if len(drifts) == 1:
    _, drift, share, p_value = drifts[0]
    detail = (
        'treatment geos drifted'
        f' {_drift_text(drift, share, p_value, alpha)} from the counterfactual'
    )
  else:
    detail = '; '.join(
        f'{label} drifted {_drift_text(drift, share, p_value, alpha)}'
        for label, drift, share, p_value in drifts
    )
  takeaway = (
      f'{option_name(rank)}: over {date_range(*window)}, when nothing changed,'
      f' {detail}.'
  )
  shares = [share for _, _, share, _ in drifts]
  if passed is None:
    return takeaway
  if not passed:
    return takeaway + (
        ' That is more than noise usually adds up to, so the AA check fails.'
    )
  # Like `_drift_text`, a non-finite share is unknown, not a sizeable one.
  if any(
      math.isfinite(share) and abs(share) >= _SIZEABLE_NOISE_SHARE
      for share in shares
  ):
    return takeaway + ' Acceptable, but noise is a sizeable share of the MDE.'
  if all(math.isfinite(share) for share in shares):
    return (
        takeaway
        + ' By the end of the window, noise is well inside what the test can'
        ' detect.'
    )
  return takeaway + ' The AA check passes.'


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
_DEFAULT_MAX_CONVERSIONS_PERCENT = api.Constraints().max_conversions_percent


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
  `existing` is provided, its non-default `included_control_geos` (except
  `geos`, which `run_design` rejects in both), `budget_constraint`, and
  `max_conversions_percent` are preserved.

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
    controls = sorted(set(existing.included_control_geos) - set(geos))
    if controls:
      control_set = ', '.join(repr(geo) for geo in controls)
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


# --------------------------------------------------------------------------
# Interactive power simulator.
# --------------------------------------------------------------------------

SIMULATOR_TITLE = 'What if the spend or target CpIC changes?'
_GUARDRAIL_PLAN_PRECISION = 0.05
SIMULATOR_GUIDE = (
    'Adjust the controls above the scorecard. The noise level is fixed by the'
    ' geo split; spend and CpIC set the expected lift (spend ÷ CpIC'
    ' incremental conversions). Left: grey is what noise alone produces, blue'
    ' is the expected lift, and the shaded part right of the red line is the'
    ' chance of a statistically significant lift (for 1-sided and 2-sided'
    ' tests alike). Right: how that chance falls as the CpIC rises. Worst'
    ' case: the lower end of the 90% confidence interval, whichever alpha you'
    ' pick, and the CpIC it implies. Max detectable CpIC: the highest CpIC'
    ' at which this spend still has an 80% chance; it should be at or above'
    ' the CpIC you expect.'
)
SIMULATOR_TIP_TITLE = 'Setting the target CpIC.'
SIMULATOR_CHOOSE_LINK_LABEL = 'How to choose it'
SIMULATOR_GLOSSARY_LINK_LABEL = 'Glossary: CpIC'

SIMULATOR_CELL_PROMPT = 'Cell:'
SIMULATOR_TEST_CONTROL_LABEL = 'Test: '
SIMULATOR_TEST_OPTIONS = (
    ('ONE_SIDED', '1-sided (lift only)'),
    ('TWO_SIDED', '2-sided'),
)
SIMULATOR_ALPHA_CONTROL_LABEL = 'Alpha (confidence): '
SIMULATOR_PLANNED_SPEND_LABEL = 'Planned spend'
SIMULATOR_RESET_LABEL = 'Reset'
# Spend readout when the active cell caps the slider value, e.g. a
# go-dark cell at 100% of BAU: '200% → 100% max'.
SIMULATOR_CAPPED_READOUT = '{value} → {cap} max'
SIMULATOR_UNAVAILABLE_NOTE = (
    "The simulator can't show this candidate because its MDE could not be"
    ' evaluated for every cell. Select another candidate to try other spends'
    ' and target CpICs.'
)

SIMULATOR_KPI_TITLES = (
    'CONCLUSIVE-RESULT CHANCE',
    'EXPECTED EXTRA CONVERSIONS',
    'WORST CASE (90% CONF.)',
    'SPEND FOR AN 80% CHANCE',
    'MAX DETECTABLE CpIC',
)
SIMULATOR_KPI_CHANCE_TIERS = (
    'High (≥ 80%)',
    'Medium (50–80%)',
    'Low (< 50%)',
)
SIMULATOR_LIFT_PREFIX = 'Lift: '
SIMULATOR_LIFT_TINY = '<0.01%'
SIMULATOR_WORST_ICPA_PREFIX = 'CpIC up to '
SIMULATOR_WORST_NEGATIVE = 'could be zero or negative'
SIMULATOR_OF_BAU_SUFFIX = ' of treatment BAU'
SIMULATOR_MDE_PREFIX = 'MDE '
SIMULATOR_ICPA_MEETS_TARGET = '≥ target CpIC ✓'
SIMULATOR_ICPA_BELOW_TARGET = 'below target CpIC ⚠'

SIMULATOR_BELL_TITLE = 'Would the expected lift stand out from noise?'
SIMULATOR_BELL_X_TITLE = 'Incremental conversions over the test'
SIMULATOR_ICPA_TITLE = 'How fast does the chance drop as CpIC rises?'
SIMULATOR_ICPA_Y_TITLE = 'Chance of a conclusive result'
SIMULATOR_TOOLTIP_ICPA = 'CpIC'
SIMULATOR_TOOLTIP_CHANCE = 'Chance'
SIMULATOR_TAKEAWAY_LINE1 = (
    '→ With {spend} of {phrase}{bau_pct} at a {cpic} CpIC:'
)
SIMULATOR_TAKEAWAY_BAU_PCT = ' ({pct}% of BAU)'
SIMULATOR_TAKEAWAY_LINE1B = (
    'the chance of a conclusive result is {power}; an 80% chance needs'
    ' {spend80}.'
)


def simulator_icpa_tip(*, has_heavy_up: bool) -> str:
  """Returns the target-iCPA guidance callout text under the simulator."""
  if has_heavy_up:
    return f'{_ICPA_ANCHOR_GUIDANCE} {_DIMINISHING_RETURNS_NOTE}'
  return _ICPA_ANCHOR_GUIDANCE


def _validate_spend_mode(spend_mode: str) -> None:
  if spend_mode not in ('currency', 'bau_pct'):
    raise ValueError(
        f"spend_mode must be 'currency' or 'bau_pct', got {spend_mode!r}."
    )


def simulator_spend_control_label(
    experiment_type: api.ExperimentType | None,
    *,
    spend_mode: Literal['currency', 'bau_pct'],
    currency_symbol: str = '',
) -> str:
  """Returns the range-slider label for the simulator's spend control."""
  _validate_spend_mode(spend_mode)
  if spend_mode == 'bau_pct':
    if experiment_type == api.ExperimentType.GO_DARK:
      subject = 'Spend paused'
    elif experiment_type == api.ExperimentType.HEAVY_UP:
      subject = 'Extra spend'
    else:
      subject = 'Spend changed'
    return f'{subject} (% of treatment-geo BAU): '
  label = spend_terms(experiment_type).label
  unit = f' ({currency_symbol})' if currency_symbol else ''
  return f'{label}{unit}: '


def simulator_spend_phrase(
    experiment_type: api.ExperimentType | None,
    *,
    spend_mode: Literal['currency', 'bau_pct'],
) -> str:
  """Returns the lowercase spend noun used in the simulator takeaway."""
  _validate_spend_mode(spend_mode)
  if spend_mode == 'bau_pct':
    if experiment_type == api.ExperimentType.GO_DARK:
      return 'paused spend'
    if experiment_type == api.ExperimentType.HEAVY_UP:
      return 'extra spend'
    return 'changed spend'
  return spend_terms(experiment_type).label.lower()


def simulator_cpic_axis_title(currency_symbol: str = '') -> str:
  """Returns the CpIC axis title (`'Target CpIC ($)'` or `'Target CpIC'`)."""
  if currency_symbol:
    return f'Target CpIC ({currency_symbol})'
  return 'Target CpIC'


def simulator_cpic_rule_label(*, cpic_is_user_goal: bool) -> str:
  """Returns the vertical reference-rule label on the iCPA power curve."""
  return 'Planning CpIC' if cpic_is_user_goal else 'Design CpIC'


def simulator_alpha_label(alpha: float) -> str:
  """Formats an alpha radio option, e.g. `'0.10 (90%)'` or `'0.025 (97.5%)'`."""
  if not 0 < alpha < 1:
    raise ValueError(f'alpha must be in (0, 1), got {alpha}.')
  rounded_alpha = round(alpha, 2)
  alpha_text = (
      f'{alpha:.2f}'
      if rounded_alpha > 0 and math.isclose(alpha, rounded_alpha, abs_tol=1e-9)
      else f'{alpha:g}'
  )
  confidence = (1.0 - alpha) * 100.0
  rounded_conf = round(confidence)
  if rounded_conf < 100 and math.isclose(
      confidence, rounded_conf, abs_tol=1e-9
  ):
    conf_text = f'{confidence:.0f}%'
  elif float(f'{confidence:g}') >= 100.0:
    conf_text = '>99.9999%'
  else:
    conf_text = f'{confidence:g}%'
  return f'{alpha_text} ({conf_text})'


@dataclasses.dataclass(frozen=True)
class SimulatorGuardrails:
  """Guardrail messages shown on the bottom line of the power simulator.

  The four iCPA-comparison fields contain a single `{cpic}` placeholder where
  the chart substitutes the live formatted slider value.

  Attributes:
    unrealistic_cpic: Warning when simulated iCPA is below `0.5×` the plan.
    optimistic_cpic: Warning when simulated iCPA is below `0.95×` the plan.
    very_conservative_cpic: Warning when simulated iCPA exceeds `2×` the plan.
    spend_high: Warning when simulated spend exceeds `2×` the starting plan.
    spend_low: Warning when simulated spend is below `0.5×` the starting plan.
    conservative_cpic: Note when simulated iCPA exceeds `1.05×` the plan.
    aligned: Default message when spend and iCPA align with the starting plan.
  """

  unrealistic_cpic: str
  optimistic_cpic: str
  very_conservative_cpic: str
  spend_high: str
  spend_low: str
  conservative_cpic: str
  aligned: str

  def __post_init__(self):
    for field_name in (
        'unrealistic_cpic',
        'optimistic_cpic',
        'very_conservative_cpic',
        'conservative_cpic',
    ):
      text = getattr(self, field_name)
      if text.count('{cpic}') != 1:
        raise ValueError(
            f'{field_name} must contain {{cpic}} once, got {text!r}.'
        )


def simulator_guardrails(
    *,
    planning_cpic: float,
    cpic_is_user_goal: bool,
    has_heavy_up: bool,
    currency_symbol: str = '',
) -> SimulatorGuardrails:
  """Builds the seven guardrail messages anchored on `planning_cpic`."""
  if not 0 < planning_cpic < math.inf:
    raise ValueError(
        f'planning_cpic must be finite and positive, got {planning_cpic}.'
    )
  # Precise to 5% of the plan, so the plan never reads the same as a target
  # just outside the ±5% band (e.g. $0.0225 vs a $0.024 plan, not $0.02).
  digits = icpd_digits(planning_cpic * _GUARDRAIL_PLAN_PRECISION, min_digits=2)
  plan_money = format_money(planning_cpic, currency_symbol, digits)
  plan_ref = (
      f'your {plan_money} plan'
      if cpic_is_user_goal
      else f'the {plan_money} design CpIC'
  )
  if has_heavy_up:
    aligned = f'ℹ {_DIMINISHING_RETURNS_NOTE}'
  elif cpic_is_user_goal:
    aligned = f'✓ Target CpIC aligns with your planning CpIC ({plan_money}).'
  else:
    aligned = f'✓ Target CpIC aligns with the design CpIC ({plan_money}).'
  return SimulatorGuardrails(
      unrealistic_cpic=(
          f'⚠ Unrealistic CpIC ({{cpic}}, <0.5× {plan_ref}): overstates power'
          ' unless backed by MMM or prior lift tests.'
      ),
      optimistic_cpic=(
          f'⚠ Target CpIC ({{cpic}}) is below {plan_ref}: optimistic unless'
          ' backed by MMM or prior lift tests.'
      ),
      very_conservative_cpic=(
          f'⚠ Target CpIC ({{cpic}}, >2× {plan_ref}): very conservative —'
          ' requires much more spend for 80% power.'
      ),
      spend_high=(
          '⚠ Simulated spend is >2× the starting plan: check whether treatment'
          ' geos can deliver this volume.'
      ),
      spend_low=(
          '⚠ Simulated spend is <0.5× the starting plan: check whether the'
          ' test reaches enough power.'
      ),
      conservative_cpic=(
          f'ℹ Target CpIC ({{cpic}}) is above {plan_ref} (conservative'
          ' assumption).'
      ),
      aligned=aligned,
  )
