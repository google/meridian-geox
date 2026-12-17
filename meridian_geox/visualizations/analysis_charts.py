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

"""Altair charts for the GeoX analysis report."""

from collections.abc import Mapping, Sequence
import json
import math
import statistics
from typing import Any

import altair as alt
from meridian_geox import api
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
import numpy as np
import pandas as pd

_WIDTH = charts.DEFAULT_WIDTH
_HEIGHT = charts.DEFAULT_HEIGHT
_SPEND_PRETEST_LOOKBACK_DAYS = 28
_PILL_HEIGHT = 18
_PILL_Y = 11
_PILL_WIDTH = 62
_PILL_PADDING = 14
_PILL_STAGGER_Y = _PILL_Y + _PILL_HEIGHT + 4
_INFINITE_CI_PAD_FRACTION = 0.05


def _frame_with_dates(df: pd.DataFrame) -> pd.DataFrame:
  """Returns a copy of `df` with its datetime index moved into a `date` col."""
  frame = df.copy()
  frame.index = pd.to_datetime(frame.index)
  return frame.rename_axis('date').reset_index()


def _axis_currency(symbol: str) -> str:
  """' ($)' after an axis title of conversion value, or '' without a symbol."""
  return f' ({symbol})' if symbol else ''


def _ci_band_frame(
    frame: pd.DataFrame,
    value_columns: Sequence[str],
    digits: int = 0,
    *,
    anchors: Sequence[float] = (),
    symbol: str = '',
) -> pd.DataFrame:
  """Returns finite CI band rows with raw-bound tooltip labels.

  Clamps one-sided `-inf`/`+inf` bounds to the finite data range (including any
  reference `anchors` such as zero or a target line) for Vega-Lite area
  geometry while preserving `'-∞'`/`'∞'` in `lower_label`/`upper_label`.

  Args:
    frame: Source DataFrame containing `date`, `lower_bound`, and `upper_bound`.
    value_columns: Primary value columns used to anchor clamped edge bounds.
    digits: Decimal precision for finite tooltip labels.
    anchors: Optional finite y-axis reference values that clamped infinite
      bounds must extend past (for example `0.0` or `target_icpd`).
    symbol: Currency symbol of the labels, for conversion value.

  Returns:
    A DataFrame with columns `['date', 'lower_bound', 'upper_bound',
    'lower_label', 'upper_label']`.
  """
  empty_cols = [
      'date',
      'lower_bound',
      'upper_bound',
      'lower_label',
      'upper_label',
  ]
  band = frame[['date', 'lower_bound', 'upper_bound']].dropna(
      subset=['lower_bound', 'upper_bound']
  )
  if band.empty:
    return pd.DataFrame(columns=empty_cols)
  band = band.copy()
  lower = band['lower_bound'].astype(float)
  upper = band['upper_bound'].astype(float)
  finite_chunks = [
      frame[col].astype(float)[np.isfinite(frame[col].astype(float))]
      for col in value_columns
  ]
  finite_chunks.extend([lower[np.isfinite(lower)], upper[np.isfinite(upper)]])
  finite_values = (
      pd.concat(finite_chunks) if finite_chunks else pd.Series(dtype=float)
  )
  if finite_values.empty:
    return pd.DataFrame(columns=empty_cols)
  low_ref = float(finite_values.min())
  high_ref = float(finite_values.max())
  finite_anchors = [float(a) for a in anchors if np.isfinite(a)]
  if finite_anchors:
    low_ref = min(low_ref, *finite_anchors)
    high_ref = max(high_ref, *finite_anchors)
  span = high_ref - low_ref
  pad = span * _INFINITE_CI_PAD_FRACTION if span > 0 else 1.0
  band['lower_label'] = [
      report_text.format_money(float(v), symbol, digits) for v in lower
  ]
  band['upper_label'] = [
      report_text.format_money(float(v), symbol, digits) for v in upper
  ]
  band['lower_bound'] = np.where(lower == -np.inf, low_ref - pad, lower)
  band['upper_bound'] = np.where(upper == np.inf, high_ref + pad, upper)
  valid = (
      np.isfinite(band['lower_bound'])
      & np.isfinite(band['upper_bound'])
      & (band['lower_bound'] <= band['upper_bound'])
  )
  return band[valid]


def _date_label(value: Any) -> str:
  """'Apr 3, 2020', the date in a hover tooltip."""
  day = pd.Timestamp(value)
  return f'{day:%b} {day.day}, {day.year}'


def _date_tip(
    value: Any, window: report_data.AnalysisWindow
) -> dict[str, str]:
  """Hover date row: 'Date: Apr 3, 2020', or weekly the whole week.

  A weekly row reads 'Week: Apr 20 – Apr 26, 2020', so it matches takeaways
  that name the week's last day.

  Args:
    value: Date of the data point; a week's start for weekly data.
    window: Analysis date window, for the data's period.

  Returns:
    The tooltip row as `{title: text}`.
  """
  if not window.is_weekly:
    return {'Date': _date_label(value)}
  start = pd.Timestamp(value)
  end = start + pd.Timedelta(days=window.interval_days - 1)
  return {'Week': report_text.date_range(start, end)}


def _date_tooltip(
    frame: pd.DataFrame, window: report_data.AnalysisWindow
) -> tuple[pd.DataFrame, alt.Tooltip]:
  """Frame and date tooltip of a layer, with a `week_label` column weekly."""
  if not window.is_weekly:
    return frame, charts.DATE_TOOLTIP
  frame = frame.assign(
      week_label=[_date_tip(d, window)['Week'] for d in frame['date']]
  )
  return frame, alt.Tooltip('week_label:N', title='Week')


def _ci_tips(
    lower: Any, upper: Any, digits: int, symbol: str = ''
) -> dict[str, str]:
  """CI lower/upper tooltip rows ('∞' for an unbounded side), if any CI."""
  if pd.isna(lower) or pd.isna(upper):
    return {}
  return {
      'CI lower': report_text.format_money(float(lower), symbol, digits),
      'CI upper': report_text.format_money(float(upper), symbol, digits),
  }


def _hover_guide(
    dates: Sequence[Any], tips: Sequence[Mapping[str, str]]
) -> alt.Chart:
  """Nearest-date guide lines with one tooltip per date, as in v3.

  Hovering anywhere snaps to the nearest date (a day, or a week for weekly
  data), shows a grey guide line and the date's tooltip. Dates can carry
  different rows (for example the CI only from Test start on): each distinct
  set of rows gets its own object in a Vega expression, which keeps the rows
  in order (the chart JSON sorts data keys, so the objects cannot live in the
  data).

  Args:
    dates: Date of each guide line.
    tips: Tooltip rows of each date, in display order.

  Returns:
    The guide layer.
  """
  hover = alt.selection_point(
      fields=['date'], nearest=True, on='pointerover', clear='pointerout',
      empty=False,
  )
  titles: list[str] = []
  kinds: list[tuple[str, ...]] = []
  for tip in tips:
    titles.extend(t for t in tip if t not in titles)
    if tuple(tip) not in kinds:
      kinds.append(tuple(tip))
  field = {title: f'tip_{i}' for i, title in enumerate(titles)}
  rows = pd.DataFrame({
      'date': list(dates),
      'tip_kind': [kinds.index(tuple(tip)) for tip in tips],
      **{field[t]: [tip.get(t) for tip in tips] for t in titles},
  })

  def tooltip_object(kind: tuple[str, ...]) -> str:
    pairs = (
        f'{json.dumps(t, ensure_ascii=False)}: datum[{json.dumps(field[t])}]'
        for t in kind
    )
    return '{' + ', '.join(pairs) + '}'

  expr = tooltip_object(kinds[-1])
  for i in range(len(kinds) - 2, -1, -1):
    expr = f'datum.tip_kind === {i} ? {tooltip_object(kinds[i])} : {expr}'
  return (
      alt.Chart(rows)
      .transform_calculate(tooltip=expr)
      .mark_rule(color=charts.GREY_700)
      .encode(
          x='date:T',
          opacity=alt.condition(hover, alt.value(0.5), alt.value(0.0)),
          tooltip=alt.Tooltip('tooltip:N'),
      )
      .add_params(hover)
  )


def _spend_hover_guide(
    frame: pd.DataFrame, groups: Sequence[str], is_weekly: bool
) -> alt.Chart:
  """Nearest-date guide on the spend chart: each group's spend and index."""
  cadence = 'weekly' if is_weekly else 'daily'
  wide = frame.pivot_table(
      index='date', columns='group', values=['spend', 'index'], aggfunc='sum'
  )
  tips = []
  for day in wide.index:
    tip = {'Date': _date_label(day)}
    for group in groups:
      if ('spend', group) not in wide.columns:
        continue
      spend = wide.at[day, ('spend', group)]
      index = wide.at[day, ('index', group)]
      if pd.isna(spend) or pd.isna(index):
        continue
      tip[f'{group} {cadence} spend'] = (
          f'{report_text.format_number(float(spend), 0)} (index {index:.0f})'
      )
    tips.append(tip)
  return _hover_guide(list(wide.index), tips)


def _ci_band_chart(
    band_data: pd.DataFrame,
    *,
    color: str,
    window: report_data.AnalysisWindow,
) -> alt.Chart:
  """Returns a shaded CI area layer (or vertical whisker for 1-point data)."""
  band_data, date_tooltip = _date_tooltip(band_data, window)
  chart = alt.Chart(band_data)
  marked = (
      chart.mark_bar(color=color, opacity=0.45, size=3)
      if len(band_data) == 1
      else chart.mark_area(color=color, opacity=0.15)
  )
  return marked.encode(
      x='date:T',
      y='lower_bound:Q',
      y2='upper_bound:Q',
      tooltip=[
          date_tooltip,
          alt.Tooltip('lower_label:N', title='CI lower'),
          alt.Tooltip('upper_label:N', title='CI upper'),
      ],
  )


def _ci_band_layer(
    frame: pd.DataFrame,
    value_columns: Sequence[str],
    *,
    color: str,
    digits: int,
    window: report_data.AnalysisWindow,
    symbol: str = '',
) -> alt.Chart:
  """Returns a shaded confidence-interval area layer with raw-bound tooltips."""
  return _ci_band_chart(
      _ci_band_frame(frame, value_columns, digits=digits, symbol=symbol),
      color=color,
      window=window,
  )


def _phase_layers(
    window: report_data.AnalysisWindow,
    *,
    include_test: bool = True,
) -> list[alt.Chart]:
  """Shaded test and cooldown background bands."""
  exclusive_end = window.start + pd.Timedelta(days=window.observed_days)
  rows: list[dict[str, object]] = []
  if include_test:
    test_rect_end = (
        window.cooldown_start if window.has_cooldown else exclusive_end
    )
    rows.append({
        'start': window.start,
        'end': test_rect_end,
        'phase': 'Test',
    })
  if window.has_cooldown:
    rows.append({
        'start': window.cooldown_start,
        'end': exclusive_end,
        'phase': 'Cooldown',
    })
  if not rows:
    return []
  frame = pd.DataFrame(rows)
  return [
      alt.Chart(frame)
      .mark_rect(opacity=0.5)
      .encode(
          x='start:T',
          x2='end:T',
          color=alt.Color(
              'phase:N',
              legend=None,
              scale=alt.Scale(
                  domain=['Test', 'Cooldown'],
                  range=[charts.TEST_COLOR, charts.COOLDOWN_COLOR],
              ),
          ),
          tooltip=[alt.Tooltip('phase:N', title='Period')],
      )
  ]


def _pill_layers(
    frame: pd.DataFrame, y_pos: int
) -> tuple[alt.Chart, alt.Chart]:
  """Returns `(pills, labels)` layers positioned at fixed pixel `y_pos`."""
  pills = (
      alt.Chart(frame)
      .mark_rect(
          width=_PILL_WIDTH,
          height=_PILL_HEIGHT,
          cornerRadius=4,
          color=charts.GREY_200,
      )
      .encode(x='date:T', y=alt.value(y_pos))
  )
  labels = (
      alt.Chart(frame)
      .mark_text(
          align='center',
          baseline='middle',
          font=charts.FONT,
          fontSize=10,
          color=charts.GREY_900,
      )
      .encode(x='date:T', y=alt.value(y_pos), text='label:N')
  )
  return pills, labels


def _milestone_layers(
    window: report_data.AnalysisWindow,
    x_start: pd.Timestamp,
    *,
    include_test_start: bool = True,
) -> list[alt.Chart]:
  """Vertical dashed boundary rules with pill labels for Test start/Cooldown."""
  stagger_cooldown = False
  rows: list[dict[str, object]] = (
      [{'date': window.start, 'label': 'Test start'}]
      if include_test_start
      else []
  )
  if window.has_cooldown:
    exclusive_end = window.start + pd.Timedelta(days=window.observed_days)
    span_start = min(x_start, window.start)
    span_seconds = (exclusive_end - span_start).total_seconds()
    gap_seconds = (window.cooldown_start - window.start).total_seconds()
    pixel_gap = (
        _WIDTH * gap_seconds / span_seconds if span_seconds > 0 else _WIDTH
    )
    # Only a Test start pill can collide with the Cooldown pill.
    stagger_cooldown = (
        include_test_start and pixel_gap < _PILL_WIDTH + _PILL_PADDING
    )
    rows.append({'date': window.cooldown_start, 'label': 'Cooldown'})
  if not rows:
    return []
  frame = pd.DataFrame(rows)
  rules = charts.rule(frame, charts.GREY_700, [4, 3], x='date:T')
  if not stagger_cooldown:
    return [rules, *_pill_layers(frame, _PILL_Y)]
  return [
      rules,
      *_pill_layers(frame.iloc[[0]], _PILL_Y),
      *_pill_layers(frame.iloc[[1]], _PILL_STAGGER_Y),
  ]


def observed_counterfactual_chart(
    metrics: api.AnalysisMetrics,
    window: report_data.AnalysisWindow,
    *,
    group_label: str = 'Treatment',
    response_is_value: bool = False,
    currency_symbol: str = '',
) -> alt.LayerChart | None:
  """Plots treatment conversions against the modelled counterfactual.

  Args:
    metrics: Per-cell analysis metrics containing `counterfactual_conversions`.
    window: Analysis date window for phase shading and boundary markers.
    group_label: Display label for the treatment series in hover tooltips.
    response_is_value: Whether conversions represent monetary value.
    currency_symbol: Currency of the conversion value, shown on the axis and
      in the tooltips.

  Returns:
    A layered Altair chart, or `None` when `counterfactual_conversions` is
    empty.
  """
  source = metrics.counterfactual_conversions
  if source is None or source.empty:
    return None
  frame = _frame_with_dates(source)
  frame = frame[frame['date'] <= window.end]
  if frame.empty:
    return None

  observed_label = f'{group_label} (observed)'
  counterfactual_label = 'Counterfactual (no ads change)'
  long = frame.melt(
      id_vars=['date'],
      value_vars=['observed', 'counterfactual'],
      var_name='series',
      value_name='conversions',
  )
  long['series'] = long['series'].map({
      'observed': observed_label,
      'counterfactual': counterfactual_label,
  })
  long, date_tooltip = _date_tooltip(long, window)
  symbol = currency_symbol if response_is_value else ''
  long['value_label'] = [
      report_text.format_money(float(v), symbol) for v in long['conversions']
  ]
  y_title = (
      f'Conversion value in treatment geos{_axis_currency(symbol)}'
      if response_is_value
      else 'Conversions in treatment geos'
  )

  band = _ci_band_layer(
      frame,
      ('observed', 'counterfactual'),
      color=charts.GREEN,
      digits=0,
      window=window,
      symbol=symbol,
  )
  lines = (
      alt.Chart(long)
      .mark_line(strokeWidth=1.8)
      .encode(
          x=charts.date_x(frame['date'] if window.is_weekly else None),
          y=alt.Y(
              'conversions:Q',
              title=y_title,
              scale=alt.Scale(zero=False),
          ),
          color=alt.Color(
              'series:N',
              legend=None,
              scale=alt.Scale(
                  domain=[counterfactual_label, observed_label],
                  range=[charts.GREEN, charts.OBSERVED_COLOR],
              ),
          ),
          strokeDash=alt.StrokeDash(
              'series:N',
              legend=None,
              scale=alt.Scale(
                  domain=[counterfactual_label, observed_label],
                  range=[[5, 3], [1, 0]],
              ),
          ),
          tooltip=[
              date_tooltip,
              alt.Tooltip('series:N', title='Series'),
              alt.Tooltip('value_label:N', title='Value'),
          ],
      )
  )
  x_start = pd.Timestamp(frame['date'].min())
  # As in v3: hovering anywhere snaps to the nearest date (day or week), shows
  # a guide line and one tooltip with both series, plus the CI from Test start
  # on.
  guide = _hover_guide(frame['date'], [
      {
          **_date_tip(row.date, window),
          'Observed': report_text.format_money(float(row.observed), symbol),
          'Counterfactual': report_text.format_money(
              float(row.counterfactual), symbol
          ),
          **_ci_tips(row.lower_bound, row.upper_bound, 0, symbol),
      }
      for row in frame.itertuples()
  ])
  return (
      alt.layer(
          *_phase_layers(window),
          band,
          lines,
          guide,
          *_milestone_layers(window, x_start),
      )
      .resolve_scale(color='independent')
      .properties(width=_WIDTH, height=_HEIGHT)
  )


def pointwise_chart(
    metrics: api.AnalysisMetrics,
    window: report_data.AnalysisWindow,
    *,
    experiment_type: api.ExperimentType = api.ExperimentType.HOLDBACK,
    response_is_value: bool = False,
    currency_symbol: str = '',
) -> alt.LayerChart | None:
  """Plots the per-period gap between observed and counterfactual conversions.

  Args:
    metrics: Per-cell analysis metrics containing `pointwise_difference`.
    window: Analysis date window for phase shading and boundary markers.
    experiment_type: Experiment type of the cell, controlling the y-axis label
      (`'Counterfactual − observed'` for go-dark vs. `'Observed −
      counterfactual'`).
    response_is_value: Whether conversions represent monetary value.
    currency_symbol: Currency of the conversion value, shown on the axis and
      in the tooltips.

  Returns:
    A layered Altair chart, or `None` when `pointwise_difference` is empty.
  """
  source = metrics.pointwise_difference
  if source is None or source.empty:
    return None
  frame = _frame_with_dates(source)
  frame = frame[frame['date'] <= window.end]
  if frame.empty:
    return None

  y_title = (
      'Counterfactual − observed'
      if experiment_type == api.ExperimentType.GO_DARK
      else 'Observed − counterfactual'
  )
  symbol = currency_symbol if response_is_value else ''
  band = _ci_band_layer(
      frame,
      ('difference',),
      color=charts.PURPLE,
      digits=1,
      window=window,
      symbol=symbol,
  )
  gap_label = 'Weekly gap' if window.is_weekly else 'Daily gap'
  frame, date_tooltip = _date_tooltip(frame, window)
  frame = frame.assign(difference_label=[
      report_text.format_money(float(v), symbol, 1) for v in frame['difference']
  ])
  line = (
      alt.Chart(frame)
      .mark_line(color=charts.PURPLE, strokeWidth=1.8)
      .encode(
          x=charts.date_x(frame['date'] if window.is_weekly else None),
          y=alt.Y(
              'difference:Q', title=y_title + _axis_currency(symbol)
          ),
          tooltip=[
              date_tooltip,
              alt.Tooltip('difference_label:N', title=gap_label),
          ],
      )
  )
  zero = charts.rule(
      pd.DataFrame({'y': [0.0]}), charts.GREY_700, [4, 3], y='y:Q'
  )
  x_start = pd.Timestamp(frame['date'].min())
  # As on the counterfactual chart: the gap and, after Test start, its CI.
  guide = _hover_guide(frame['date'], [
      {
          **_date_tip(row.date, window),
          y_title: report_text.format_money(
              float(row.difference), symbol, 1
          ),
          **_ci_tips(row.lower_bound, row.upper_bound, 1, symbol),
      }
      for row in frame.itertuples()
  ])
  return (
      alt.layer(
          *_phase_layers(window),
          band,
          zero,
          line,
          guide,
          *_milestone_layers(window, x_start),
      )
      .resolve_scale(color='independent')
      .properties(width=_WIDTH, height=_HEIGHT)
  )


def _labeled_y_rule(
    y: float, label: str, *, align: str = 'left', label_below: bool = False
) -> list[alt.Chart]:
  """Returns a dashed grey reference rule at `y` with a small end label.

  Args:
    y: Y value of the rule.
    label: Text drawn at the left (`align='left'`) or right end of the rule.
    align: Which end of the rule carries the label.
    label_below: Whether to draw the label below the rule instead of above.
  """
  frame = pd.DataFrame({'y': [y], 'label': [label]})
  text = (
      alt.Chart(frame)
      .mark_text(
          align=align,
          baseline='top' if label_below else 'bottom',
          dy=4 if label_below else -3,
          font=charts.FONT,
          fontSize=10,
          color=charts.GREY_700,
      )
      .encode(
          x=alt.value(4 if align == 'left' else _WIDTH),
          y='y:Q',
          text='label:N',
      )
  )
  return [charts.rule(frame, charts.GREY_700, [4, 3], y='y:Q'), text]


def spend_pacing_chart(
    spend: pd.DataFrame,
    window: report_data.AnalysisWindow,
    group_label: str = 'Treatment',
    *,
    planned_change: float | None = None,
) -> alt.LayerChart | None:
  """Plots treatment vs. control spend indexed to pretest = 100.

  Args:
    spend: Pretest-indexed spend per group from `report_data.spend_by_group`
      with columns `['date', 'group', 'spend', 'index']`.
    window: Analysis date window.
    group_label: Treatment group label matching values in `spend['group']`
      (control is added automatically to the colour scale).
    planned_change: Planned relative change of treatment spend (for example
      `-1.0` for go-dark or `1.0` for +100% heavy-up); draws a dashed reference
      line at `100 * (1 + planned_change)` when set.

  Returns:
    A layered Altair chart, or `None` when `spend` is empty or lacks finite
    indexed treatment spend.
  """
  if spend.empty:
    return None
  frame = spend.copy()
  frame['date'] = pd.to_datetime(frame['date'])
  frame['index'] = frame['index'].astype(float)
  frame = frame[np.isfinite(frame['index']) & (frame['date'] <= window.end)]
  if frame.empty:
    return None

  pretest_dates = frame.loc[frame['date'] < window.start, 'date']
  lookback_anchor = window.start
  if not pretest_dates.empty:
    last_pretest = pd.Timestamp(pretest_dates.max())
    if last_pretest < window.start - pd.Timedelta(days=window.interval_days):
      lookback_anchor = last_pretest
  lookback_start = lookback_anchor - pd.Timedelta(
      days=_SPEND_PRETEST_LOOKBACK_DAYS
  )
  frame = frame[frame['date'] >= lookback_start]

  present = set(frame['group'])
  if group_label not in present:
    return None
  color_domain = [group_label]
  color_range = [charts.treatment_color(0)]
  if charts.CONTROL_LABEL in present:
    color_domain.append(charts.CONTROL_LABEL)
    color_range.append(charts.CONTROL_COLOR)

  y_title = (
      'Weekly spend (pretest = 100)'
      if window.is_weekly
      else 'Daily spend (pretest = 100)'
  )
  line = (
      alt.Chart(frame)
      .mark_line(strokeWidth=1.8)
      .encode(
          x=charts.date_x(frame['date'] if window.is_weekly else None),
          y=alt.Y('index:Q', title=y_title),
          color=alt.Color(
              'group:N',
              title=None,
              scale=alt.Scale(domain=color_domain, range=color_range),
              legend=alt.Legend(
                  orient='bottom',
                  direction='horizontal',
                  symbolType='stroke',
              ),
          ),
          tooltip=[
              charts.DATE_TOOLTIP,
              alt.Tooltip('group:N', title='Group'),
              alt.Tooltip('spend:Q', title='Spend', format=',.0f'),
              alt.Tooltip(
                  'index:Q', title='Index (pretest = 100)', format='.0f'
              ),
          ],
      )
  )
  layers: list[alt.Chart] = [*_phase_layers(window)]
  if planned_change is not None:
    level = 100.0 * (1.0 + planned_change)
    layers.extend(
        _labeled_y_rule(
            level, f'Planned treatment level ({level:.0f})', align='right'
        )
    )
  # Draw spend lines above the planned rule so a go-dark level at 0 stays clear.
  x_start = pd.Timestamp(frame['date'].min())
  layers.extend([
      line,
      _spend_hover_guide(frame, color_domain, window.is_weekly),
      *_milestone_layers(window, x_start),
  ])
  return (
      alt.layer(*layers)
      .resolve_scale(color='independent')
      .properties(width=_WIDTH, height=_HEIGHT)
  )


def _windowed_series(
    source: pd.DataFrame | None,
    window: report_data.AnalysisWindow,
    value_column: str,
) -> pd.DataFrame | None:
  """Returns in-window rows of `source` with finite values and a `date` column.

  Uses `report_data.window_frame`, like the cumulative summaries, and returns
  `None` when no rows fall inside the window or the last one is non-finite, so
  a chart is drawn exactly when its takeaway is.

  Args:
    source: Cumulative series indexed by date.
    window: Analysis date window.
    value_column: Column holding the plotted values.
  """
  sliced = report_data.window_frame(source, window)
  if sliced is None:
    return None
  values = sliced[value_column].astype(float)
  if not np.isfinite(values.iloc[-1]):
    return None
  frame = sliced.assign(**{value_column: values})[values.abs() < np.inf]
  return frame.rename_axis('date').reset_index()


def _has_negative(values: pd.Series, band_data: pd.DataFrame) -> bool:
  """Whether the plotted series or its clamped CI lower bound drops below 0."""
  return bool(
      (values < 0).any()
      or (not band_data.empty and (band_data['lower_bound'] < 0).any())
  )


def _target_label_below(
    target_y: float, values: pd.Series, band_data: pd.DataFrame
) -> bool:
  """Places the target label below the rule when near the top of the y-axis."""
  y_min = min(0.0, target_y, float(values.min()))
  y_max = max(0.0, target_y, float(values.max()))
  if not band_data.empty:
    y_min = min(y_min, float(band_data['lower_bound'].min()))
    y_max = max(y_max, float(band_data['upper_bound'].max()))
  span = y_max - y_min
  return span == 0 or target_y >= y_max - 0.1 * span


def _cumulative_chart(
    frame: pd.DataFrame,
    value_column: str,
    window: report_data.AnalysisWindow,
    *,
    y_title: str,
    tooltip_title: str,
    digits: int,
    target: tuple[float, str] | None = None,
    symbol: str = '',
) -> alt.LayerChart:
  """Returns a purple cumulative series layered with its CI band and markers.

  A single period draws a point with a CI whisker instead of a line and area.
  A dashed zero rule appears only when the series or band dips below zero.

  Args:
    frame: Rows from `_windowed_series`.
    value_column: Column holding the plotted values.
    window: Analysis date window for cooldown shading and boundary markers.
    y_title: Y-axis title.
    tooltip_title: Tooltip title for the plotted value.
    digits: Decimal precision for value and CI tooltips.
    target: Optional `(y, label)` for a dashed target rule. The zero rule is
      then drawn lighter so the target stands out.
    symbol: Currency symbol of the tooltip values, for conversion value.
  """
  anchors = (0.0,) if target is None else (0.0, target[0])
  band_data = _ci_band_frame(
      frame, (value_column,), digits=digits, anchors=anchors, symbol=symbol
  )
  frame = frame.assign(value_label=[
      report_text.format_money(float(v), symbol, digits)
      for v in frame[value_column]
  ])
  frame, date_tooltip = _date_tooltip(frame, window)
  layers: list[alt.Chart] = [
      *_phase_layers(window, include_test=False),
      _ci_band_chart(band_data, color=charts.PURPLE, window=window),
  ]
  if _has_negative(frame[value_column], band_data):
    zero_color = charts.GREY_700 if target is None else charts.GREY_500
    layers.append(
        charts.rule(pd.DataFrame({'y': [0.0]}), zero_color, [4, 3], y='y:Q')
    )
  if target is not None:
    layers.extend(
        _labeled_y_rule(
            *target,
            label_below=_target_label_below(
                target[0], frame[value_column], band_data
            ),
        )
    )
  layers.extend([
      alt.Chart(frame)
      .mark_line(
          color=charts.PURPLE,
          strokeWidth=1.8,
          point=(
              alt.OverlayMarkDef(color=charts.PURPLE)
              if len(frame) == 1
              else 'transparent'
          ),
      )
      .encode(
          x=charts.date_x(frame['date'] if window.is_weekly else None),
          y=alt.Y(f'{value_column}:Q', title=y_title),
          tooltip=[
              date_tooltip,
              alt.Tooltip('value_label:N', title=tooltip_title),
          ],
      ),
      *_milestone_layers(window, window.start, include_test_start=False),
  ])
  return (
      alt.layer(*layers)
      .resolve_scale(color='independent')
      .properties(width=_WIDTH, height=_HEIGHT)
  )


def cumulative_lift_chart(
    metrics: api.AnalysisMetrics,
    window: report_data.AnalysisWindow,
    *,
    response_is_value: bool = False,
    currency_symbol: str = '',
) -> alt.LayerChart | None:
  """Plots running cumulative incremental conversions over the analysis window.

  Args:
    metrics: Per-cell analysis metrics containing `cumulative_lift`.
    window: Analysis date window for cooldown shading and boundary markers.
    response_is_value: Whether conversions represent monetary value.
    currency_symbol: Currency of the conversion value, shown on the axis and
      in the tooltips.

  Returns:
    A layered Altair chart, or `None` when `cumulative_lift` has no rows inside
    `[window.start, window.end]` or its last row there is non-finite.
  """
  frame = _windowed_series(metrics.cumulative_lift, window, 'lift')
  if frame is None:
    return None
  kpi = report_text.AnalysisText(response_is_value=response_is_value).kpi
  symbol = currency_symbol if response_is_value else ''
  return _cumulative_chart(
      frame,
      'lift',
      window,
      y_title=f'Cumulative incremental {kpi}{_axis_currency(symbol)}',
      tooltip_title=(
          'Cumulative value' if response_is_value else 'Cumulative conversions'
      ),
      digits=0,
      symbol=symbol,
  )


def cumulative_icpd_chart(
    metrics: api.AnalysisMetrics,
    window: report_data.AnalysisWindow,
    *,
    target_cpic: float | None = None,
    response_is_value: bool = False,
    currency_symbol: str = '',
) -> alt.LayerChart | None:
  """Plots running cumulative iCPD over the analysis window.

  Args:
    metrics: Per-cell analysis metrics containing `cumulative_icpd`.
    window: Analysis date window for cooldown shading and boundary markers.
    target_cpic: Optional target cost per incremental conversion (CpIC);
      draws a dashed horizontal reference line at `1 / target_cpic` when set,
      labeled with the same precision as the efficiency takeaway.
    response_is_value: Whether conversions represent monetary value.
    currency_symbol: Currency prefix for y-axis and target label formatting.

  Returns:
    A layered Altair chart, or `None` when `cumulative_icpd` has no rows inside
    `[window.start, window.end]` or its last row there is non-finite.

  Raises:
    ValueError: If `target_cpic` is provided and not finite and positive.
  """
  summary = report_data.cumulative_efficiency_summary(
      metrics, window, target_cpic=target_cpic
  )
  frame = _windowed_series(metrics.cumulative_icpd, window, 'icpd')
  if summary is None or frame is None:
    return None

  text = report_text.AnalysisText(
      response_is_value=response_is_value,
      currency_symbol=currency_symbol,
  )
  target_icpd = summary.target_icpd
  max_abs = float(frame['icpd'].abs().max())
  digits = report_text.icpd_digits(
      max_abs if target_icpd is None else min(target_icpd, max_abs or np.inf),
      min_digits=text.icpd_min_digits,
  )
  target = None
  if target_icpd is not None and target_cpic is not None:
    _, target_digits = report_text.icpd_pair_digits(
        summary.final_icpd,
        target_icpd,
        meets_target=bool(summary.meets_target),
        min_digits=text.icpd_min_digits,
    )
    target = (
        target_icpd,
        text.target_icpd_label(float(target_cpic), digits=target_digits),
    )
  return _cumulative_chart(
      frame,
      'icpd',
      window,
      y_title=f'Incremental {text.kpi} {text.per_spend_unit}',
      tooltip_title='Cumulative iCPD',
      digits=digits,
      target=target,
  )


def effect_totals_chart(
    result: api.AnalysisResult,
    cell: str,
    *,
    response_is_value: bool = False,
    currency_symbol: str = '',
) -> alt.HConcatChart | None:
  """Plots counterfactual vs. observed totals next to the incremental effect.

  Left: total conversions in the cell's treatment geos over the analysis
  window, as expected without the change (counterfactual) and as observed.
  Right: the incremental effect with its confidence interval (counterfactual
  minus observed for go-dark cells). Unbounded CI sides are drawn to the edge
  of the axis, without an end cap. The right panel shows the reported lift
  estimate, which can differ from the left panel's difference when days with
  missing values are left out of the totals.

  Args:
    result: The analysis result.
    cell: The cell to plot.
    response_is_value: Whether conversions are monetary value.
    currency_symbol: Prefix of the values in value mode.

  Returns:
    The two-panel chart, or None when the cell has no finite window totals.

  Raises:
    ValueError: If `result` or its design has no cell named `cell`.
  """
  cell_types = report_data.experiment_types(result.analysis_config.design)
  if cell not in result.results or cell not in cell_types:
    raise ValueError(f'effect_totals_chart(): no cell {cell!r} in result.')
  text = report_text.AnalysisText(response_is_value, currency_symbol)
  symbol = currency_symbol if response_is_value else ''
  window = report_data.analysis_window(result)
  level = report_data.confidence_level(result)
  metrics = result.results[cell]
  window_total = report_data.window_totals(metrics, window)
  if window_total is None:
    return None
  go_dark = cell_types[cell] == api.ExperimentType.GO_DARK
  # Pre-formatted labels, as in AnalysisText.count(): 'B' for billions and
  # the sign before the currency symbol.
  total_frame = pd.DataFrame([
      {
          'row': series,
          'total': total,
          'total_label': report_text.short_money(total, symbol),
          'total_tip': report_text.format_money(total, symbol),
      }
      for series, total in (
          ('Counterfactual', window_total.counterfactual),
          ('Observed', window_total.observed),
      )
  ])
  height = 26 * len(total_frame)
  kpi = text.kpi[0].upper() + text.kpi[1:]
  duration = report_text.duration_label(
      window.observed_days, is_weekly=window.is_weekly
  )
  # The tooltip is on both layers, so hovering a label or a zero bar shows it.
  bars = alt.Chart(total_frame).encode(
      y=alt.Y('row:N', title=None, sort=None),
      x=alt.X(
          'total:Q',
          title=f'{kpi} in treatment geos, {duration}',
          axis=alt.Axis(format='~s'),
      ),
      tooltip=[
          alt.Tooltip('row:N', title='Series'),
          alt.Tooltip('total_tip:N', title='Total'),
      ],
  )
  left = alt.layer(
      bars.mark_bar(cornerRadiusEnd=3).encode(
          color=alt.Color(
              'row:N',
              legend=None,
              scale=alt.Scale(
                  domain=['Counterfactual', 'Observed'],
                  range=[charts.GREEN, charts.OBSERVED_COLOR],
              ),
          ),
      ),
      bars.mark_text(align='left', dx=4, fontSize=10).encode(
          text='total_label:N'
      ),
  ).properties(
      title=charts.title_params('Counterfactual vs. observed'),
      width=charts.DEFAULT_WIDTH // 2,
      height=height,
  )
  lift = metrics.lift
  point, lower, upper = (
      float(lift.point_estimate), float(lift.lower_bound),
      float(lift.upper_bound),
  )
  row: dict[str, str | float | None] = {
      'row': 'Incremental',
      'point_label': report_text.short_money(point, symbol),
      'point_tip': report_text.format_money(point, symbol),
      'lower_tip': report_text.format_money(lower, symbol),
      'upper_tip': report_text.format_money(upper, symbol),
  }
  # As in _ci_band_frame(): no whisker or caps for a NaN bound, a degenerate
  # one (lower = +inf or upper = -inf) or inverted bounds; the tooltip keeps
  # the reported values.
  has_ci = (
      not (math.isnan(lower) or math.isnan(upper))
      and lower != math.inf
      and upper != -math.inf
      and lower <= upper
  )
  # The label sits right of the interval, or of the point when it is outside
  # (OUTSIDE_CI), the upper bound is unbounded or there is no interval; at
  # zero ('n/a', '∞') when the point is not finite.
  label_x = 0.0
  if math.isfinite(point):
    label_x = (
        max(point, upper) if has_ci and math.isfinite(upper) else point
    )
  # Draw unbounded CI sides to the edge of the axis; the point stays put. An
  # interval that is not drawn does not stretch the axis.
  shown_bounds = (lower, upper) if has_ci else ()
  finite = [v for v in (point, *shown_bounds) if math.isfinite(v)] + [0.0]
  low, high = min(finite), max(finite)
  span = high - low
  # As in _ci_band_frame(): one unit of padding when nothing sets the scale.
  pad = span * _INFINITE_CI_PAD_FRACTION if span > 0 else 1.0

  def shown(value: float) -> float | None:
    # No NaN or infinite values in the JSON: missing marks are not drawn.
    return float(value) if math.isfinite(value) else None

  def clamped(value: float) -> float:
    return min(max(value, low - pad), high + pad)

  row.update(
      point=shown(point),
      lower=clamped(lower) if has_ci else None,
      upper=clamped(upper) if has_ci else None,
      # End caps only on finite bounds: an unbounded side stays open.
      lower_cap=shown(lower) if has_ci else None,
      upper_cap=shown(upper) if has_ci else None,
      label_x=label_x,
  )
  base = alt.Chart(pd.DataFrame([row])).encode(
      y=alt.Y('row:N', title=None, sort=None),
      tooltip=[
          alt.Tooltip('point_tip:N', title='Incremental'),
          alt.Tooltip('lower_tip:N', title='Lower bound'),
          alt.Tooltip('upper_tip:N', title='Upper bound'),
      ],
  )
  tick = base.mark_tick(color=charts.GREY_900, thickness=1.5, size=14)
  right = alt.layer(
      base.mark_bar(color=charts.ORANGE, opacity=0.9, height=14).encode(
          x=alt.X(
              'point:Q', title=f'Incremental {text.kpi} ({level:.0%} CI)',
              axis=alt.Axis(format='~s'),
          ),
      ),
      base.mark_rule(color=charts.GREY_900, strokeWidth=2).encode(
          x='lower:Q', x2='upper:Q'
      ),
      tick.encode(x='lower_cap:Q'),
      tick.encode(x='upper_cap:Q'),
      base.mark_text(align='left', dx=6, dy=-10, fontSize=10).encode(
          x='label_x:Q', text='point_label:N'
      ),
      charts.rule(pd.DataFrame({'x': [0.0]}), charts.GREY_700, x='x:Q'),
  ).properties(
      title=charts.title_params(
          'Incremental = '
          + ('counterfactual − observed' if go_dark
             else 'observed − counterfactual')
      ),
      width=charts.DEFAULT_WIDTH // 2,
      height=height,
  )
  return alt.hconcat(left, right, spacing=40)


# Illustrative chart colours, curve samples, reach in standard deviations on
# each side of the point, and chart size.
_DENSITY_FILL = '#D7AEFB'
_DENSITY_LINE = '#8430CE'
_DENSITY_SAMPLES = 91
_DENSITY_REACH_SDS = 4
_DENSITY_WIDTH, _DENSITY_HEIGHT = 400, 150


def density_chart(
    estimate: api.Estimate,
    *,
    level: float,
    x_title: str,
    value_format: str,
    target: float | None = None,
) -> alt.LayerChart | None:
  """Plots an illustrative curve around an estimate, with its CI shaded.

  This curve is for illustration purposes only to visually contextualize the
  reported point estimate and confidence interval, not to represent an exact
  probability or likelihood distribution. The GeoX library does not use a
  split-normal distribution anywhere; confidence intervals are derived without
  a normality assumption.

  Because GeoX CIs can be skewed, the visual shape uses a split-normal curve
  whose left and right standard deviations match each side of the reported CI
  at `level`, keeping the peak at the point estimate and the shaded region
  aligned with the reported CI bounds. A one-sided CI uses the one-sided
  critical value. The reported standard deviation is the fallback for an
  unbounded side or a bound on the wrong side of the point.

  Args:
    estimate: The estimate (for example iCPD or the relative lift).
    level: Confidence level of the reported CI.
    x_title: Axis title.
    value_format: d3 format of the axis and tooltip values.
    target: Optional target in the displayed units, drawn as a green rule.

  Returns:
    The chart, or None without a usable spread.
  """
  point, lower, upper = (
      estimate.point_estimate, estimate.lower_bound, estimate.upper_bound
  )
  if not (math.isnan(lower) or math.isnan(upper)):
    lower, upper = sorted((lower, upper))
  if not math.isfinite(point):
    return None
  # A one-sided CI (one unbounded side, TestType.ONE_SIDED) puts all of
  # 1 - level in its finite tail, as methodology/util.py does.
  one_sided = math.isinf(lower) != math.isinf(upper) and level > 0.5
  tail = 1 - level if one_sided else (1 - level) / 2
  z = statistics.NormalDist().inv_cdf(1 - tail)
  fallback = estimate.standard_deviation

  def side_sd(bound: float, below: bool) -> float | None:
    # Only a bound on its own side of the point sets that side's spread; a
    # bound on the other side (OUTSIDE_CI) uses the standard deviation.
    half_width = point - bound if below else bound - point
    if math.isfinite(half_width) and half_width > 0:
      return half_width / z
    if fallback and math.isfinite(fallback) and fallback > 0:
      return float(fallback)
    return None

  sd_low, sd_high = side_sd(lower, True), side_sd(upper, False)
  if sd_low is None or sd_high is None:
    return None
  low = point - _DENSITY_REACH_SDS * sd_low
  high = point + _DENSITY_REACH_SDS * sd_high
  grid = np.linspace(low, high, _DENSITY_SAMPLES)
  # The exact CI bounds and point, so the shading ends on the bounds.
  values = sorted({float(v) for v in grid} | {
      v for v in (lower, point, upper) if math.isfinite(v) and low <= v <= high
  })
  scale = 2 / ((sd_low + sd_high) * math.sqrt(2 * math.pi))
  rows = []
  for value in values:
    sd = sd_low if value < point else sd_high
    density = scale * math.exp(-0.5 * ((value - point) / sd) ** 2)
    rows.append({
        'x': value,
        'density': density,
        'in_ci': lower <= value <= upper,
    })
  frame = pd.DataFrame(rows).sort_values('x')
  x_axis = alt.X(
      'x:Q',
      title=x_title,
      axis=alt.Axis(format=value_format, tickCount=5, labelOverlap='greedy'),
  )
  layers: list[alt.Chart] = [
      alt.Chart(frame[frame['in_ci']])
      .mark_area(color=_DENSITY_FILL, opacity=0.55)
      .encode(x=x_axis, y=alt.Y('density:Q', axis=None, title=None)),
      alt.Chart(frame)
      .mark_line(color=_DENSITY_LINE, strokeWidth=2.2)
      .encode(
          x='x:Q',
          y='density:Q',
          tooltip=[alt.Tooltip('x:Q', title=x_title, format=value_format)],
      ),
      charts.rule(
          pd.DataFrame({'x': [point]}),
          _DENSITY_LINE,
          x='x:Q',
      ),
      charts.rule(pd.DataFrame({'x': [0.0]}), charts.GREY_700, [4, 4],
                  x='x:Q'),
  ]
  if target is not None:
    layers.append(
        charts.rule(pd.DataFrame({'x': [target]}), charts.GREEN, [4, 4],
                    x='x:Q')
    )
  return alt.layer(*layers).properties(
      width=_DENSITY_WIDTH, height=_DENSITY_HEIGHT
  )
