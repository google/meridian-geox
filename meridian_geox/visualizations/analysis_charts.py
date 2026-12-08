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

from collections.abc import Sequence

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


def _ci_band_frame(
    frame: pd.DataFrame, value_columns: Sequence[str], digits: int = 0
) -> pd.DataFrame:
  """Returns finite CI band rows with raw-bound tooltip labels.

  Clamps one-sided `-inf`/`+inf` bounds to the finite data range for Vega-Lite
  area geometry while preserving `'-∞'`/`'∞'` in `lower_label`/`upper_label`.

  Args:
    frame: Source DataFrame containing `date`, `lower_bound`, and `upper_bound`.
    value_columns: Primary value columns used to anchor clamped edge bounds.
    digits: Decimal precision for finite tooltip labels.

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
  span = high_ref - low_ref
  pad = span * _INFINITE_CI_PAD_FRACTION if span > 0 else 1.0
  band['lower_label'] = [
      report_text.format_number(float(v), digits=digits) for v in lower
  ]
  band['upper_label'] = [
      report_text.format_number(float(v), digits=digits) for v in upper
  ]
  band['lower_bound'] = np.where(lower == -np.inf, low_ref - pad, lower)
  band['upper_bound'] = np.where(upper == np.inf, high_ref + pad, upper)
  valid = (
      np.isfinite(band['lower_bound'])
      & np.isfinite(band['upper_bound'])
      & (band['lower_bound'] <= band['upper_bound'])
  )
  return band[valid]


def _ci_band_layer(
    frame: pd.DataFrame,
    value_columns: Sequence[str],
    *,
    color: str,
    digits: int,
) -> alt.Chart:
  """Returns a shaded confidence-interval area layer with raw-bound tooltips."""
  band_data = _ci_band_frame(frame, value_columns, digits=digits)
  return (
      alt.Chart(band_data)
      .mark_area(color=color, opacity=0.15)
      .encode(
          x='date:T',
          y='lower_bound:Q',
          y2='upper_bound:Q',
          tooltip=[
              charts.DATE_TOOLTIP,
              alt.Tooltip('lower_label:N', title='CI lower'),
              alt.Tooltip('upper_label:N', title='CI upper'),
          ],
      )
  )


def _phase_layers(window: report_data.AnalysisWindow) -> list[alt.Chart]:
  """Shaded test and cooldown background bands."""
  exclusive_end = window.start + pd.Timedelta(days=window.observed_days)
  test_rect_end = (
      window.cooldown_start if window.has_cooldown else exclusive_end
  )
  rows = [{
      'start': window.start,
      'end': test_rect_end,
      'phase': 'Test',
  }]
  if window.has_cooldown:
    rows.append({
        'start': window.cooldown_start,
        'end': exclusive_end,
        'phase': 'Cooldown',
    })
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
) -> list[alt.Chart]:
  """Vertical dashed boundary rules with pill labels for Test start/Cooldown."""
  stagger_cooldown = False
  rows: list[dict[str, object]] = [
      {'date': window.start, 'label': 'Test start'}
  ]
  if window.has_cooldown:
    exclusive_end = window.start + pd.Timedelta(days=window.observed_days)
    span_start = min(x_start, window.start)
    span_seconds = (exclusive_end - span_start).total_seconds()
    gap_seconds = (window.cooldown_start - window.start).total_seconds()
    pixel_gap = (
        _WIDTH * gap_seconds / span_seconds if span_seconds > 0 else _WIDTH
    )
    stagger_cooldown = pixel_gap < _PILL_WIDTH + _PILL_PADDING
    rows.append({'date': window.cooldown_start, 'label': 'Cooldown'})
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
) -> alt.LayerChart | None:
  """Plots treatment conversions against the modelled counterfactual.

  Args:
    metrics: Per-cell analysis metrics containing `counterfactual_conversions`.
    window: Analysis date window for phase shading and boundary markers.
    group_label: Display label for the treatment series in hover tooltips.
    response_is_value: Whether conversions represent monetary value.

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
  y_title = (
      'Conversion value in treatment geos'
      if response_is_value
      else 'Conversions in treatment geos'
  )

  band = _ci_band_layer(
      frame, ('observed', 'counterfactual'), color=charts.GREEN, digits=0
  )
  lines = (
      alt.Chart(long)
      .mark_line(strokeWidth=1.8)
      .encode(
          x=charts.DATE_X,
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
              charts.DATE_TOOLTIP,
              alt.Tooltip('series:N', title='Series'),
              alt.Tooltip('conversions:Q', title='Value', format=',.0f'),
          ],
      )
  )
  x_start = pd.Timestamp(frame['date'].min())
  return (
      alt.layer(
          *_phase_layers(window),
          band,
          lines,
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
) -> alt.LayerChart | None:
  """Plots the per-period gap between observed and counterfactual conversions.

  Args:
    metrics: Per-cell analysis metrics containing `pointwise_difference`.
    window: Analysis date window for phase shading and boundary markers.
    experiment_type: Experiment type of the cell, controlling the y-axis label
      (`'Counterfactual − observed'` for go-dark vs. `'Observed −
      counterfactual'`).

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
  band = _ci_band_layer(
      frame, ('difference',), color=charts.PURPLE, digits=1
  )
  gap_label = 'Weekly gap' if window.is_weekly else 'Daily gap'
  line = (
      alt.Chart(frame)
      .mark_line(color=charts.PURPLE, strokeWidth=1.8)
      .encode(
          x=charts.DATE_X,
          y=alt.Y('difference:Q', title=y_title),
          tooltip=[
              charts.DATE_TOOLTIP,
              alt.Tooltip('difference:Q', title=gap_label, format=',.1f'),
          ],
      )
  )
  zero = charts.rule(
      pd.DataFrame({'y': [0.0]}), charts.GREY_700, [4, 3], y='y:Q'
  )
  x_start = pd.Timestamp(frame['date'].min())
  return (
      alt.layer(
          *_phase_layers(window),
          band,
          zero,
          line,
          *_milestone_layers(window, x_start),
      )
      .resolve_scale(color='independent')
      .properties(width=_WIDTH, height=_HEIGHT)
  )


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
          x=charts.DATE_X,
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
    planned = pd.DataFrame({
        'y': [level],
        'label': [f'Planned treatment level ({level:.0f})'],
    })
    layers.extend([
        charts.rule(planned, charts.GREY_700, [4, 3], y='y:Q'),
        alt.Chart(planned)
        .mark_text(
            align='right',
            baseline='bottom',
            dy=-3,
            font=charts.FONT,
            fontSize=10,
            color=charts.GREY_700,
        )
        .encode(x=alt.value(_WIDTH), y='y:Q', text='label:N'),
    ])
  # Draw spend lines above the planned rule so a go-dark level at 0 stays clear.
  x_start = pd.Timestamp(frame['date'].min())
  layers.extend([line, *_milestone_layers(window, x_start)])
  return (
      alt.layer(*layers)
      .resolve_scale(color='independent')
      .properties(width=_WIDTH, height=_HEIGHT)
  )
