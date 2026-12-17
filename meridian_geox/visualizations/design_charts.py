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

"""Altair charts for the GeoX design HTML report."""

import calendar
from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import json
import math
import re
import statistics
import types

import altair as alt
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
import pandas as pd

_WEEKDAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')
_PHASE_YELLOW = '#FDD663'
_MONTH_WIDTH = 210
_CELL_HEIGHT = 30
_MAX_MONTHS_PER_ROW = 3
_SENSITIVITY_WIDTH = 440
_SENSITIVITY_HEIGHT = 230
_HIGH_CONFIDENCE_FILL = '#E6F4EA'

# Geos flagged by the data quality checks.
_FLAGGED_COLOR = '#F29900'
# Legend label and colour of each pretest data status, in legend order.
_GEO_STATUS_STYLES = types.MappingProxyType({
    report_data.GeoStatus.HAS_DATA: (
        report_text.HAS_DATA_LABEL,
        charts.DARK_BLUE,
    ),
    report_data.GeoStatus.FLAGGED: (
        report_text.FLAGGED_LABEL,
        _FLAGGED_COLOR,
    ),
    report_data.GeoStatus.NO_CONVERSIONS: (
        report_text.NO_CONVERSIONS_LABEL,
        charts.RED,
    ),
    report_data.GeoStatus.USER_EXCLUDED: (
        report_text.USER_EXCLUDED_LABEL,
        charts.GREY_700,
    ),
})
_PANEL_WIDTH = maps.DEFAULT_WIDTH
_PANEL_HEIGHT = 110
_HEATMAP_WIDTH = 390
_HEATMAP_ROW_HEIGHT = 15
_ZERO_WEEK_COLOR = '#FCE8E6'
# Upper quantile of positive cells for clamping the tracking-gaps color scale.
_GAPS_COLOR_QUANTILE = 0.95

# Vega signal of the tradeoff chart's y axis and its values.
_TRADEOFF_VIEW = 'geox_tradeoff_view'
_MDE_VIEW = 'mde'
_CPIC_VIEW = 'cpic'
_TRADEOFF_WIDTH = 380
_TRADEOFF_HEIGHT = 260
# Pills of the y axis toggle, in pixels; label widths are estimated from their
# length at a 12px font.
_TOGGLE_HEIGHT = 26
_TOGGLE_PROMPT_WIDTH = 44
_TOGGLE_CHAR_WIDTH = 7
_TOGGLE_PADDING = 22
_TOGGLE_GAP = 6
# Bubble area range in square pixels, and the area without treatment shares.
_BUBBLE_SIZES = (40, 640)
_BUBBLE_SIZE = 200
# Share of each axis range added below and above the bubbles.
_DOMAIN_PADDING = 0.1
# Bubbles closer than these shares of the plot width and height would overlap
# their labels, so they share one.
_LABEL_REACH_X = 0.25
_LABEL_REACH_Y = 0.07
# Part of the blues scheme for R² from the minimum to 1; its lightest end is
# barely visible on white.
_R2_SCHEME_EXTENT = (0.3, 1.0)
_GEOS_WIDTH = 300
_GEO_ROW_HEIGHT = 18
# Room past the longest bar or spend diamond for the percentage label.
_LABEL_ROOM = 1.3
_PRETEST_WIDTH = 400
_PRETEST_HEIGHT = 200
_SELECTED_DESIGN = f'datum.design_id == {charts.DESIGN_SELECTION}'
# Vertical step between the end labels of an AA drift chart's cells.
_END_LABEL_ROW = 14
# Treatment 1 (and single-cell 'Treatment') stay solid; other cells are dashed.
_SOLID_FIT_CELLS = frozenset({'Treatment', 'Treatment 1'})
_SOLID_DASH = (1, 0)
_CELL_DASH = (5, 3)

# Power simulator layout, curve grid, and normal-quantile constants.
_SIM_SURFACE = '#F8F9FA'
_SIM_TEXT = '#3C4043'
_SIM_WIDTH = 940
_SIM_SCORECARD_HEIGHT = 64
_SIM_KPI_XS = (94.0, 282.0, 470.0, 658.0, 846.0)
_SIM_BELL_WIDTH = 440
_SIM_ICPA_WIDTH = 400
_SIM_PANEL_HEIGHT = 190
_SIM_PANEL_SPACING = 48
_SIM_TAKEAWAY_HEIGHT = 59
# Guardrail ratios of the simulated iCPA to the planning iCPA, and of the
# simulated spend to the starting spend (see `report_text.SimulatorGuardrails`).
_SIM_CPIC_UNREALISTIC_RATIO = 0.5
_SIM_CPIC_OPTIMISTIC_RATIO = 0.95
_SIM_CPIC_CONSERVATIVE_RATIO = 1.05
_SIM_CPIC_VERY_CONSERVATIVE_RATIO = 2.0
_SIM_SPEND_HIGH_RATIO = 2.0
_SIM_SPEND_LOW_RATIO = 0.5
_SIM_PILL_HEIGHT = 26
_SIM_PILL_START_X = 40.0
_SIM_PILL_MIN_WIDTH = 84.0
_SIM_PILL_CHAR_WIDTH = 7.2
_SIM_PILL_PADDING = 24.0
_SIM_PILL_GAP = 8.0
_SIM_VCONCAT_SPACING = 14
_SIM_BELL_Z_STEPS = 121
_SIM_BELL_Z_LIMIT = 3.6
_SIM_ICPA_GRID_STEPS = 57
# Bell-panel labels past this share of the x-axis flip to right-aligned.
_SIM_LABEL_FLIP_SHARE = 0.85
# Relative tolerance of the iCPA comparisons, not of the chance bands.
_SIM_REL_TOL = 1e-9
# Power of the MDE and of the planning point, not the High band cutoff.
_SIM_HIGH_POWER = 0.8
# Worst case is the lower end of a 90% confidence interval.
_SIM_CI_LEVEL = 0.9
_SIM_Z_POWER_80 = statistics.NormalDist().inv_cdf(_SIM_HIGH_POWER)
_SIM_Z_CI90_ONE_SIDED = statistics.NormalDist().inv_cdf(_SIM_CI_LEVEL)
_SIM_Z_CI90_TWO_SIDED = statistics.NormalDist().inv_cdf(
    (1.0 + _SIM_CI_LEVEL) / 2.0
)
_SIM_HIGH_CUT = report_text.CHANCE_HIGH_CUT
_SIM_MEDIUM_CUT = report_text.CHANCE_MEDIUM_CUT
_SIM_PICKED_CELL = (
    '(isValid(sim_cell.cell) ?'
    ' (isArray(sim_cell.cell) ? sim_cell.cell[0] : sim_cell.cell) : null)'
)
_SIM_ACTIVE_CELL = (
    f'(isValid({_SIM_PICKED_CELL})'
    f' && indexof(datum.cand_cells, {_SIM_PICKED_CELL}) >= 0 ?'
    f' {_SIM_PICKED_CELL} : datum.default_cell)'
)


def _month_starts(
    start: datetime.date, end: datetime.date
) -> list[tuple[int, int]]:
  """Returns `(year, month)` pairs covering `[start, end]` inclusive."""
  months: list[tuple[int, int]] = []
  year, month = start.year, start.month
  while (year, month) <= (end.year, end.month):
    months.append((year, month))
    year, month = (year + 1, 1) if month == 12 else (year, month + 1)
  return months


def _phase_for_date(
    day: datetime.date, schedule: report_data.DesignSchedule
) -> str:
  """Returns the experiment phase label for `day`, or `'Not in test'`."""
  if (
      schedule.ramp_end is not None
      and schedule.start <= day <= schedule.ramp_end
  ):
    return 'Ramp-up'
  if (
      schedule.main_test_start is not None
      and schedule.main_test_start <= day <= schedule.test_end
  ):
    return 'Test'
  if (
      schedule.cooldown_start is not None
      and schedule.cooldown_end is not None
      and schedule.cooldown_start <= day <= schedule.cooldown_end
  ):
    return 'Cooldown'
  return charts.NOT_IN_TEST_LABEL


def _month_frame(
    year: int, month: int, schedule: report_data.DesignSchedule
) -> tuple[pd.DataFrame, int]:
  """Builds calendar rows and week-row count for one `(year, month)` grid."""
  first_weekday, n_days = calendar.monthrange(year, month)
  rows = [
      {
          'day': day_num,
          'day_label': report_text.day_date(
              current := datetime.date(year, month, day_num)
          ),
          'phase': _phase_for_date(current, schedule),
          'week': (day_num - 1 + first_weekday) // 7,
          'weekday_name': _WEEKDAYS[current.weekday()],
      }
      for day_num in range(1, n_days + 1)
  ]
  return pd.DataFrame(rows), (n_days - 1 + first_weekday) // 7 + 1


def _month_calendar(
    year: int,
    month: int,
    schedule: report_data.DesignSchedule,
    *,
    active_phases: tuple[tuple[str, str], ...],
) -> alt.LayerChart:
  """Builds a Monday-start single-month calendar layer chart."""
  frame, n_weeks = _month_frame(year, month, schedule)
  base = alt.Chart(frame).encode(
      x=alt.X(
          'weekday_name:O',
          title=None,
          sort=list(_WEEKDAYS),
          scale=alt.Scale(domain=list(_WEEKDAYS)),
          axis=alt.Axis(domain=False, ticks=False, orient='top', labelAngle=0),
      ),
      y=alt.Y(
          'week:O',
          title=None,
          scale=alt.Scale(domain=list(range(n_weeks))),
          axis=None,
      ),
      tooltip=[
          alt.Tooltip('day_label:N', title='Date'),
          alt.Tooltip('phase:N', title='Phase'),
      ],
  )
  background = base.mark_rect(fill='#FFFFFF', stroke='#E8EAED', strokeWidth=1)
  shaded = (
      base.transform_filter(f'datum.phase !== "{charts.NOT_IN_TEST_LABEL}"')
      .mark_rect(stroke='white', strokeWidth=2)
      .encode(
          color=alt.Color(
              'phase:N',
              legend=alt.Legend(orient='bottom', title=None),
              scale=alt.Scale(
                  domain=[label for label, _ in active_phases],
                  range=[color for _, color in active_phases],
              ),
          ),
      )
  )
  day_numbers = base.mark_text(fontSize=11).encode(
      text='day:Q',
      color=alt.condition(
          'datum.phase === "Test"',
          alt.value('white'),
          alt.value(charts.GREY_900),
      ),
  )
  return alt.layer(background, shaded, day_numbers).properties(
      title=alt.TitleParams(
          datetime.date(year, month, 1).strftime('%B %Y'),
          anchor='start',
          font=charts.FONT,
          fontSize=13,
          fontWeight=500,
          color='#3C4043',
      ),
      width=_MONTH_WIDTH,
      height=n_weeks * _CELL_HEIGHT,
  )


def test_calendar_chart(
    schedule: report_data.DesignSchedule,
) -> alt.TopLevelMixin:
  """Builds a Monday-start calendar highlighting ramp-up, test, and cooldown."""
  active_phases = tuple(
      (label, color)
      for label, color, active in (
          ('Ramp-up', _PHASE_YELLOW, schedule.ramp_days > 0),
          (
              'Test',
              charts.DARK_BLUE,
              schedule.duration_days > schedule.ramp_days,
          ),
          ('Cooldown', _PHASE_YELLOW, schedule.cooldown_days > 0),
      )
      if active
  )
  panels = [
      _month_calendar(year, month, schedule, active_phases=active_phases)
      for year, month in _month_starts(schedule.start, schedule.schedule_end)
  ]
  rows: list[alt.HConcatChart] = [
      alt.hconcat(*chunk, spacing=28)
      for chunk in (
          panels[i : i + _MAX_MONTHS_PER_ROW]
          for i in range(0, len(panels), _MAX_MONTHS_PER_ROW)
      )
  ]
  chart = rows[0] if len(rows) == 1 else alt.vconcat(*rows, spacing=20)
  return chart.configure_legend(symbolType='square')


def _stratum_label(stratum: int | float | None) -> str:
  """'Stratum 2', or '' for a geo outside the stratified sampling."""
  if stratum is None or pd.isna(stratum):
    return ''
  return f'Stratum {int(stratum)}'


def usable_geos_map(
    geo_frame: pd.DataFrame,
    map_config: maps.MapConfig,
    names: Mapping[str, str],
    *,
    is_weekly: bool = False,
) -> alt.LayerChart:
  """Colours every geo on the boundary map by its pretest data status.

  Args:
    geo_frame: Per-geo statuses and statistics from
      `report_data.geo_quality_frame`.
    map_config: Boundary polygons and projection of the map.
    names: Display name per location.
    is_weekly: Whether the statistics are per week rather than per day.

  Returns:
    The map, with the status legend under it.
  """
  locations = list(geo_frame['location'])
  frame = pd.DataFrame({
      'location': locations,
      'geo_name': [names.get(location, location) for location in locations],
      'status': [
          _GEO_STATUS_STYLES[status][0] for status in geo_frame['status']
      ],
      'stratum': [_stratum_label(stratum) for stratum in geo_frame['stratum']],
      'mean_conversions': geo_frame['mean_conversions'].to_numpy(),
      'cv_pct': (
          geo_frame['cv'].to_numpy(dtype=float, na_value=float('nan')) * 100
      ),
  })
  labels, colors = zip(*_GEO_STATUS_STYLES.values())
  cadence = 'weekly' if is_weekly else 'daily'
  tooltips = [
      alt.Tooltip('geo_name:N', title='Geo'),
      alt.Tooltip('location:N', title='Location'),
      alt.Tooltip('status:N', title='Status'),
  ]
  if any(frame['stratum']):
    tooltips.append(alt.Tooltip('stratum:N', title='Stratum'))
  tooltips.extend([
      alt.Tooltip(
          'mean_conversions:Q',
          title=f'Avg {cadence} conversions',
          format=',.1f',
      ),
      alt.Tooltip('cv_pct:Q', title='Volatility (CV %)', format='.1f'),
  ])
  return maps.choropleth(
      frame,
      map_config,
      color=alt.Color(
          'status:N',
          title=None,
          scale=alt.Scale(domain=list(labels), range=list(colors)),
          legend=alt.Legend(orient='bottom'),
      ),
      tooltip=tooltips,
  )


def _totals_panel(
    totals: pd.DataFrame,
    field: str,
    title: str,
    color: str,
    height: int,
    *,
    show_x_axis: bool = True,
) -> alt.LayerChart:
  """A line of one pretest total with red dots on the marked dates."""
  if show_x_axis:
    x_encoding = charts.DATE_X
  else:
    x_encoding = alt.X(
        'date:T', title=None, axis=alt.Axis(labels=False, ticks=False)
    )
  base = alt.Chart(totals).encode(
      x=x_encoding,
      y=alt.Y(f'{field}:Q', title=title, scale=alt.Scale(zero=False)),
      tooltip=[
          alt.Tooltip('date:T', title='Date'),
          alt.Tooltip(f'{field}:Q', title=title, format=',.0f'),
      ],
  )
  line = base.mark_line(color=color, strokeWidth=1.8, point='transparent')
  marked = base.transform_filter('datum.marked').mark_circle(
      color=charts.RED, opacity=1, size=90
  )
  return alt.layer(line, marked).properties(width=_PANEL_WIDTH, height=height)


def pretest_totals_chart(
    totals: pd.DataFrame,
    *,
    is_weekly: bool = False,
    currency_symbol: str = '',
) -> alt.TopLevelMixin:
  """Plots the pretest totals with the flagged and excluded dates marked.

  Args:
    totals: Per-date totals from `report_data.pretest_totals`.
    is_weekly: Whether the totals are per week rather than per day.
    currency_symbol: Currency of the spend, shown in its axis title.

  Returns:
    Spend above conversions if `totals` has spend, else conversions alone.
  """
  cadence = 'Weekly' if is_weekly else 'Daily'
  conversions_title = f'{cadence} conversions'
  if 'spend' not in totals.columns:
    return _totals_panel(
        totals,
        'conversions',
        conversions_title,
        charts.ORANGE,
        height=2 * _PANEL_HEIGHT,
    )
  currency = f' ({currency_symbol})' if currency_symbol else ''
  return alt.vconcat(
      _totals_panel(
          totals,
          'spend',
          f'{cadence} spend{currency}',
          charts.DARK_BLUE,
          height=_PANEL_HEIGHT,
          show_x_axis=False,
      ),
      _totals_panel(
          totals,
          'conversions',
          conversions_title,
          charts.ORANGE,
          height=_PANEL_HEIGHT,
      ),
      spacing=8,
  )


def geo_labels(
    geos: Sequence[str], names: Mapping[str, str]
) -> dict[str, str]:
  """Display label of each geo, in `geos` order without repeats.

  Geos that share a display name are told apart by their location.

  Args:
    geos: Locations of the geos.
    names: Display name per location.

  Returns:
    The label of each location.
  """
  unique_geos = list(dict.fromkeys(geos))
  display = [names.get(geo, geo) for geo in unique_geos]
  return {
      geo: name if display.count(name) == 1 else f'{name} ({geo})'
      for geo, name in zip(unique_geos, display, strict=True)
  }


def _heatmap_frame(
    anomalies: pd.DataFrame, geos: Sequence[str], names: Mapping[str, str]
) -> tuple[pd.DataFrame, list[str]]:
  """Rows of `geos` with display labels, and the labels in `geos` order.

  Args:
    anomalies: Geo-week frame from `report_data.geo_week_anomalies`.
    geos: Geos to show, in display order.
    names: Display name per location.

  Returns:
    The rows with `geo_name` and ISO `week` columns, and the row order.
  """
  labels = geo_labels(geos, names)
  frame = anomalies[anomalies['location'].isin(labels)].copy()
  frame['geo_name'] = frame['location'].map(labels)
  frame['week'] = pd.to_datetime(frame['week']).dt.strftime('%Y-%m-%d')
  return frame, list(labels.values())


def _heatmap_encodings(
    order: Sequence[str],
) -> tuple[alt.X, alt.Y, alt.Tooltip, alt.Tooltip]:
  """Week and geo axes and tooltips shared by the geo-week heatmaps."""
  return (
      alt.X('week:O', title='Pretest week', axis=alt.Axis(labelAngle=-45)),
      alt.Y(
          'geo_name:N',
          title=None,
          sort=list(order),
          axis=alt.Axis(labelLimit=170),
      ),
      alt.Tooltip('geo_name:N', title='Geo'),
      alt.Tooltip('week:O', title='Week of'),
  )


def tracking_gaps_heatmap(
    anomalies: pd.DataFrame, geos: Sequence[str], names: Mapping[str, str]
) -> alt.LayerChart:
  """Plots weekly conversions per geo, with weeks without any marked 0.

  Args:
    anomalies: Geo-week frame from `report_data.geo_week_anomalies`.
    geos: Geos to show, in display order (`report_data.heatmap_geos`).
    names: Display name per location.

  Returns:
    The heatmap.
  """
  frame, order = _heatmap_frame(anomalies, geos, names)
  x, y, geo_tooltip, week_tooltip = _heatmap_encodings(order)
  tooltips = [
      geo_tooltip,
      week_tooltip,
      alt.Tooltip('conversions:Q', title='Conversions', format=',.0f'),
  ]
  positive = frame.loc[frame['conversions'] > 0, 'conversions']
  if not positive.empty:
    color_scale = alt.Scale(
        scheme='blues',
        type='sqrt',
        domain=[0.0, float(positive.quantile(_GAPS_COLOR_QUANTILE))],
        clamp=True,
    )
  else:
    color_scale = alt.Scale(scheme='blues', type='sqrt')
  cells = (
      alt.Chart(frame)
      .mark_rect(stroke='white', strokeWidth=1)
      .encode(
          x=x,
          y=y,
          color=alt.condition(
              'datum.conversions <= 0',
              alt.value(_ZERO_WEEK_COLOR),
              alt.Color(
                  'conversions:Q',
                  title='Weekly conversions',
                  scale=color_scale,
                  legend=alt.Legend(format='~s'),
              ),
          ),
          tooltip=tooltips,
      )
  )
  zeros = (
      alt.Chart(frame)
      .transform_filter('datum.conversions <= 0')
      .mark_text(text='0', color=charts.RED, fontSize=10, fontWeight=700)
      .encode(x=x, y=y, tooltip=tooltips)
  )
  return alt.layer(cells, zeros).properties(
      width=_HEATMAP_WIDTH, height=_HEATMAP_ROW_HEIGHT * max(1, len(order))
  )


def unusual_weeks_heatmap(
    anomalies: pd.DataFrame, geos: Sequence[str], names: Mapping[str, str]
) -> alt.Chart:
  """Plots the robust z-score of every geo-week, red above and blue below.

  Marked weeks, which `report_data.geo_week_anomalies` leaves unscored, are
  grey.

  Args:
    anomalies: Geo-week frame from `report_data.geo_week_anomalies`.
    geos: Geos to show, in display order (`report_data.heatmap_geos`).
    names: Display name per location.

  Returns:
    The heatmap.
  """
  frame, order = _heatmap_frame(anomalies, geos, names)
  x, y, geo_tooltip, week_tooltip = _heatmap_encodings(order)
  return (
      alt.Chart(frame)
      .mark_rect(stroke='white', strokeWidth=1)
      .encode(
          x=x,
          y=y,
          color=alt.condition(
              'datum.marked',
              alt.value(charts.GREY_300),
              alt.Color(
                  'z:Q',
                  title='Unusualness (z)',
                  scale=alt.Scale(
                      scheme='redblue',
                      reverse=True,
                      domain=[-report_data.STRONG_Z, report_data.STRONG_Z],
                      clamp=True,
                  ),
              ),
          ),
          tooltip=[
              geo_tooltip,
              week_tooltip,
              alt.Tooltip('conversions:Q', title='Observed', format=',.0f'),
              alt.Tooltip('expected:Q', title='Expected', format=',.0f'),
              alt.Tooltip('z:Q', title='z', format='.2f'),
          ],
      )
      .properties(
          width=_HEATMAP_WIDTH, height=_HEATMAP_ROW_HEIGHT * max(1, len(order))
      )
  )


@dataclasses.dataclass(frozen=True)
class _TradeoffView:
  """One y axis of the tradeoff chart.

  Attributes:
    key: Value of `_TRADEOFF_VIEW` that shows the axis, and the column of the
      candidates on it.
    title: Axis title.
    label_expr: Vega expression of the axis labels.
    domain: Lowest and highest values on the axis (MDE as a fraction; iCPA in
      currency units).
    zone: Lowest and highest values of the ideal zone in the same units, or
      None without one.
  """

  key: str
  title: str
  label_expr: str
  domain: tuple[float, float]
  zone: tuple[float, float] | None


def _padded_domain(values: Sequence[float]) -> tuple[float, float]:
  """Axis range around `values` with room for the bubbles, from 0 up."""
  low, high = min(values), max(values)
  pad = (high - low or abs(high) or 1.0) * _DOMAIN_PADDING
  return max(0.0, low - pad), high + pad


def _ideal_zone(
    domain: tuple[float, float], goal: float | None, *, higher_is_better: bool
) -> tuple[float, float] | None:
  """Part of `domain` that meets `goal`, or None if no part does."""
  if goal is None:
    return None
  low, high = domain
  if higher_is_better:
    low = max(low, goal)
  else:
    high = min(high, goal)
  return (low, high) if low < high else None


def _bubble_labels(
    points: Sequence[tuple[float, float]],
    labels: Sequence[str],
    *,
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
) -> list[str]:
  """Bubble labels, one per group of bubbles too close to label apart.

  A bubble joins the group of the first earlier bubble within reach. That
  bubble, the best-ranked of the group, shows the labels of the whole group
  and the others show none.

  Args:
    points: (x, y) of each bubble, best-ranked first.
    labels: Label of each bubble.
    x_domain: Lowest and highest x on the axis.
    y_domain: Lowest and highest y on the axis.

  Returns:
    The label shown at each bubble.
  """
  scaled = [
      (
          (x - x_domain[0]) / (x_domain[1] - x_domain[0]),
          (y - y_domain[0]) / (y_domain[1] - y_domain[0]),
      )
      for x, y in points
  ]
  groups: dict[int, list[str]] = {}
  for i, (x, y) in enumerate(scaled):
    anchor = next(
        (
            j
            for j in groups
            if abs(x - scaled[j][0]) < _LABEL_REACH_X
            and abs(y - scaled[j][1]) < _LABEL_REACH_Y
        ),
        i,
    )
    groups.setdefault(anchor, []).append(labels[i])
  return ['  '.join(groups.get(i, ())) for i in range(len(labels))]


def _by_view(values: Sequence[str]) -> str:
  """Vega expression of the value for the shown tradeoff view.

  Args:
    values: Vega expression of the value in each view: the MDE view, then the
      max detectable iCPA view if the chart has it.

  Returns:
    The expression.
  """
  if len(values) == 1:
    return values[0]
  mde_value, cpic_value = values
  # A point selection's signal holds the selected values of each field.
  return (
      f"({_TRADEOFF_VIEW}.view && {_TRADEOFF_VIEW}.view[0] == '{_CPIC_VIEW}')"
      f' ? {cpic_value} : {mde_value}'
  )


def _view_selection() -> alt.Parameter:
  """The tradeoff view clicked in the toggle, the MDE view at first."""
  return alt.selection_point(
      name=_TRADEOFF_VIEW,
      fields=['view'],
      value=[{'view': _MDE_VIEW}],
      on='click[event.item && event.item.datum && event.item.datum.view]',
      clear=False,
      toggle=False,
      empty=False,
  )


def _view_toggle(
    views: Sequence[_TradeoffView], selection: alt.Parameter
) -> alt.LayerChart:
  """Pills under the chart title that switch the tradeoff chart's y axis."""
  pills = []
  left = _TOGGLE_PROMPT_WIDTH
  for view, label in zip(views, report_text.TRADEOFF_VIEW_LABELS, strict=True):
    width = _TOGGLE_CHAR_WIDTH * len(label) + _TOGGLE_PADDING
    pills.append({
        'view': view.key,
        'label': label,
        'left': left,
        'right': left + width,
        'center': left + width / 2,
    })
    left += width + _TOGGLE_GAP
  rows = alt.Chart(pd.DataFrame(pills))
  middle = alt.value(_TOGGLE_HEIGHT / 2)
  return alt.layer(
      rows.mark_rect(cornerRadius=_TOGGLE_HEIGHT / 2, cursor='pointer')
      .encode(
          x=alt.X('left:Q', scale=None, axis=None),
          x2='right',
          y=alt.value(0),
          y2=alt.value(_TOGGLE_HEIGHT),
          fill=alt.condition(
              selection, alt.value(charts.DARK_BLUE), alt.value('white')
          ),
          stroke=alt.condition(
              selection, alt.value(charts.DARK_BLUE), alt.value(charts.GREY_300)
          ),
      )
      .add_params(selection),
      rows.mark_text(fontSize=12, fontWeight=500, cursor='pointer').encode(
          x=alt.X('center:Q', scale=None, axis=None),
          y=middle,
          text='label:N',
          color=alt.condition(
              selection, alt.value('white'), alt.value(charts.GREY_900)
          ),
      ),
      alt.Chart(pd.DataFrame({'prompt': [report_text.TRADEOFF_VIEW_PROMPT]}))
      .mark_text(align='left', fontSize=12, color=charts.GREY_700)
      .encode(x=alt.value(0), y=middle, text='prompt:N'),
  ).properties(width=_TRADEOFF_WIDTH, height=_TOGGLE_HEIGHT)


def _tradeoff_frame(
    metrics: Sequence[report_data.CandidateMetrics], currency_symbol: str
) -> pd.DataFrame:
  """One row per candidate with its metrics and their tooltip texts."""
  cells = [
      report_text.candidate_cells(
          mde=m.summary.max_mde,
          spend=m.summary.total_spend,
          max_cpic=m.max_cpic,
          treatment_share=m.treatment_share,
          r2=m.r2,
          min_r2=m.min_r2,
          currency_symbol=currency_symbol,
      )
      for m in metrics
  ]
  return pd.DataFrame({
      'design_id': [m.summary.design_id for m in metrics],
      'name': [m.summary.name for m in metrics],
      'spend': [m.summary.total_spend for m in metrics],
      _MDE_VIEW: [m.summary.max_mde for m in metrics],
      _CPIC_VIEW: [m.max_cpic for m in metrics],
      'share': [m.treatment_share for m in metrics],
      'r2': [m.r2 for m in metrics],
      'spend_text': [c.spend for c in cells],
      'mde_text': [c.mde for c in cells],
      'cpic_text': [c.max_cpic for c in cells],
      'share_text': [c.share for c in cells],
      'fit_text': [c.fit for c in cells],
  })


def _for_view(
    chart: alt.Chart, views: Sequence[_TradeoffView], selection: alt.Parameter
) -> alt.Chart:
  """Filters `chart` to the active view when the tradeoff chart has a toggle."""
  return chart.transform_filter(selection) if len(views) > 1 else chart


def _tradeoff_views(
    metrics: Sequence[report_data.CandidateMetrics],
    *,
    target_mde: float | None,
    target_cpic: float | None,
    currency_symbol: str,
) -> list[_TradeoffView]:
  """The MDE view, plus the max detectable iCPA view when any iCPA is finite.

  Args:
    metrics: Plotted candidates (non-empty, each with finite spend and MDE).
    target_mde: MDE goal, shaded in the MDE view.
    target_cpic: iCPA goal, shaded in the iCPA view.
    currency_symbol: Currency of the iCPAs.

  Returns:
    The views.
  """
  mde_domain = _padded_domain([m.summary.max_mde for m in metrics])
  views = [
      _TradeoffView(
          key=_MDE_VIEW,
          title=report_text.TRADEOFF_AXIS_TITLES[0],
          # The axis format, whose precision follows the tick spacing.
          label_expr='datum.label',
          domain=mde_domain,
          zone=_ideal_zone(mde_domain, target_mde, higher_is_better=False),
      )
  ]
  cpics = [m.max_cpic for m in metrics if math.isfinite(m.max_cpic)]
  if cpics:
    cpic_domain = _padded_domain(cpics)
    views.append(
        _TradeoffView(
            key=_CPIC_VIEW,
            title=report_text.TRADEOFF_AXIS_TITLES[1],
            label_expr=(
                f"{json.dumps(currency_symbol)} + format(datum.value, ',.2f')"
            ),
            domain=cpic_domain,
            zone=_ideal_zone(cpic_domain, target_cpic, higher_is_better=True),
        )
    )
  return views


def _ideal_zone_layers(
    views: Sequence[_TradeoffView],
    *,
    x_domain: tuple[float, float],
    x: alt.X,
    y: alt.Y,
    selection: alt.Parameter,
) -> list[alt.Chart]:
  """Shaded ideal zone of the shown view, labelled in its top left corner."""
  zones = pd.DataFrame([
      {
          'view': view.key,
          'spend': x_domain[0],
          'spend_end': x_domain[1],
          'y': view.zone[0],
          'y_end': view.zone[1],
      }
      for view in views
      if view.zone is not None
  ])
  if zones.empty:
    return []
  rows = _for_view(alt.Chart(zones), views, selection)
  return [
      rows.mark_rect(color=charts.LIGHT_GREEN, opacity=0.6).encode(
          x=x, x2='spend_end', y=y, y2='y_end'
      ),
      rows.transform_calculate(y='datum.y_end')
      .mark_text(
          align='left',
          baseline='top',
          dx=4,
          dy=4,
          color=charts.GREEN,
          fontSize=11,
          fontWeight=600,
          text=report_text.IDEAL_ZONE_LABEL,
      )
      .encode(x=x, y=y),
  ]


def _plotted(
    metrics: Sequence[report_data.CandidateMetrics],
) -> list[report_data.CandidateMetrics]:
  """The candidates with a finite spend and MDE, which the chart plots."""
  return [
      m
      for m in metrics
      if math.isfinite(m.summary.total_spend)
      and math.isfinite(m.summary.max_mde)
  ]


@dataclasses.dataclass(frozen=True)
class TradeoffParts:
  """Optional parts of a tradeoff chart, which its reading guide explains.

  Attributes:
    cpic_view: Whether pills switch the y axis to the max detectable iCPA.
    mde_zone: Whether the MDE view shades an ideal zone.
    cpic_zone: Whether the iCPA view shades an ideal zone.
    cpic_partial: Whether the iCPA view leaves out plotted candidates without
      a finite max detectable iCPA.
  """

  cpic_view: bool
  mde_zone: bool
  cpic_zone: bool
  cpic_partial: bool


def tradeoff_parts(
    metrics: Sequence[report_data.CandidateMetrics],
    *,
    target_mde: float | None = None,
    target_cpic: float | None = None,
) -> TradeoffParts:
  """The optional parts that `tradeoff_chart` draws with the same arguments.

  A goal that no plotted value meets gets no zone, and the iCPA view needs a
  finite max detectable iCPA, so these can differ from the arguments.

  Args:
    metrics: As for `tradeoff_chart`.
    target_mde: As for `tradeoff_chart`.
    target_cpic: As for `tradeoff_chart`.

  Returns:
    The parts.
  """
  shown = _plotted(metrics)
  if not shown:
    return TradeoffParts(
        cpic_view=False, mde_zone=False, cpic_zone=False, cpic_partial=False
    )
  views = _tradeoff_views(
      shown,
      target_mde=target_mde,
      target_cpic=target_cpic,
      currency_symbol='',
  )
  cpic_view = len(views) > 1
  return TradeoffParts(
      cpic_view=cpic_view,
      mde_zone=views[0].zone is not None,
      cpic_zone=cpic_view and views[1].zone is not None,
      cpic_partial=cpic_view
      and any(not math.isfinite(m.max_cpic) for m in shown),
  )


def tradeoff_chart(
    metrics: Sequence[report_data.CandidateMetrics],
    *,
    spend_label: str,
    selected_design_id: str,
    target_mde: float | None = None,
    target_cpic: float | None = None,
    currency_symbol: str = '',
) -> alt.LayerChart | alt.VConcatChart | None:
  """Plots what each candidate detects against what it spends.

  Each candidate with a finite spend and MDE is a bubble, sized by its
  treatment share and coloured by its pretest fit; clicking it selects the
  candidate. When any plotted candidate has a finite max detectable iCPA, pills
  under the title switch the y axis between MDE and max detectable iCPA.

  Args:
    metrics: Metrics of the ranked candidates, from
      `report_data.candidate_metrics`.
    spend_label: Name of the candidates' spend, on the x axis.
    selected_design_id: Design highlighted when the page opens.
    target_mde: MDE goal; the MDE view shades the MDEs that meet it.
    target_cpic: iCPA goal; the iCPA view shades the iCPAs that meet it.
    currency_symbol: Currency of the spend and iCPAs.

  Returns:
    The chart (under the pills if it has them), or None when no candidate has a
    finite spend and MDE; `tradeoff_parts` tells which optional parts it draws.
  """
  shown = _plotted(metrics)
  if not shown:
    return None
  selection = _view_selection()
  frame = _tradeoff_frame(shown, currency_symbol)
  x_domain = _padded_domain(frame['spend'].tolist())
  views = _tradeoff_views(
      shown,
      target_mde=target_mde,
      target_cpic=target_cpic,
      currency_symbol=currency_symbol,
  )
  bubble_labels = [
      report_text.bubble_label(m.summary.rank, m.treatment_share)
      for m in shown
  ]
  for view in views:
    frame[f'label_{view.key}'] = _bubble_labels(
        list(zip(frame['spend'], frame[view.key])),
        bubble_labels,
        x_domain=x_domain,
        y_domain=view.domain,
    )

  x = alt.X(
      'spend:Q',
      title=spend_label,
      scale=alt.Scale(domain=list(x_domain), nice=False),
      axis=alt.Axis(
          format='~s', labelExpr=f'{json.dumps(currency_symbol)} + datum.label'
      ),
  )
  y = alt.Y(
      'y:Q',
      title=None,
      scale=alt.Scale(
          domain=alt.ExprRef(
              expr=_by_view([json.dumps(list(v.domain)) for v in views])
          ),
          nice=False,
          zero=False,
      ),
      axis=alt.Axis(
          format='~%',
          labelExpr=_by_view([v.label_expr for v in views]),
          tickCount=5,
      ),
  )
  shares = [
      m.treatment_share
      for m in shown
      if m.treatment_share is not None and math.isfinite(m.treatment_share)
  ]
  # A scale over all-zero shares would have no width. Candidates without a
  # usable share keep the default size, so the others stay sized by theirs.
  if shares and max(shares) > 0:
    size = alt.condition(
        'isValid(datum.share) && isFinite(+datum.share)',
        alt.Size(
            'share:Q',
            scale=alt.Scale(
                domain=[0.0, max(shares)], range=list(_BUBBLE_SIZES)
            ),
            legend=None,
        ),
        alt.value(_BUBBLE_SIZE),
    )
  else:
    size = alt.value(_BUBBLE_SIZE)
  # Bubbles and labels both leave out candidates without a finite y, such as
  # a missing max detectable iCPA in the iCPA view.
  candidates = (
      alt.Chart(frame)
      .transform_calculate(
          y=_by_view([f'datum.{v.key}' for v in views]),
          label=_by_view([f'datum.label_{v.key}' for v in views]),
      )
      .transform_filter('isValid(datum.y) && isFinite(+datum.y)')
  )
  bubbles = (
      # `invalid=None` keeps rows with null/NaN r2 in the layer so the fill
      # condition can paint them grey. The selected bubble draws over any
      # bubble that it overlaps.
      candidates.transform_calculate(on_top=f'{_SELECTED_DESIGN} ? 1 : 0')
      .mark_circle(stroke=charts.GREY_900, cursor='pointer', invalid=None)
      .encode(
          x=x,
          y=y,
          size=size,
          fill=alt.condition(
              'isValid(datum.r2)',
              alt.Fill(
                  'r2:Q',
                  scale=alt.Scale(
                      scheme=alt.SchemeParams(
                          'blues', extent=list(_R2_SCHEME_EXTENT)
                      ),
                      domain=[min(m.min_r2 for m in shown), 1.0],
                      clamp=True,
                  ),
                  legend=None,
              ),
              alt.value(charts.GREY_300),
          ),
          opacity=alt.condition(
              _SELECTED_DESIGN, alt.value(1.0), alt.value(0.75)
          ),
          strokeWidth=alt.condition(
              _SELECTED_DESIGN, alt.value(3.0), alt.value(0.8)
          ),
          order=alt.Order('on_top:Q'),
          tooltip=[
              alt.Tooltip('name:N', title='Candidate'),
              alt.Tooltip('spend_text:N', title=spend_label),
              alt.Tooltip('mde_text:N', title='MDE'),
              alt.Tooltip(
                  'cpic_text:N', title=report_text.TRADEOFF_VIEW_LABELS[1]
              ),
              alt.Tooltip('share_text:N', title='Treatment share'),
              alt.Tooltip('fit_text:N', title='Fit R²'),
          ],
      )
  )
  # Above the largest bubble.
  labels = candidates.mark_text(
      dy=-18, fontSize=11, fontWeight=500, cursor='pointer'
  ).encode(
      x=x,
      y=y,
      text='label:N',
      color=alt.condition(
          _SELECTED_DESIGN,
          alt.value(charts.GREY_900),
          alt.value(charts.GREY_700),
      ),
  )
  # The y axis title changes with the view, so it is a text mark above the
  # axis, matching the base theme's 12px axis title size.
  axis_title = (
      _for_view(
          alt.Chart(
              pd.DataFrame({
                  'view': [view.key for view in views],
                  'title': [view.title for view in views],
              })
          ),
          views,
          selection,
      )
      .mark_text(
          align='left',
          baseline='bottom',
          dy=-8,
          color=charts.GREY_700,
          fontSize=12,
          fontWeight=500,
      )
      .encode(x=alt.value(0), y=alt.value(0), text='title:N')
  )
  plot = (
      alt.layer(
          *_ideal_zone_layers(
              views, x_domain=x_domain, x=x, y=y, selection=selection
          ),
          bubbles,
          labels,
          axis_title,
      )
      .properties(width=_TRADEOFF_WIDTH, height=_TRADEOFF_HEIGHT)
      .add_params(charts.design_selection_param(selected_design_id))
  )
  if len(views) == 1:
    return plot
  return alt.vconcat(_view_toggle(views, selection), plot, spacing=16)


def sensitivity_curve_chart(
    curve: report_data.SensitivityCurve,
) -> alt.LayerChart:
  """Builds the Executive detection sensitivity curve for a candidate design.

  Args:
    curve: Precomputed `report_data.SensitivityCurve` over `[0, x_max]`.

  Returns:
    Layered Altair chart showing the high-confidence zone, sensitivity curve,
    optional target MDE rule, and detectable lift marker.

  Raises:
    ValueError: If `curve` fields (`points`, `x_max`, `mde`, `target_power`)
      are invalid or non-finite.
  """
  if (
      not curve.points
      or not (0 < curve.x_max < math.inf)
      or not (0 < curve.mde <= curve.x_max)
      or not (0 < curve.target_power < 1)
      or any(
          not (math.isfinite(lift) and math.isfinite(power))
          for lift, power in curve.points
      )
  ):
    raise ValueError(
        'curve must have finite non-empty points, positive x_max, mde in'
        ' (0, x_max], and target_power in (0, 1).'
    )

  curve_df = pd.DataFrame(
      [{'lift': lift, 'power': power} for lift, power in curve.points]
  )
  powered_df = curve_df[curve_df['lift'] >= curve.mde]
  power_pct = report_text.format_percent(curve.target_power, digits=0)
  band_df = pd.DataFrame([{
      'x0': 0.0,
      'x1': curve.x_max,
      'y0': curve.target_power,
      'y1': 1.0,
      'label': f'High-confidence zone (≥ {power_pct} chance)',
  }])
  power_rule_df = pd.DataFrame([{'power': curve.target_power}])
  goal = (
      curve.target_mde
      if curve.target_mde is not None and 0 < curve.target_mde <= curve.x_max
      else None
  )
  label_digits = report_text.sensitivity_pair_digits(
      curve.mde, goal, meets_mde=curve.meets_mde
  )
  mde_label_text = report_text.format_percent(curve.mde, label_digits)
  mde_df = pd.DataFrame([{
      'lift': curve.mde,
      'power': curve.target_power,
      'label': f'Detectable lift: {mde_label_text}',
  }])

  x_format = '.2%' if curve.x_max < 0.01 else '.1%'
  band_rect = (
      alt.Chart(band_df)
      .mark_rect(color=_HIGH_CONFIDENCE_FILL, opacity=0.85)
      .encode(
          x=alt.X(
              'x0:Q',
              title='True campaign lift (%)',
              axis=alt.Axis(format=x_format),
              scale=alt.Scale(domain=[0.0, curve.x_max], nice=False),
          ),
          x2='x1:Q',
          y=charts.percent_y_axis('y0:Q', 'Chance of confirming lift'),
          y2='y1:Q',
      )
  )
  band_label = (
      alt.Chart(band_df)
      .mark_text(
          align='left',
          baseline='top',
          color=charts.GREEN,
          dx=8,
          dy=6,
          fontSize=11,
          fontWeight=600,
      )
      .encode(x='x0:Q', y='y1:Q', text='label:N')
  )
  power_rule = charts.rule(
      power_rule_df, color=charts.GREY_700, dash=(4, 4), y='power:Q'
  )
  powered_area = (
      alt.Chart(powered_df)
      .mark_area(color=charts.CI_COLOR, opacity=0.3, clip=True)
      .encode(x='lift:Q', y='power:Q')
  )
  curve_line = (
      alt.Chart(curve_df)
      .mark_line(
          color=charts.DARK_BLUE,
          strokeWidth=2.8,
          point='transparent',
          clip=True,
      )
      .encode(
          x='lift:Q',
          y='power:Q',
          tooltip=[
              alt.Tooltip(
                  'lift:Q', title='True campaign lift', format='.2%'
              ),
              alt.Tooltip(
                  'power:Q', title='Chance of confirming lift', format='.0%'
              ),
          ],
      )
  )

  layers: list[alt.Chart] = [
      band_rect,
      band_label,
      power_rule,
      powered_area,
      curve_line,
  ]
  if goal is not None:
    goal_df = pd.DataFrame([{
        'lift': goal,
        'y': 0.06,
        'label': f'Goal ({report_text.format_percent(goal, label_digits)})',
    }])
    goal_rule = (
        alt.Chart(goal_df)
        .mark_rule(color=charts.GREEN, strokeDash=[5, 4], strokeWidth=1.6)
        .encode(x='lift:Q')
    )
    goal_left = goal > 0.78 * curve.x_max
    goal_label = (
        alt.Chart(goal_df)
        .mark_text(
            align='right' if goal_left else 'left',
            color=charts.GREEN,
            dx=-5 if goal_left else 5,
            fontSize=11,
            fontWeight=600,
        )
        .encode(x='lift:Q', y='y:Q', text='label:N')
    )
    layers.extend((goal_rule, goal_label))

  mde_dot = (
      alt.Chart(mde_df)
      .mark_circle(color=charts.DARK_BLUE, opacity=1.0, size=110)
      .encode(
          x='lift:Q',
          y='power:Q',
          tooltip=[
              alt.Tooltip(
                  'lift:Q',
                  title='Detectable lift (MDE)',
                  format=f'.{max(2, label_digits)}%',
              ),
              alt.Tooltip('power:Q', title='Target chance', format='.0%'),
          ],
      )
  )
  mde_left = curve.mde > 0.65 * curve.x_max or (
      goal is not None
      and curve.mde > 0.35 * curve.x_max
      and 0 < goal - curve.mde < 0.25 * curve.x_max
  )
  mde_label = (
      alt.Chart(mde_df)
      .mark_text(
          align='right' if mde_left else 'left',
          color=charts.DARK_BLUE,
          dx=-8 if mde_left else 8,
          dy=-6 if mde_left and curve.target_power < 0.85 else 12,
          fontSize=11,
          fontWeight=600,
      )
      .encode(x='lift:Q', y='power:Q', text='label:N')
  )
  layers.extend((mde_dot, mde_label))
  return alt.layer(*layers).properties(
      width=_SENSITIVITY_WIDTH, height=_SENSITIVITY_HEIGHT
  )


def _with_design_ids(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
  """Stacks frames by design ID into one, with a `design_id` column."""
  return pd.concat(
      [rows.assign(design_id=design_id) for design_id, rows in frames.items()],
      ignore_index=True,
  )


def _date_tooltips(multi_cell: bool) -> list[alt.Tooltip]:
  """Leading Date (and optional Cell) tooltips of the pretest charts."""
  tooltips = [alt.Tooltip('date:T', title='Date')]
  if multi_cell:
    tooltips.append(alt.Tooltip('cell:N', title='Cell'))
  return tooltips


def largest_geos_chart(
    geos: Mapping[str, pd.DataFrame],
    names: Mapping[str, str],
    *,
    treatment_labels: Sequence[Sequence[str]],
    selected_design_id: str,
    has_spend: bool = False,
) -> alt.LayerChart:
  """Plots the largest geos of each candidate by share of pretest conversions.

  Bars are coloured by the geo's group, like the assignment map, and labelled
  with its share, marked ⚠ where its spend and conversion shares disagree.

  Args:
    geos: Largest geos of each candidate by design ID, from
      `report_data.largest_geos`.
    names: Display name per location.
    treatment_labels: Treatment group labels of each candidate, in cell order.
    selected_design_id: Design shown when the page opens.
    has_spend: Whether ◆ marks each geo's share of spend and ⚠ the gaps.

  Returns:
    The chart of the selected candidate.
  """
  frame = _with_design_ids(geos)
  order = frame.sort_values(
      ['conversion_share', 'location'], ascending=[False, True]
  )
  labels = geo_labels(order['location'].tolist(), names)
  frame['geo_name'] = frame['location'].map(labels)
  frame['label'] = [
      report_text.format_percent(share) + (' ⚠' if has_spend and gap else '')
      for share, gap in zip(frame['conversion_share'], frame['spend_gap'])
  ]
  # Labels go after the bar or the ◆, whichever ends further right.
  frame['label_x'] = frame['conversion_share']
  if has_spend:
    frame['label_x'] = frame[['conversion_share', 'spend_share']].max(axis=1)
  # With room for the labels after the longest bar.
  x_max = max(frame['label_x'], default=0.0) * _LABEL_ROOM or 1.0
  x_scale = alt.Scale(domain=[0.0, x_max])
  x_axis = alt.Axis(format='~%')
  x_title = 'Share of pretest conversions'
  y = alt.Y(
      'geo_name:N',
      title=None,
      sort=list(labels.values()),
      axis=alt.Axis(labelLimit=150),
  )
  # Colours follow each candidate's cells, as on the assignment map, also when
  # candidates differ in cells.
  colors: dict[str, str] = {}
  for candidate_labels in treatment_labels:
    colors.update(charts.group_color_map(candidate_labels))
  tooltip = [
      alt.Tooltip('geo_name:N', title='Geo'),
      alt.Tooltip('group:N', title='Group'),
      alt.Tooltip(
          'conversion_share:Q', title='Share of conversions', format='.1%'
      ),
  ]
  if has_spend:
    tooltip.append(
        alt.Tooltip('spend_share:Q', title='Share of spend', format='.1%')
    )

  def _x(field: str) -> alt.X:
    return alt.X(f'{field}:Q', title=x_title, scale=x_scale, axis=x_axis)

  base = alt.Chart(frame).transform_filter(_SELECTED_DESIGN).encode(y=y)
  layers = [
      base.mark_bar(cornerRadiusEnd=3).encode(
          x=_x('conversion_share'),
          color=alt.Color(
              'group:N',
              scale=alt.Scale(
                  domain=list(colors), range=list(colors.values())
              ),
              legend=None,
          ),
          tooltip=tooltip,
      ),
      base.mark_text(align='left', dx=6, color=charts.GREY_900).encode(
          x=_x('label_x'), text='label:N'
      ),
  ]
  if has_spend:
    layers.append(
        base.mark_point(
            shape='diamond', filled=True, size=60, color=charts.GREY_900
        ).encode(x=_x('spend_share'), tooltip=tooltip)
    )
  n_rows = max((len(rows) for rows in geos.values()), default=1)
  return (
      alt.layer(*layers)
      .properties(width=_GEOS_WIDTH, height=_GEO_ROW_HEIGHT * max(1, n_rows))
      .add_params(charts.design_selection_param(selected_design_id))
  )


def pretest_fit_chart(
    fits: Mapping[str, pd.DataFrame],
    *,
    selected_design_id: str,
    multi_cell: bool = False,
) -> alt.Chart:
  """Plots the pretest fit of each candidate's treatment geos.

  Args:
    fits: Pretest fit of each candidate by design ID, from
      `report_data.pretest_fit`.
    selected_design_id: Design shown when the page opens.
    multi_cell: Whether the candidates have several cells; every cell after
      the first is dashed then.

  Returns:
    The observed and counterfactual conversions of the selected candidate, in
    blue and green.
  """
  frame = _with_design_ids(fits)
  tooltip = _date_tooltips(multi_cell) + [
      alt.Tooltip('series:N', title='Series'),
      alt.Tooltip('conversions:Q', title='Conversions', format=',.0f'),
  ]
  chart = (
      alt.Chart(frame)
      .transform_filter(_SELECTED_DESIGN)
      .mark_line(strokeWidth=1.8, point='transparent')
      .encode(
          x=charts.DATE_X,
          y=alt.Y(
              'conversions:Q',
              title='Treatment-geo conversions',
              scale=alt.Scale(zero=False),
          ),
          color=alt.Color(
              'series:N',
              title=None,
              scale=alt.Scale(
                  domain=[
                      report_data.OBSERVED_SERIES,
                      report_data.COUNTERFACTUAL_SERIES,
                  ],
                  range=[charts.OBSERVED_COLOR, charts.GREEN],
              ),
              legend=alt.Legend(symbolType='stroke'),
          ),
          tooltip=tooltip,
      )
  )
  if multi_cell:
    cells = list(dict.fromkeys(frame['cell']))
    dashes = [
        list(_SOLID_DASH if cell in _SOLID_FIT_CELLS else _CELL_DASH)
        for cell in cells
    ]
    chart = chart.encode(
        strokeDash=alt.StrokeDash(
            'cell:N',
            legend=None,
            scale=alt.Scale(domain=cells, range=dashes),
        ),
        detail='cell:N',
    )
  return chart.properties(
      width=_PRETEST_WIDTH, height=_PRETEST_HEIGHT
  ).add_params(charts.design_selection_param(selected_design_id))


def aa_drift_chart(
    drifts: Mapping[str, Sequence[report_data.AaDrift]],
    *,
    selected_design_id: str,
    multi_cell: bool = False,
) -> alt.LayerChart:
  """Plots the AA drift of each candidate's cells.

  Args:
    drifts: AA drift of each candidate's cells by design ID, from
      `report_data.aa_drift`; at least one candidate needs one.
    selected_design_id: Design shown when the page opens.
    multi_cell: Whether the candidates have several cells; end labels and
      tooltips name the cell then, and each cell's line, band and end label
      take the cell's colour.

  Returns:
    For each cell of the selected candidate, its cumulative drift from the
    counterfactual inside a band of ± the effect of a lift of exactly the
    MDE, with the final drift labelled at the end.

  Raises:
    ValueError: If no candidate in `drifts` has any cell.
  """
  frames = []
  for design_id, cells in drifts.items():
    for cell in cells:
      label = report_text.drift_label(cell.drift, cell.share_of_mde)
      if multi_cell:
        label = f'{cell.cell}: {label}'
      frames.append(
          cell.frame.assign(
              design_id=design_id,
              cell=cell.cell,
              label=[''] * (len(cell.frame) - 1) + [label],
              drift_text=[
                  report_text.format_number(v, signed=True)
                  for v in cell.frame['drift']
              ],
              mde_effect_text=[
                  report_text.format_number(v)
                  for v in cell.frame['mde_effect']
              ],
          )
      )
  if not frames:
    raise ValueError('drifts must hold at least one cell.')
  base = (
      alt.Chart(pd.concat(frames, ignore_index=True))
      .transform_filter(_SELECTED_DESIGN)
      # Without an MDE effect both edges stay out, as -null would be 0.
      .transform_calculate(
          lower='isValid(datum.mde_effect) ? -datum.mde_effect : null'
      )
      .encode(x=charts.DATE_X)
  )
  y_title = 'Cumulative conversions (observed − counterfactual)'

  def _y(field: str) -> alt.Y:
    return alt.Y(f'{field}:Q', title=y_title)

  tooltip = _date_tooltips(multi_cell) + [
      alt.Tooltip('drift_text:N', title='Cumulative drift'),
      alt.Tooltip('mde_effect_text:N', title='Effect of a lift at the MDE'),
  ]
  # Each candidate's first cell is blue, like the assignment map, so cells
  # with similar drifts stay apart.
  # A cell's index within its own candidate also sets its label row, so
  # 'Treatment' and 'Treatment 1' share row 0 in mixed comparisons.
  cell_colors: dict[str, str] = {}
  cell_rows: dict[str, int] = {}
  for cells in drifts.values():
    for index, cell in enumerate(cells):
      cell_colors.setdefault(cell.cell, charts.treatment_color(index))
      cell_rows.setdefault(cell.cell, index)
  color: alt.Color | None = None
  if multi_cell:
    color = alt.Color(
        'cell:N',
        scale=alt.Scale(
            domain=list(cell_colors), range=list(cell_colors.values())
        ),
        legend=None,
    )
    band = base.mark_area(opacity=0.15).encode(
        y=_y('lower'), y2='mde_effect', detail='cell:N', color=color
    )
    line = base.mark_line(strokeWidth=2.4, point='transparent').encode(
        y=_y('drift'), detail='cell:N', color=color, tooltip=tooltip
    )
  else:
    band = base.mark_area(color=charts.GREY_300, opacity=0.45).encode(
        y=_y('lower'), y2='mde_effect', detail='cell:N'
    )
    line = base.mark_line(
        color=charts.PURPLE, strokeWidth=2.4, point='transparent'
    ).encode(y=_y('drift'), detail='cell:N', tooltip=tooltip)
  edges = []
  for edge in ('mde_effect', 'lower'):
    edge_line = base.mark_line(
        color=charts.GREY_700, strokeDash=[5, 4], strokeWidth=1
    ).encode(y=_y(edge), detail='cell:N')
    if color is not None:
      # Each band's dashed edges take its cell's colour.
      edge_line = edge_line.encode(color=color)
    edges.append(edge_line)
  # The rule keeps the axis title so the layers don't add 'zero' to it.
  zero = charts.rule(
      pd.DataFrame({'zero': [0.0]}), charts.GREY_700, y=_y('zero')
  )
  # Above the end of a rising line, below the end of a falling one; with
  # several cells, each cell's label sits one row further out, in its colour.
  label_cells: list[str | None] = list(cell_colors) if multi_cell else [None]
  ends = []
  for cell_label in label_cells:
    row = 0 if cell_label is None else cell_rows[cell_label]
    for test, baseline, sign in (('>=', 'bottom', -1), ('<', 'top', 1)):
      where = f"datum.label != '' && datum.drift {test} 0"
      if cell_label is not None:
        where += f' && datum.cell === {json.dumps(cell_label)}'
      ends.append(
          base.transform_filter(where)
          .mark_text(
              align='right',
              baseline=baseline,
              dx=-4,
              dy=sign * (6 + _END_LABEL_ROW * row),
              color=(
                  charts.GREY_900
                  if cell_label is None
                  else cell_colors[cell_label]
              ),
          )
          .encode(y=_y('drift'), text='label:N')
      )
  return (
      alt.layer(band, *edges, zero, line, *ends)
      .properties(width=_PRETEST_WIDTH, height=_PRETEST_HEIGHT)
      .add_params(charts.design_selection_param(selected_design_id))
  )


# --------------------------------------------------------------------------
# Interactive power simulator.
# --------------------------------------------------------------------------


def _vega_format(template: str, **exprs: str) -> str:
  """Turns `{field}` tokens in `template` into a Vega concatenation expr."""
  if not exprs:
    return json.dumps(template)
  pattern = re.compile(
      '|'.join(re.escape(f'{{{key}}}') for key in exprs)
  )
  parts: list[str] = []
  pos = 0
  for match in pattern.finditer(template):
    if match.start() > pos:
      parts.append(json.dumps(template[pos : match.start()]))
    key = match.group(0)[1:-1]
    parts.append(f'({exprs[key]})')
    pos = match.end()
  if pos < len(template):
    parts.append(json.dumps(template[pos:]))
  return ' + '.join(parts) if parts else "''"


def _vega_money(expr: str, fmt: str, currency_symbol: str) -> str:
  """Returns a Vega expression formatting `expr` with `currency_symbol`."""
  formatted = f'format({expr}, {json.dumps(fmt)})'
  if currency_symbol:
    return f'{json.dumps(currency_symbol)} + {formatted}'
  return formatted


def _vega_power_text(power_expr: str) -> str:
  """Formats power so values below 50% or 80% never round onto the band."""
  med_1 = f'({power_expr} < {_SIM_MEDIUM_CUT!r} && {power_expr} >= 0.495)'
  med_2 = (
      f"({power_expr} >= 0.4995 ?"
      f" format(min({power_expr}, 0.4999), '.2%') :"
      f" format({power_expr}, '.1%'))"
  )
  high_1 = f'({power_expr} < {_SIM_HIGH_CUT!r} && {power_expr} >= 0.795)'
  high_2 = (
      f"({power_expr} >= 0.7995 ?"
      f" format(min({power_expr}, 0.7999), '.2%') :"
      f" format({power_expr}, '.1%'))"
  )
  return (
      f"({med_1} ? {med_2} : ({high_1} ? {high_2} :"
      f" format({power_expr}, '.0%')))"
  )


def _vega_signed_int(value_expr: str) -> str:
  """Formats an integer with explicit sign while avoiding `'-0'` / `'+0'`."""
  return (
      f"(abs(round({value_expr})) === 0 ? '0' :"
      f" format({value_expr}, '+,.0f'))"
  )


def _candidate_cells_map(
    simulator: report_data.PowerSimulator,
) -> dict[str, list[str]]:
  """Maps each candidate `design_id` to its ordered cell names."""
  by_candidate: dict[str, list[str]] = {}
  for cell in simulator.cells:
    by_candidate.setdefault(cell.design_id, []).append(cell.cell)
  return by_candidate


def _simulator_cells_frame(
    simulator: report_data.PowerSimulator,
    cand_cells_map: Mapping[str, Sequence[str]] | None,
) -> pd.DataFrame:
  """Builds the 1-row-per-(candidate, cell) dataset for simulator metrics."""
  rows: list[dict[str, object]] = []
  for cell in simulator.cells:
    row: dict[str, object] = {
        'design_id': cell.design_id,
        'cell': cell.cell,
        'se_abs': cell.se_abs,
        'trt_vol': cell.treatment_conversions,
        'bau_spend': cell.bau_spend,
        'max_bau_pct': cell.max_bau_pct,
    }
    if cand_cells_map is not None:
      cand_cells = list(cand_cells_map[cell.design_id])
      row['default_cell'] = cand_cells[0]
      row['cand_cells'] = cand_cells
    rows.append(row)
  return pd.DataFrame(rows)


def _simulator_filter(chart: alt.Chart, *, has_cells: bool) -> alt.Chart:
  """Filters a simulator base chart to the selected candidate and cell."""
  filtered = chart.transform_filter(
      f'datum.design_id === {charts.DESIGN_SELECTION}'
  )
  if has_cells:
    filtered = filtered.transform_filter(f'datum.cell === {_SIM_ACTIVE_CELL}')
  return filtered


def _simulator_spend_exprs(
    spend_mode: report_data.SimulatorSpendMode,
) -> tuple[str, str]:
  """Returns `(effective_spend, spend_currency)` Vega expressions."""
  if spend_mode == 'bau_pct':
    effective = (
        'isValid(datum.max_bau_pct) ? min(sim_spend, datum.max_bau_pct)'
        ' : sim_spend'
    )
    return effective, 'datum.effective_spend / 100 * datum.bau_spend'
  return 'sim_spend', 'datum.effective_spend'


def _simulator_spend_and_crit(
    chart: alt.Chart,
    simulator: report_data.PowerSimulator,
    *,
    has_cells: bool,
) -> alt.Chart:
  """Applies candidate/cell filters plus spend and critical-z calculations."""
  effective_expr, spend_expr = _simulator_spend_exprs(simulator.spend_mode)
  z_crit_expr = (
      "sim_sided === 'ONE_SIDED' ? quantileNormal(1 - sim_alpha, 0, 1)"
      ' : quantileNormal(1 - sim_alpha / 2, 0, 1)'
  )
  return _simulator_filter(chart, has_cells=has_cells).transform_calculate(
      effective_spend=effective_expr,
      spend=spend_expr,
      z_crit=z_crit_expr,
  )


def _simulator_core_transforms(
    chart: alt.Chart,
    simulator: report_data.PowerSimulator,
    *,
    has_cells: bool,
) -> alt.Chart:
  """Applies candidate/cell filters and full normal-power KPI calculations."""
  z_ci90_expr = (
      f"sim_sided === 'ONE_SIDED' ? {_SIM_Z_CI90_ONE_SIDED}"
      f' : {_SIM_Z_CI90_TWO_SIDED}'
  )
  return _simulator_spend_and_crit(
      chart, simulator, has_cells=has_cells
  ).transform_calculate(
      z_ci90=z_ci90_expr,
      mu='datum.spend / sim_cpic',
      power='cumulativeNormal(datum.mu / datum.se_abs - datum.z_crit, 0, 1)',
      lift_pct=(
          'isValid(datum.trt_vol) && datum.trt_vol > 0 ?'
          ' datum.mu / datum.trt_vol : null'
      ),
      ci90_lo='datum.mu - datum.z_ci90 * datum.se_abs',
      mde80=f'(datum.z_crit + {_SIM_Z_POWER_80}) * datum.se_abs',
      spend80='datum.mde80 * sim_cpic',
      max_icpa='datum.spend / datum.mde80',
      worst_icpa='datum.ci90_lo >= 0.5 ? datum.spend / datum.ci90_lo : -1',
  )


def _simulator_cell_pills(
    simulator: report_data.PowerSimulator,
    cand_cells_map: Mapping[str, Sequence[str]],
) -> alt.LayerChart | None:
  """Builds candidate-scoped clickable cell pills when any candidate has >1."""
  label_by_cell = dict(simulator.cell_options)
  rows: list[dict[str, object]] = []
  prompt_rows: list[dict[str, str]] = []
  max_width = 0.0
  for design_id, cell_names in cand_cells_map.items():
    if len(cell_names) <= 1:
      continue
    prompt_rows.append(
        {'cand_id': design_id, 'text': report_text.SIMULATOR_CELL_PROMPT}
    )
    cand_cells = list(cell_names)
    x0 = _SIM_PILL_START_X
    for cell_name in cand_cells:
      label = label_by_cell[cell_name]
      pill_width = max(
          _SIM_PILL_MIN_WIDTH,
          len(label) * _SIM_PILL_CHAR_WIDTH + _SIM_PILL_PADDING,
      )
      x1 = x0 + pill_width
      rows.append({
          'cand_id': design_id,
          'cell': cell_name,
          'label': label,
          'x0': x0,
          'x1': x1,
          'xc': (x0 + x1) / 2.0,
          'default_cell': cand_cells[0],
          'cand_cells': cand_cells,
      })
      x0 = x1 + _SIM_PILL_GAP
    max_width = max(max_width, x0 - _SIM_PILL_GAP)
  if not rows:
    return None
  pills_df = pd.DataFrame(rows)
  initial_cell = cand_cells_map[simulator.selected_design_id][0]
  cell_selection = alt.selection_point(
      name='sim_cell',
      fields=['cell'],
      value=[{'cell': initial_cell}],
      clear=False,
      toggle=False,
      on='click[event.item && event.item.datum && event.item.datum.cell]',
  )
  cand_filter = f'datum.cand_id === {charts.DESIGN_SELECTION}'
  active_pred = f'datum.cell === {_SIM_ACTIVE_CELL}'
  rects = (
      alt.Chart(pills_df)
      .transform_filter(cand_filter)
      .mark_rect(cornerRadius=_SIM_PILL_HEIGHT / 2.0, cursor='pointer')
      .encode(
          x=alt.X('x0:Q', scale=None, axis=None),
          x2='x1:Q',
          y=alt.value(0),
          y2=alt.value(_SIM_PILL_HEIGHT),
          fill=alt.condition(
              active_pred, alt.value(charts.DARK_BLUE), alt.value('white')
          ),
          stroke=alt.condition(
              active_pred,
              alt.value(charts.DARK_BLUE),
              alt.value(charts.GREY_300),
          ),
      )
      .add_params(cell_selection)
  )
  labels = (
      alt.Chart(pills_df)
      .transform_filter(cand_filter)
      .mark_text(fontSize=12, fontWeight=500, cursor='pointer')
      .encode(
          x=alt.X('xc:Q', scale=None, axis=None),
          y=alt.value(_SIM_PILL_HEIGHT / 2.0),
          text='label:N',
          color=alt.condition(
              active_pred, alt.value('white'), alt.value(_SIM_TEXT)
          ),
      )
  )
  prompt = (
      alt.Chart(pd.DataFrame(prompt_rows))
      .transform_filter(cand_filter)
      .mark_text(align='left', fontSize=12, color=charts.GREY_700)
      .encode(
          x=alt.value(0),
          y=alt.value(_SIM_PILL_HEIGHT / 2.0),
          text='text:N',
      )
  )
  return alt.layer(rects, labels, prompt).properties(
      width=max_width, height=_SIM_PILL_HEIGHT
  )


def _simulator_scorecard(
    cells_base: alt.Chart,
    *,
    cpic_digits: int,
    currency_symbol: str,
) -> alt.LayerChart:
  """Builds the 5-column KPI scorecard strip."""
  cpic_fmt = f',.{cpic_digits}f'
  cpic_fmt_1 = f',.{cpic_digits + 1}f'
  cpic_fmt_2 = f',.{cpic_digits + 2}f'
  high_label, med_label, low_label = report_text.SIMULATOR_KPI_CHANCE_TIERS
  icpa_meets = f'datum.max_icpa >= sim_cpic * (1 - {_SIM_REL_TOL})'
  metrics = cells_base.transform_calculate(
      kpi_power=_vega_power_text('datum.power'),
      kpi_power_sub=(
          f'datum.power >= {_SIM_HIGH_CUT!r} ? {json.dumps(high_label)}'
          f' : (datum.power >= {_SIM_MEDIUM_CUT!r} ? {json.dumps(med_label)}'
          f' : {json.dumps(low_label)})'
      ),
      kpi_power_color=(
          f'datum.power >= {_SIM_HIGH_CUT!r} ? {json.dumps(charts.GREEN)}'
          f' : (datum.power >= {_SIM_MEDIUM_CUT!r} ?'
          f' {json.dumps(charts.GREY_900)} : {json.dumps(charts.RED)})'
      ),
      kpi_lift=_vega_signed_int('datum.mu'),
      kpi_lift_sub=(
          'isValid(datum.lift_pct) ?'
          f' ({json.dumps(report_text.SIMULATOR_LIFT_PREFIX)} +'
          ' (datum.lift_pct > 0 && datum.lift_pct < 0.00005 ?'
          f' {json.dumps(report_text.SIMULATOR_LIFT_TINY)}'
          " : (round(datum.lift_pct * 10000) === 0 ? '0.00%'"
          " : '+' + format(datum.lift_pct, '.2%')))) : ''"
      ),
      kpi_worst=_vega_signed_int('datum.ci90_lo'),
      kpi_worst_sub=(
          'datum.worst_icpa > 0 ?'
          f' {json.dumps(report_text.SIMULATOR_WORST_ICPA_PREFIX)} +'
          f" {_vega_money('datum.worst_icpa', cpic_fmt, currency_symbol)}"
          f' : {json.dumps(report_text.SIMULATOR_WORST_NEGATIVE)}'
      ),
      kpi_spend80=_vega_money('datum.spend80', ',.0f', currency_symbol),
      kpi_spend80_sub=(
          'isValid(datum.bau_spend) && datum.bau_spend > 0 ?'
          " format(datum.spend80 / datum.bau_spend, '.0%') +"
          f' {json.dumps(report_text.SIMULATOR_OF_BAU_SUFFIX)}'
          ' : (isValid(datum.trt_vol) && datum.trt_vol > 0 ?'
          f' {json.dumps(report_text.SIMULATOR_MDE_PREFIX)} +'
          " format(datum.mde80 / datum.trt_vol, '.1%') : '')"
      ),
      # A max iCPA that misses the target but formats like it gets up to two
      # more digits, so a miss never reads as equal (e.g. $0.9999 vs $1.00).
      kpi_icpa=(
          f'!({icpa_meets}) &&'
          f' format(datum.max_icpa, {json.dumps(cpic_fmt)}) ==='
          f' format(sim_cpic, {json.dumps(cpic_fmt)}) ?'
          f' (format(datum.max_icpa, {json.dumps(cpic_fmt_1)}) ==='
          f' format(sim_cpic, {json.dumps(cpic_fmt_1)}) ?'
          f" ({_vega_money('datum.max_icpa', cpic_fmt_2, currency_symbol)})"
          f" : ({_vega_money('datum.max_icpa', cpic_fmt_1, currency_symbol)}))"
          f" : ({_vega_money('datum.max_icpa', cpic_fmt, currency_symbol)})"
      ),
      kpi_icpa_sub=(
          f'{icpa_meets} ?'
          f' {json.dumps(report_text.SIMULATOR_ICPA_MEETS_TARGET)}'
          f' : {json.dumps(report_text.SIMULATOR_ICPA_BELOW_TARGET)}'
      ),
  )

  background = (
      alt.Chart(pd.DataFrame([{'_': 0}]))
      .mark_rect(color=_SIM_SURFACE, stroke=charts.GREY_300, cornerRadius=6)
      .encode(
          x=alt.value(0),
          x2=alt.value(_SIM_WIDTH),
          y=alt.value(0),
          y2=alt.value(_SIM_SCORECARD_HEIGHT),
      )
  )
  titles_df = pd.DataFrame([
      {'x': x, 'title': title}
      for x, title in zip(_SIM_KPI_XS, report_text.SIMULATOR_KPI_TITLES)
  ])
  titles = (
      alt.Chart(titles_df)
      .mark_text(color=charts.GREY_700, fontWeight=600, fontSize=10)
      .encode(
          x=alt.X('x:Q', scale=None, axis=None),
          y=alt.value(14),
          text='title:N',
      )
  )

  metric_layers: list[alt.Chart] = [
      metrics.mark_text(fontSize=18, fontWeight=700).encode(
          x=alt.value(_SIM_KPI_XS[0]),
          y=alt.value(35),
          text='kpi_power:N',
          color=alt.Color('kpi_power_color:N', scale=None),
      ),
      metrics.mark_text(fontSize=11, color=charts.GREY_700).encode(
          x=alt.value(_SIM_KPI_XS[0]),
          y=alt.value(54),
          text='kpi_power_sub:N',
      ),
  ]
  for x_pos, val_field, sub_field in zip(
      _SIM_KPI_XS[1:],
      ('kpi_lift', 'kpi_worst', 'kpi_spend80', 'kpi_icpa'),
      ('kpi_lift_sub', 'kpi_worst_sub', 'kpi_spend80_sub', 'kpi_icpa_sub'),
  ):
    metric_layers.append(
        metrics.mark_text(
            fontSize=18, fontWeight=700, color=charts.GREY_900
        ).encode(x=alt.value(x_pos), y=alt.value(35), text=f'{val_field}:N')
    )
    metric_layers.append(
        metrics.mark_text(fontSize=11, color=charts.GREY_700).encode(
            x=alt.value(x_pos), y=alt.value(54), text=f'{sub_field}:N'
        )
    )

  return alt.layer(background, titles, *metric_layers).properties(
      width=_SIM_WIDTH, height=_SIM_SCORECARD_HEIGHT
  )


def _vega_grid(
    chart: alt.Chart, field: str, start: float, stop: float, steps: int
) -> alt.Chart:
  """Expands each row of `chart` into `steps` evenly spaced `field` values.

  The browser builds the grid from the already-filtered row, so the spec
  doesn't carry one copy of every cell per grid point.

  Args:
    chart: Chart whose rows are expanded.
    field: Name of the new grid field.
    start: First grid value.
    stop: Last grid value.
    steps: Number of grid values, including both ends.

  Returns:
    The chart with one row per grid value.
  """
  step = (stop - start) / (steps - 1)
  # Half a step past `stop` so float rounding never drops the last value.
  return chart.transform_calculate(
      **{field: f'sequence({start!r}, {stop + step / 2!r}, {step!r})'}
  ).transform_flatten([field])


def _flip_labels(
    base: alt.Chart, field: str, flip_at: float, **mark: object
) -> list[alt.Chart]:
  """Left-aligned labels at `field`, right-aligned past `flip_at`.

  Labels near the right edge flip inward so clipping never cuts them off
  before their rule leaves the panel.

  Args:
    base: Chart holding `field` and its `{field}_label` text.
    field: Name of the x field the labels sit at.
    flip_at: X value past which labels are right-aligned.
    **mark: Other text mark properties.

  Returns:
    The left- and right-aligned text layers.
  """
  layers = []
  for test, align, dx in (('<=', 'left', 4), ('>', 'right', -4)):
    layers.append(
        base.transform_filter(f'datum.{field} {test} {flip_at!r}')
        .mark_text(align=align, dx=dx, clip=True, **mark)
        .encode(x=f'{field}:Q', text=f'{field}_label:N')
    )
  return layers


def _simulator_bell_panel(
    simulator: report_data.PowerSimulator,
    cells_base: alt.Chart,
) -> alt.LayerChart:
  """Builds the null vs. expected normal distribution panel."""
  bell_base = _vega_grid(
      cells_base, 'z', -_SIM_BELL_Z_LIMIT, _SIM_BELL_Z_LIMIT, _SIM_BELL_Z_STEPS
  ).transform_calculate(
      crit_x='datum.z_crit * datum.se_abs',
      null_x='datum.z * datum.se_abs',
      exp_x='datum.mu + datum.z * datum.se_abs',
      pdf='densityNormal(datum.z, 0, 1)',
  )
  x_min, x_max = simulator.bell_x_domain
  x_axis = alt.Axis(format='~s')
  # Starts at the planned-spend range, which frames the null bell, and widens
  # to fit the expected bell as the sliders move it. Vega-Lite widens a set
  # domain only with the fields of the layers that set it, so exp_line sets it.
  x_scale = alt.Scale(domain={'unionWith': [x_min, x_max]}, nice=False)

  null_area = bell_base.mark_area(
      color=charts.GREY_300, opacity=0.5, clip=True
  ).encode(
      x=alt.X(
          'null_x:Q',
          title=report_text.SIMULATOR_BELL_X_TITLE,
          axis=x_axis,
      ),
      y=alt.Y('pdf:Q', axis=None, title=None),
  )
  null_line = bell_base.mark_line(
      color=charts.GREY_700, strokeDash=[4, 3], strokeWidth=1.6, clip=True
  ).encode(x='null_x:Q', y='pdf:Q')
  sig_area = (
      bell_base.transform_filter('datum.exp_x >= datum.crit_x')
      .mark_area(color=charts.CI_COLOR, opacity=0.6, clip=True)
      .encode(x='exp_x:Q', y='pdf:Q')
  )
  exp_line = bell_base.mark_line(
      color=charts.DARK_BLUE, strokeWidth=2.4, clip=True
  ).encode(x=alt.X('exp_x:Q', scale=x_scale), y='pdf:Q')

  rules_base = cells_base.transform_calculate(
      crit_x='datum.z_crit * datum.se_abs',
      crit_x_label=_vega_signed_int('datum.crit_x'),
      mu_label=_vega_signed_int('datum.mu'),
  )
  flip_at = x_min + _SIM_LABEL_FLIP_SHARE * (x_max - x_min)
  crit_rule = rules_base.mark_rule(
      color=charts.RED, strokeDash=[5, 4], strokeWidth=1.8, clip=True
  ).encode(x='crit_x:Q')
  mu_rule = rules_base.mark_rule(
      color=charts.GREEN, strokeDash=[3, 3], strokeWidth=1.8, clip=True
  ).encode(x='mu:Q')

  return alt.layer(
      null_area,
      null_line,
      sig_area,
      exp_line,
      crit_rule,
      *_flip_labels(
          rules_base, 'crit_x', flip_at, y=26, color=charts.RED, fontWeight=600
      ),
      mu_rule,
      *_flip_labels(
          rules_base, 'mu', flip_at, y=10, color=charts.GREEN, fontWeight=600
      ),
  ).properties(
      width=_SIM_BELL_WIDTH,
      height=_SIM_PANEL_HEIGHT,
      title=charts.title_params(report_text.SIMULATOR_BELL_TITLE, offset=10),
  )


def _simulator_icpa_panel(
    simulator: report_data.PowerSimulator,
    cells_base: alt.Chart,
    *,
    currency_symbol: str,
) -> alt.LayerChart:
  """Builds the conclusive-chance vs. target-iCPA curve panel."""
  c_min = simulator.cpic_slider.minimum
  c_max = simulator.cpic_slider.maximum
  step = (c_max - c_min) / (_SIM_ICPA_GRID_STEPS - 1)
  # Digits follow the axis range and the finer of the curve grid and slider
  # step, so small iCPAs (e.g. $0.02) never repeat a tick or hover label.
  axis_digits = report_text.icpd_digits((c_max - c_min) / 10, min_digits=2)
  axis_fmt = f',.{axis_digits}f'
  hover_digits = report_text.icpd_digits(
      min(step, simulator.cpic_slider.step), min_digits=2
  )
  hover_fmt = f',.{hover_digits}f'
  tooltips = [
      alt.Tooltip('cpic_label:N', title=report_text.SIMULATOR_TOOLTIP_ICPA),
      alt.Tooltip(
          'power_label:N', title=report_text.SIMULATOR_TOOLTIP_CHANCE
      ),
  ]
  curve = (
      _vega_grid(cells_base, 't', 0.0, 1.0, _SIM_ICPA_GRID_STEPS)
      .transform_calculate(
          # Runs past the slider to 1.5x the max detectable iCPA (about a 50%
          # chance), so the drop stays in view as spend rises. The grid then
          # sets the axis, which never ends before the slider max.
          c_hi=(
              'isFinite(datum.max_icpa) ?'
              f' max({c_max!r}, 1.5 * datum.max_icpa) : {c_max!r}'
          ),
          c=f'{c_min!r} + datum.t * (datum.c_hi - {c_min!r})',
          # The chance at each grid iCPA, not at the slider's iCPA.
          curve_power=(
              'cumulativeNormal('
              '(datum.spend / datum.c) / datum.se_abs - datum.z_crit, 0, 1)'
          ),
          cpic_label=_vega_money('datum.c', hover_fmt, currency_symbol),
          power_label=_vega_power_text('datum.curve_power'),
      )
      .mark_line(color=charts.DARK_BLUE, strokeWidth=2.2, point='transparent')
      .encode(
          x=alt.X(
              'c:Q',
              title=report_text.simulator_cpic_axis_title(currency_symbol),
              axis=alt.Axis(format=axis_fmt),
              scale=alt.Scale(nice=False, zero=False),
          ),
          y=charts.percent_y_axis(
              'curve_power:Q', report_text.SIMULATOR_ICPA_Y_TITLE
          ),
          tooltip=tooltips,
      )
  )

  ref_df = pd.DataFrame(
      [{'c': simulator.planning_cpic, 'power': _SIM_HIGH_POWER}]
  )
  rule_80 = charts.rule(ref_df, charts.GREY_700, dash=(4, 4), y='power:Q')
  rule_cpic = charts.rule(ref_df, charts.GREY_700, dash=(2, 3), x='c:Q')
  rule_label = (
      alt.Chart(ref_df)
      .mark_text(
          align='left',
          baseline='top',
          dx=4,
          y=6,
          color=charts.GREY_700,
          text=report_text.simulator_cpic_rule_label(
              cpic_is_user_goal=simulator.cpic_is_user_goal
          ),
      )
      .encode(x='c:Q')
  )
  dot = (
      cells_base.transform_calculate(
          sim_cpic_value='sim_cpic',
          cpic_label=_vega_money('sim_cpic', hover_fmt, currency_symbol),
          power_label=_vega_power_text('datum.power'),
      )
      .mark_point(
          filled=True, shape='circle', size=110, color=charts.DARK_BLUE
      )
      .encode(x='sim_cpic_value:Q', y='power:Q', tooltip=tooltips)
  )
  return alt.layer(curve, rule_80, rule_cpic, rule_label, dot).properties(
      width=_SIM_ICPA_WIDTH,
      height=_SIM_PANEL_HEIGHT,
      title=charts.title_params(report_text.SIMULATOR_ICPA_TITLE, offset=10),
  )


def _simulator_takeaway(
    simulator: report_data.PowerSimulator,
    cells_base: alt.Chart,
    *,
    cpic_fmt: str,
    currency_symbol: str,
) -> alt.LayerChart:
  """Builds the live summary lines and guardrail check below the charts."""
  spend_phrase = report_text.simulator_spend_phrase(
      simulator.shared_experiment_type,
      spend_mode=simulator.spend_mode,
      has_go_dark=simulator.has_go_dark,
  )
  cpic_expr = _vega_money('sim_cpic', cpic_fmt, currency_symbol)
  spend_expr = _vega_money('datum.spend', ',.0f', currency_symbol)
  spend80_expr = _vega_money('datum.spend80', ',.0f', currency_symbol)

  if simulator.spend_mode == 'bau_pct':
    line1_tpl = report_text.SIMULATOR_TAKEAWAY_LINE1.replace(
        '{bau_pct}', report_text.SIMULATOR_TAKEAWAY_BAU_PCT
    )
    line1_expr = _vega_format(
        line1_tpl,
        spend=spend_expr,
        phrase=json.dumps(spend_phrase),
        # Up to one decimal, so a fractional plan (35.5%) isn't rounded.
        pct="format(datum.effective_spend, '.1~f')",
        cpic=cpic_expr,
    )
  else:
    line1_tpl = report_text.SIMULATOR_TAKEAWAY_LINE1.replace('{bau_pct}', '')
    line1_expr = _vega_format(
        line1_tpl,
        spend=spend_expr,
        phrase=json.dumps(spend_phrase),
        cpic=cpic_expr,
    )
  line1b_expr = _vega_format(
      report_text.SIMULATOR_TAKEAWAY_LINE1B,
      power=_vega_power_text('datum.power'),
      spend80=spend80_expr,
  )

  guardrails = report_text.simulator_guardrails(
      planning_cpic=simulator.planning_cpic,
      cpic_is_user_goal=simulator.cpic_is_user_goal,
      has_heavy_up=simulator.has_heavy_up,
      currency_symbol=currency_symbol,
  )
  plan = simulator.planning_cpic
  spend0 = simulator.spend_slider.initial
  lo_tol, hi_tol = 1.0 - _SIM_REL_TOL, 1.0 + _SIM_REL_TOL
  cpic_lo_red = _SIM_CPIC_UNREALISTIC_RATIO * plan * lo_tol
  cpic_lo_warn = _SIM_CPIC_OPTIMISTIC_RATIO * plan * lo_tol
  cpic_hi_info = _SIM_CPIC_CONSERVATIVE_RATIO * plan * hi_tol
  cpic_hi_warn = _SIM_CPIC_VERY_CONSERVATIVE_RATIO * plan * hi_tol
  if simulator.spend_mode == 'bau_pct':
    # `effective_spend` is capped per cell (e.g. a go-dark cell at 100% of
    # BAU), so cap the starting spend the same way; otherwise a capped cell
    # next to a large heavy-up could never clear the <0.5x check.
    spend_ref = (
        f'(isValid(datum.max_bau_pct) ? min({spend0!r}, datum.max_bau_pct)'
        f' : {spend0!r})'
    )
    spend_hi = f'{_SIM_SPEND_HIGH_RATIO * hi_tol!r} * {spend_ref}'
    spend_lo = f'{_SIM_SPEND_LOW_RATIO * lo_tol!r} * {spend_ref}'
  else:
    spend_hi = repr(_SIM_SPEND_HIGH_RATIO * spend0 * hi_tol)
    spend_lo = repr(_SIM_SPEND_LOW_RATIO * spend0 * lo_tol)

  msg_unrealistic = _vega_format(guardrails.unrealistic_cpic, cpic=cpic_expr)
  msg_optimistic = _vega_format(guardrails.optimistic_cpic, cpic=cpic_expr)
  msg_very_cons = _vega_format(
      guardrails.very_conservative_cpic, cpic=cpic_expr
  )
  msg_cons = _vega_format(guardrails.conservative_cpic, cpic=cpic_expr)

  line2_expr = (
      f'sim_cpic < {cpic_lo_red!r} ? ({msg_unrealistic}) : ('
      f'sim_cpic < {cpic_lo_warn!r} ? ({msg_optimistic}) : ('
      f'sim_cpic > {cpic_hi_warn!r} ? ({msg_very_cons}) : ('
      f'datum.effective_spend > {spend_hi} ?'
      f' {json.dumps(guardrails.spend_high)} : ('
      f'datum.effective_spend < {spend_lo} ?'
      f' {json.dumps(guardrails.spend_low)} : ('
      f'sim_cpic > {cpic_hi_info!r} ? ({msg_cons}) :'
      f' {json.dumps(guardrails.aligned)})))))'
  )
  line2_color_expr = (
      f'sim_cpic < {cpic_lo_red!r} ? {json.dumps(charts.RED)} : (('
      f'sim_cpic < {cpic_lo_warn!r} || sim_cpic > {cpic_hi_warn!r}'
      f' || datum.effective_spend > {spend_hi}'
      f' || datum.effective_spend < {spend_lo}) ?'
      f' {json.dumps(charts.ORANGE)} : {json.dumps(charts.GREY_700)})'
  )

  takeaway_base = cells_base.transform_calculate(
      line1=line1_expr,
      line1b=line1b_expr,
      line2=line2_expr,
      line2_color=line2_color_expr,
  )
  line1 = takeaway_base.mark_text(
      align='left', baseline='top', fontSize=12, color=_SIM_TEXT
  ).encode(x=alt.value(0), y=alt.value(0), text='line1:N')
  line1b = takeaway_base.mark_text(
      align='left', baseline='top', fontSize=12, color=_SIM_TEXT
  ).encode(x=alt.value(12), y=alt.value(17), text='line1b:N')
  line2 = takeaway_base.mark_text(
      align='left', baseline='top', fontSize=12, fontWeight=500
  ).encode(
      x=alt.value(0),
      y=alt.value(38),
      text='line2:N',
      color=alt.Color('line2_color:N', scale=None),
  )
  return alt.layer(line1, line1b, line2).properties(
      width=_SIM_WIDTH, height=_SIM_TAKEAWAY_HEIGHT
  )


def _grid_decimals(*values: float) -> int:
  """Decimals, up to 4, that show every one of `values` exactly."""
  decimals = 0
  for value in values:
    if float(value).is_integer():
      continue
    fraction = f'{value:.8f}'.rstrip('0').partition('.')[2]
    # Values too small to show in 8 decimals also get 4.
    decimals = max(decimals, min(4, len(fraction)) if fraction else 4)
  return decimals


def _simulator_control_formats(
    simulator: report_data.PowerSimulator,
    *,
    cpic_digits: int,
    currency_symbol: str,
) -> dict[str, dict[str, object]]:
  """Display formats of the spend and iCPA sliders, keyed by param name.

  The report script reads them from the chart's `usermeta` to show each
  slider's live value, range, and plan marker in the report's style.

  Args:
    simulator: Simulator inputs and slider ranges.
    cpic_digits: Decimal digits of the live target-iCPA readout.
    currency_symbol: Currency prefix of spends and iCPAs.

  Returns:
    `{'sim_spend': {...}, 'sim_cpic': {...}}` with each slider's prefix,
    suffix, decimals, plan value, and labels; in `% of BAU` mode, the spend
    entry also has per-cell caps when any cell is capped.
  """
  bau_pct = simulator.spend_mode == 'bau_pct'
  spend_slider = simulator.spend_slider
  spend: dict[str, object] = {
      'prefix': '' if bau_pct else currency_symbol,
      'suffix': '%' if bau_pct else '',
      # Every grid value is the minimum plus whole steps, so the step, the
      # minimum, and the plan set the decimals (e.g. a 180.5% plan on a
      # 2-point step still reads 180.5%, like the takeaway).
      'decimals': _grid_decimals(
          spend_slider.step, spend_slider.minimum, spend_slider.initial
      ),
      'plan': spend_slider.initial,
      'planLabel': report_text.SIMULATOR_PLANNED_SPEND_LABEL,
      'resetLabel': report_text.SIMULATOR_RESET_LABEL,
  }
  if bau_pct:
    # Cells capped below the slider's maximum (go-dark cells at 100% of BAU),
    # so the readout can show the cap the charts apply to the active cell.
    caps: dict[str, dict[str, float]] = {}
    for cell in simulator.cells:
      if cell.max_bau_pct is not None and (
          cell.max_bau_pct < spend_slider.maximum
      ):
        caps.setdefault(cell.design_id, {})[cell.cell] = cell.max_bau_pct
    if caps:
      spend['caps'] = caps
      # The chart falls back to a candidate's first cell when the picked
      # cell isn't one of its own; the readout does the same.
      spend['cells'] = _candidate_cells_map(simulator)
      spend['capLabel'] = report_text.SIMULATOR_CAPPED_READOUT
  return {
      'sim_spend': spend,
      'sim_cpic': {
          'prefix': currency_symbol,
          'suffix': '',
          'decimals': cpic_digits,
          'plan': simulator.planning_cpic,
          'planLabel': report_text.simulator_cpic_rule_label(
              cpic_is_user_goal=simulator.cpic_is_user_goal
          ),
          'resetLabel': report_text.SIMULATOR_RESET_LABEL,
      },
  }


def power_simulator_chart(
    simulator: report_data.PowerSimulator,
    *,
    currency_symbol: str = '',
) -> alt.VConcatChart:
  """Builds the interactive what-if power simulator chart.

  Args:
    simulator: Precomputed simulator inputs and bounds from
      `report_data.power_simulator`.
    currency_symbol: Currency symbol prefixed to monetary values.

  Returns:
    A `VConcatChart` with bound spend, target-iCPA, sidedness, and alpha
    controls, optional cell selector pills, KPI scorecard, bell-curve and
    iCPA-power panels, and live guardrail takeaway.
  """
  # The finer of the plan and the slider step, so small iCPAs never round to
  # $0.00 and match the slider; plans of $0.50 and up keep 2 decimals. The
  # scorecard, takeaway, and slider readout all share it.
  digits = report_text.icpd_digits(
      min(simulator.planning_cpic, simulator.cpic_slider.step), min_digits=2
  )
  cpic_fmt = f',.{digits}f'

  pills_chart: alt.LayerChart | None = None
  cand_cells_map: dict[str, list[str]] | None = None
  if simulator.cell_options:
    raw_cells_map = _candidate_cells_map(simulator)
    pills_chart = _simulator_cell_pills(simulator, raw_cells_map)
    if pills_chart is not None:
      cand_cells_map = raw_cells_map

  cells_frame = _simulator_cells_frame(simulator, cand_cells_map)
  cells_base = _simulator_core_transforms(
      alt.Chart(cells_frame), simulator, has_cells=cand_cells_map is not None
  )

  scorecard = _simulator_scorecard(
      cells_base, cpic_digits=digits, currency_symbol=currency_symbol
  )
  top_panel: alt.VConcatChart | alt.LayerChart = (
      alt.vconcat(pills_chart, scorecard, spacing=10)
      if pills_chart is not None
      else scorecard
  )
  bell = _simulator_bell_panel(simulator, cells_base)
  icpa = _simulator_icpa_panel(
      simulator, cells_base, currency_symbol=currency_symbol
  )
  takeaway = _simulator_takeaway(
      simulator, cells_base, cpic_fmt=cpic_fmt, currency_symbol=currency_symbol
  )

  spend_param = alt.param(
      name='sim_spend',
      value=simulator.spend_slider.initial,
      bind=alt.binding_range(
          min=simulator.spend_slider.minimum,
          max=simulator.spend_slider.maximum,
          step=simulator.spend_slider.step,
          name=report_text.simulator_spend_control_label(
              simulator.shared_experiment_type,
              spend_mode=simulator.spend_mode,
              currency_symbol=currency_symbol,
              has_go_dark=simulator.has_go_dark,
          ),
      ),
  )
  cpic_param = alt.param(
      name='sim_cpic',
      value=simulator.cpic_slider.initial,
      bind=alt.binding_range(
          min=simulator.cpic_slider.minimum,
          max=simulator.cpic_slider.maximum,
          step=simulator.cpic_slider.step,
          name=f'{report_text.simulator_cpic_axis_title(currency_symbol)}: ',
      ),
  )
  sided_param = alt.param(
      name='sim_sided',
      value=simulator.initial_test_type.name,
      bind=alt.binding_radio(
          options=[v for v, _ in report_text.SIMULATOR_TEST_OPTIONS],
          labels=[label for _, label in report_text.SIMULATOR_TEST_OPTIONS],
          name=report_text.SIMULATOR_TEST_CONTROL_LABEL,
      ),
  )
  alpha_param = alt.param(
      name='sim_alpha',
      value=simulator.initial_alpha,
      bind=alt.binding_radio(
          options=list(simulator.alpha_options),
          labels=[
              report_text.simulator_alpha_label(a)
              for a in simulator.alpha_options
          ],
          name=report_text.SIMULATOR_ALPHA_CONTROL_LABEL,
      ),
  )
  design_param = charts.design_selection_param(simulator.selected_design_id)

  return (
      alt.vconcat(
          top_panel,
          alt.hconcat(bell, icpa, spacing=_SIM_PANEL_SPACING),
          takeaway,
          spacing=_SIM_VCONCAT_SPACING,
      )
      .add_params(
          spend_param, cpic_param, sided_param, alpha_param, design_param
      )
      .resolve_scale(x='independent', y='independent', color='independent')
      .properties(
          usermeta={
              'geoxControls': _simulator_control_formats(
                  simulator,
                  cpic_digits=digits,
                  currency_symbol=currency_symbol,
              )
          }
      )
  )
