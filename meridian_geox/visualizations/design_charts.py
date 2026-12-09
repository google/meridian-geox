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
import datetime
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


def _heatmap_frame(
    anomalies: pd.DataFrame, geos: Sequence[str], names: Mapping[str, str]
) -> tuple[pd.DataFrame, list[str]]:
  """Rows of `geos` with display labels, and the labels in `geos` order.

  Geos that share a display name are told apart by their location.

  Args:
    anomalies: Geo-week frame from `report_data.geo_week_anomalies`.
    geos: Geos to show, in display order.
    names: Display name per location.

  Returns:
    The rows with `geo_name` and ISO `week` columns, and the row order.
  """
  unique_geos = list(dict.fromkeys(geos))
  display = [names.get(geo, geo) for geo in unique_geos]
  labels = {
      geo: name if display.count(name) == 1 else f'{name} ({geo})'
      for geo, name in zip(unique_geos, display, strict=True)
  }
  frame = anomalies[anomalies['location'].isin(unique_geos)].copy()
  frame['geo_name'] = frame['location'].map(labels)
  frame['week'] = pd.to_datetime(frame['week']).dt.strftime('%Y-%m-%d')
  return frame, [labels[geo] for geo in unique_geos]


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
          color=alt.Color(
              'z:Q',
              title='Unusualness (z)',
              scale=alt.Scale(
                  scheme='redblue',
                  reverse=True,
                  domain=[-report_data.STRONG_Z, report_data.STRONG_Z],
                  clamp=True,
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
