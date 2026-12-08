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
import datetime

import altair as alt
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
import pandas as pd

_WEEKDAYS = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')
_PHASE_YELLOW = '#FDD663'
_MONTH_WIDTH = 210
_CELL_HEIGHT = 30
_MAX_MONTHS_PER_ROW = 3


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
