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

"""Shared chart styling for the GeoX HTML reports.

This module holds the palette, fonts and small helpers that every report chart
uses, so that the design and analysis reports look consistent.
"""

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any

import altair as alt

# Fonts.
FONT = 'Google Sans, Roboto, Arial, sans-serif'

# Neutral palette.
GREY_900 = '#202124'
GREY_700 = '#5F6368'
GREY_500 = '#9AA0A6'
GREY_300 = '#DADCE0'
GREY_200 = '#E8EAED'
GREY_100 = '#F1F3F4'

# Semantic palette.
BLUE = '#1A73E8'
GREEN = '#188038'
RED = '#D93025'
YELLOW = '#F9AB00'
ORANGE = '#E8710A'
PURPLE = '#A142F4'
TEAL = '#12B5CB'
PINK = '#E52592'
BROWN = '#8D6E63'
# Accents of the trade-off chart, the simulator and the usable-data chart.
LIGHT_BLUE = '#8AB4F8'
DARK_BLUE = '#1967D2'
AMBER = '#B06000'
LIGHT_GREEN = '#CEEAD6'

CONTROL_COLOR = '#34A853'
EXCLUDED_COLOR = RED
OBSERVED_COLOR = BLUE
CI_COLOR = '#AECBFA'
COOLDOWN_COLOR = '#FEF7E0'
TEST_COLOR = '#E8F0FE'

# Treatment cell colours, in cell order.
# Green and red are reserved for control and excluded geos.
TREATMENT_COLORS = (BLUE, ORANGE, PURPLE, TEAL, PINK, BROWN)

CONTROL_LABEL = 'Control'
EXCLUDED_LABEL = 'Excluded'
NOT_IN_TEST_LABEL = 'Not in test'
_RESERVED_GROUP_LABELS = frozenset({
    CONTROL_LABEL,
    EXCLUDED_LABEL,
    NOT_IN_TEST_LABEL,
})

# Name of the Vega signal that holds the currently selected design ID. Charts
# that depend on the selected candidate declare a variable parameter with this
# name, and the page script updates it when the user picks a candidate.
DESIGN_SELECTION = 'geox_selected_design'

DEFAULT_WIDTH = 520
DEFAULT_HEIGHT = 260
# Date ticks read 'Apr 3' instead of Vega-Lite's default mix of 'Thu 02',
# 'Apr 05' and 'April'; a tick on Jan 1 shows the year so windows that cross
# a year stay readable.
DATE_LABEL_EXPR = (
    "timeFormat(datum.value, '%m-%d') === '01-01'"
    " ? timeFormat(datum.value, '%Y') : timeFormat(datum.value, '%b %-d')"
)
_DAY_MS = 86_400_000
# Most ticks on a weekly date axis.
_MAX_WEEK_TICKS = 8
DATE_TOOLTIP = alt.Tooltip('date:T', title='Date', format='%b %-d, %Y')


def date_x(weeks: Sequence[Any] | None = None) -> alt.X:
  """X encoding of a `date` field with 'Apr 3' ticks.

  Daily ticks stay at least a day apart, so short windows do not repeat a
  label. Weekly ticks sit on the data's own week starts, which can fall on any
  weekday, instead of every other day or on Sundays.

  Args:
    weeks: Week starts of weekly data, or None for daily data.

  Returns:
    The encoding.
  """
  values = alt.Undefined
  if weeks is not None:
    starts = sorted(set(weeks))
    # Ceiling division; at least 1, so an empty frame gets no ticks.
    step = max(1, -(-len(starts) // _MAX_WEEK_TICKS))
    values = [
        alt.DateTime(year=d.year, month=d.month, date=d.day)
        for d in starts[::step]
    ]
  return alt.X(
      'date:T',
      title=None,
      axis=alt.Axis(
          labelExpr=DATE_LABEL_EXPR,
          labelOverlap=True,
          tickMinStep=_DAY_MS if weeks is None else alt.Undefined,
          values=values,
      ),
  )


def rule(
    data: Any, color: str, dash: Sequence[float] | None = None, **encoding: Any
) -> alt.Chart:
  """Reference rule from raw data or an unencoded base chart."""
  if isinstance(data, alt.Chart):
    if data.mark is not alt.Undefined or data.encoding is not alt.Undefined:
      raise ValueError('rule() requires raw data or an unencoded alt.Chart.')
    chart = data
  else:
    chart = alt.Chart(data)
  stroke_dash = list(dash) if dash is not None else alt.Undefined
  return chart.mark_rule(color=color, strokeDash=stroke_dash).encode(
      **encoding
  )


def treatment_color(index: int) -> str:
  """Returns the colour for the treatment cell at the given 0-based index."""
  if index < 0:
    raise ValueError(f'index must be non-negative, got {index}.')
  return TREATMENT_COLORS[index % len(TREATMENT_COLORS)]


def group_color_map(treatment_labels: Sequence[str]) -> Mapping[str, str]:
  """Colour of each treatment group, control and excluded geos."""
  seen: set[str] = set()
  colors: dict[str, str] = {}
  for i, label in enumerate(treatment_labels):
    if label in _RESERVED_GROUP_LABELS:
      raise ValueError(
          f'treatment_labels cannot contain reserved label {label!r}.'
      )
    if label in seen:
      raise ValueError(f'Duplicate treatment label {label!r}.')
    seen.add(label)
    colors[label] = treatment_color(i)
  colors[CONTROL_LABEL] = CONTROL_COLOR
  colors[EXCLUDED_LABEL] = EXCLUDED_COLOR
  return colors


def group_color_scale(treatment_labels: Sequence[str]) -> alt.Scale:
  """Scale for treatment, control, excluded and non-test groups."""
  colors = {**group_color_map(treatment_labels), NOT_IN_TEST_LABEL: GREY_100}
  return alt.Scale(domain=list(colors), range=list(colors.values()))


def design_selection_param(default_design_id: str) -> alt.Parameter:
  """Returns the variable parameter that tracks the selected design."""
  return alt.param(name=DESIGN_SELECTION, value=default_design_id)


def title_params(
    text: str,
    *,
    subtitle: str | None = None,
    offset: int | None = None,
) -> alt.TitleParams:
  """Returns styled Vega-Lite title parameters for a chart or panel."""
  return alt.TitleParams(
      text,
      subtitle=subtitle if subtitle is not None else alt.Undefined,
      anchor='start',
      font=FONT,
      fontSize=14,
      fontWeight=600,
      color=GREY_900,
      subtitleColor=GREY_700 if subtitle is not None else alt.Undefined,
      subtitleFont=FONT if subtitle is not None else alt.Undefined,
      offset=offset if offset is not None else alt.Undefined,
  )


def percent_y_axis(field: str, title: str) -> alt.Y:
  """A 0–100% y axis."""
  return alt.Y(
      field,
      title=title,
      axis=alt.Axis(format='.0%'),
      scale=alt.Scale(domain=[0, 1]),
  )


@dataclasses.dataclass(frozen=True)
class Framing:
  """Title and reading guide for a chart.

  Attributes:
    title: Short chart title, phrased as the question it answers.
    subtitle: Optional one-line subtitle under the title.
    reading_guide: Plain-language "how to read this chart" text, shown inline
      in the Executive view and behind an "ⓘ How to read" button in the Full
      view.
    takeaway: One-sentence conclusion shown under the chart ("→ ...").

  `to_json` uses only `title` and `subtitle`; `reading_guide` and `takeaway` are
  card metadata rendered by the HTML chart template.
  """

  title: str
  subtitle: str | None = None
  reading_guide: str | None = None
  takeaway: str | None = None


_BASE_CONFIG: dict[str, Any] = {
    'font': FONT,
    'background': 'transparent',
    'view': {'stroke': None},
    'axis': {
        'labelColor': GREY_700,
        'titleColor': GREY_700,
        'gridColor': GREY_100,
        'domainColor': GREY_300,
        'tickColor': GREY_300,
        'labelFontSize': 11,
        'titleFontSize': 12,
        'titleFontWeight': 500,
    },
    'legend': {
        'labelColor': GREY_700,
        'titleColor': GREY_700,
        'orient': 'bottom',
        'labelFontSize': 11,
        'titleFontSize': 12,
        'symbolType': 'circle',
    },
}


def to_json(
    chart: alt.TopLevelMixin, framing: Framing | None = None
) -> str:
  """Returns the Vega-Lite JSON of a chart with the GeoX title and look.

  Args:
    chart: The chart.
    framing: Title and subtitle to show above the chart, if any.

  Returns:
    The chart's Vega-Lite spec as JSON.
  """
  if framing is not None:
    chart = chart.properties(
        title=title_params(
            framing.title,
            subtitle=framing.subtitle or None,
            offset=12,
        )
    )
  raw_config = getattr(chart, 'config', alt.Undefined)
  if isinstance(raw_config, Mapping):
    existing_config = dict(raw_config)
  elif isinstance(raw_config, alt.SchemaBase):
    existing_config = raw_config.to_dict()
  else:
    existing_config = {}
  merged_config = alt.utils.update_nested(
      _BASE_CONFIG, existing_config, copy=True
  )
  chart = chart.properties(config=alt.Config.from_dict(merged_config))
  # Force inline data (overriding notebook transformers like json/data_server),
  # lift the 5,000-row cap for large heatmaps, and reset the active theme so
  # notebook-global styles do not leak into report cards. Altair's PluginEnabler
  # __exit__ omits `| None` on its exception args, triggering pyrefly errors.
  theme_registry = getattr(alt, 'theme', None) or getattr(alt, 'themes')
  with (
      # pyrefly: ignore[bad-context-manager]
      alt.data_transformers.enable('default'),
      # pyrefly: ignore[bad-context-manager]
      alt.data_transformers.disable_max_rows(),
      theme_registry.enable('default'),
  ):
    return chart.to_json()
