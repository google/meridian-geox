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

"""Tests for the shared GeoX chart styling."""

import json
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import altair as alt
from meridian_geox.visualizations import charts
import pandas as pd


def _chart() -> alt.Chart:
  return (
      alt.Chart(pd.DataFrame({'x': [1, 2], 'y': [3, 4]}))
      .mark_line()
      .encode(x='x:Q', y='y:Q')
  )


class ChartsTest(parameterized.TestCase):

  def test_treatment_color_wraps_around(self):
    n = len(charts.TREATMENT_COLORS)
    self.assertEqual(charts.treatment_color(0), charts.TREATMENT_COLORS[0])
    self.assertEqual(charts.treatment_color(n), charts.TREATMENT_COLORS[0])
    self.assertEqual(charts.treatment_color(n + 1), charts.TREATMENT_COLORS[1])

  def test_treatment_color_rejects_negative_index(self):
    with self.assertRaises(ValueError):
      charts.treatment_color(-1)

  def test_treatment_colors_avoid_control_and_excluded(self):
    self.assertNotIn(charts.CONTROL_COLOR, charts.TREATMENT_COLORS)
    self.assertNotIn(charts.EXCLUDED_COLOR, charts.TREATMENT_COLORS)

  def test_group_color_map(self):
    self.assertEqual(
        charts.group_color_map(['T1']),
        {
            'T1': charts.treatment_color(0),
            charts.CONTROL_LABEL: charts.CONTROL_COLOR,
            charts.EXCLUDED_LABEL: charts.EXCLUDED_COLOR,
        },
    )

  def test_group_color_map_empty_and_validation(self):
    self.assertEqual(
        charts.group_color_map([]),
        {
            charts.CONTROL_LABEL: charts.CONTROL_COLOR,
            charts.EXCLUDED_LABEL: charts.EXCLUDED_COLOR,
        },
    )
    empty_scale = charts.group_color_scale([]).to_dict()
    self.assertEqual(
        empty_scale['domain'],
        [charts.CONTROL_LABEL, charts.EXCLUDED_LABEL, charts.NOT_IN_TEST_LABEL],
    )
    for reserved in (
        charts.CONTROL_LABEL,
        charts.EXCLUDED_LABEL,
        charts.NOT_IN_TEST_LABEL,
    ):
      with self.assertRaises(ValueError):
        charts.group_color_map([reserved])
    with self.assertRaises(ValueError):
      charts.group_color_map(['T1', 'T1'])

  def test_group_color_scale_aligns_domain_and_range(self):
    scale = charts.group_color_scale(['Treatment 1', 'Treatment 2']).to_dict()
    self.assertEqual(
        scale['domain'],
        [
            'Treatment 1',
            'Treatment 2',
            charts.CONTROL_LABEL,
            charts.EXCLUDED_LABEL,
            charts.NOT_IN_TEST_LABEL,
        ],
    )
    self.assertEqual(
        scale['range'],
        [
            charts.treatment_color(0),
            charts.treatment_color(1),
            charts.CONTROL_COLOR,
            charts.EXCLUDED_COLOR,
            charts.GREY_100,
        ],
    )

  def test_rule_solid_and_dashed(self):
    solid = charts.rule(pd.DataFrame({'y': [0]}), charts.GREY_500, y='y:Q')
    self.assertEqual(solid.to_dict()['mark']['color'], charts.GREY_500)
    self.assertNotIn('strokeDash', solid.to_dict()['mark'])

    base = alt.Chart(pd.DataFrame({'y': [1]})).transform_calculate(z='datum.y')
    dashed = charts.rule(base, charts.RED, dash=[4, 3], y='z:Q').to_dict()
    self.assertEqual(dashed['mark']['strokeDash'], [4, 3])
    self.assertEqual(dashed['mark']['color'], charts.RED)
    self.assertEqual(set(dashed['encoding']), {'y'})

    no_dash = charts.rule(
        pd.DataFrame({'y': [0]}), charts.BLUE, dash=[], y='y:Q'
    ).to_dict()
    self.assertEqual(no_dash['mark']['strokeDash'], [])

  def test_rule_rejects_encoded_chart(self):
    with self.assertRaises(ValueError):
      charts.rule(_chart(), charts.RED, y='y:Q')

  def test_title_params_and_percent_y_axis(self):
    self.assertEqual(
        charts.title_params('T').to_dict(),
        {
            'text': 'T',
            'anchor': 'start',
            'font': charts.FONT,
            'fontSize': 14,
            'fontWeight': 600,
            'color': charts.GREY_900,
        },
    )
    self.assertEqual(
        charts.percent_y_axis('p:Q', 'P').to_dict(),
        {
            'field': 'p',
            'type': 'quantitative',
            'title': 'P',
            'axis': {'format': '.0%'},
            'scale': {'domain': [0, 1]},
        },
    )

  def test_date_axis_labels_month_and_day(self):
    chart = (
        alt.Chart(pd.DataFrame({'date': ['2020-04-02'], 'y': [1]}))
        .mark_line()
        .encode(x=charts.date_x(), y='y:Q')
    )
    axis = json.loads(chart.to_json())['encoding']['x']['axis']
    self.assertEqual(
        axis,
        {
            'labelExpr': charts.DATE_LABEL_EXPR,
            'labelOverlap': True,
            'tickMinStep': 86_400_000,
        },
    )
    # 'Apr 3' (no weekday, no leading zero); the year on Jan 1.
    self.assertIn("'%b %-d'", charts.DATE_LABEL_EXPR)
    self.assertIn("'01-01' ? timeFormat(datum.value, '%Y')",
                  charts.DATE_LABEL_EXPR)

  def test_weekly_date_axis_ticks_on_week_starts(self):
    # 17 Wednesday-start weeks, out of order: every 3rd week gets a tick, so
    # there are at most 8 and none falls between two data points.
    weeks = pd.date_range('2020-01-01', periods=17, freq='7D')
    chart = (
        alt.Chart(pd.DataFrame({'date': weeks}))
        .mark_line()
        .encode(x=charts.date_x(list(weeks[::-1])))
    )
    axis = json.loads(chart.to_json())['encoding']['x']['axis']
    self.assertEqual(
        axis['values'],
        [{'year': 2020, 'month': m, 'date': d} for m, d in (
            (1, 1), (1, 22), (2, 12), (3, 4), (3, 25), (4, 15)
        )],
    )
    self.assertNotIn('tickMinStep', axis)

  def test_weekly_date_axis_without_weeks_has_no_ticks(self):
    # An empty weekly frame must not divide the ticks by a zero step.
    chart = (
        alt.Chart(pd.DataFrame({'date': pd.to_datetime([])}))
        .mark_line()
        .encode(x=charts.date_x([]))
    )
    axis = json.loads(chart.to_json())['encoding']['x']['axis']
    self.assertEqual(axis['values'], [])

  def test_date_tooltip_reads_like_the_hover_guide(self):
    # 'Date: Apr 8, 2020', as in the v3 hover tooltip.
    self.assertEqual(
        charts.DATE_TOOLTIP.to_dict(),
        {
            'field': 'date',
            'type': 'temporal',
            'title': 'Date',
            'format': '%b %-d, %Y',
        },
    )

  def test_design_selection_param_name(self):
    spec = _chart().add_params(charts.design_selection_param('abc')).to_dict()
    self.assertEqual(
        spec['params'], [{'name': charts.DESIGN_SELECTION, 'value': 'abc'}]
    )

  def test_to_json_sets_title_and_subtitle(self):
    spec = json.loads(
        charts.to_json(
            _chart(),
            charts.Framing('Where would the test run?', subtitle='Sub'),
        )
    )
    self.assertEqual(spec['title']['text'], 'Where would the test run?')
    self.assertEqual(spec['title']['subtitle'], 'Sub')
    self.assertEqual(spec['title']['anchor'], 'start')

  @parameterized.named_parameters(
      dict(testcase_name='none', framing=charts.Framing('Title')),
      dict(testcase_name='empty', framing=charts.Framing('Title', subtitle='')),
  )
  def test_to_json_without_subtitle(self, framing: charts.Framing):
    spec = json.loads(charts.to_json(_chart(), framing))
    self.assertNotIn('subtitle', spec['title'])

  def test_to_json_without_framing_has_no_title(self):
    spec = json.loads(charts.to_json(_chart()))
    self.assertNotIn('title', spec)
    self.assertEqual(spec['config']['legend']['orient'], 'bottom')

  def test_to_json_allows_more_than_5000_rows(self):
    chart = alt.Chart(pd.DataFrame({'x': range(6000), 'y': range(6000)}))
    spec = json.loads(charts.to_json(chart.mark_line().encode(x='x', y='y')))
    self.assertLen(next(iter(spec['datasets'].values())), 6000)

  def test_to_json_applies_shared_look(self):
    spec = json.loads(charts.to_json(_chart()))
    self.assertEqual(spec['config']['font'], charts.FONT)
    self.assertEqual(spec['config']['background'], 'transparent')
    self.assertIsNone(spec['config']['view']['stroke'])
    self.assertEqual(spec['config']['axis']['gridColor'], charts.GREY_100)
    self.assertEqual(spec['config']['axis']['labelFontSize'], 11)
    self.assertEqual(spec['config']['axis']['titleFontWeight'], 500)
    self.assertEqual(spec['mark']['type'], 'line')

  def test_to_json_preserves_caller_config_and_composites(self):
    layered = alt.layer(
        _chart(),
        charts.rule(pd.DataFrame({'y': [3]}), charts.GREY_500, y='y:Q'),
    ).configure_axis(grid=False).configure_legend(orient='top')
    spec = json.loads(charts.to_json(layered))
    self.assertLen(spec['layer'], 2)
    self.assertFalse(spec['config']['axis']['grid'])
    self.assertEqual(spec['config']['axis']['labelColor'], charts.GREY_700)
    self.assertEqual(spec['config']['legend']['orient'], 'top')
    self.assertEqual(spec['config']['legend']['symbolType'], 'circle')

  def test_to_json_preserves_dict_config(self):
    spec = json.loads(
        charts.to_json(_chart().properties(config={'axis': {'grid': False}}))
    )
    self.assertFalse(spec['config']['axis']['grid'])
    self.assertEqual(spec['config']['axis']['labelColor'], charts.GREY_700)

  def test_to_json_inlines_data_under_non_default_transformer(self):
    # Altair's PluginEnabler.__exit__ omits `| None` on exception parameters.
    # pyrefly: ignore[bad-context-manager]
    with alt.data_transformers.enable('json'):
      spec = json.loads(charts.to_json(_chart()))
      self.assertEqual(alt.data_transformers.active, 'json')
    self.assertNotIn('url', spec['data'])
    self.assertEqual(
        spec['datasets'][spec['data']['name']],
        [{'x': 1, 'y': 3}, {'x': 2, 'y': 4}],
    )

  def test_to_json_resets_non_default_theme(self):
    theme_registry = getattr(alt, 'theme', None) or getattr(alt, 'themes')
    with theme_registry.enable('dark'):
      spec = json.loads(charts.to_json(_chart()))
      self.assertEqual(theme_registry.active, 'dark')
    self.assertNotIn('usermeta', spec)
    self.assertEqual(spec['config']['background'], 'transparent')

  def test_to_json_falls_back_to_legacy_themes_registry(self):
    with warnings.catch_warnings():
      warnings.simplefilter('ignore')
      legacy_themes = getattr(alt, 'themes')
      with (
          mock.patch.object(alt, 'themes', legacy_themes),
          mock.patch.object(alt, 'theme', None),
          legacy_themes.enable('dark'),
      ):
        spec = json.loads(charts.to_json(_chart()))
        self.assertEqual(legacy_themes.active, 'dark')
    self.assertNotIn('usermeta', spec)
    self.assertEqual(spec['config']['background'], 'transparent')


if __name__ == '__main__':
  absltest.main()
