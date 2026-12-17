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

"""Tests for GeoX analysis Altair charts."""

import dataclasses
import datetime
import json
import math
import re
import statistics
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
import altair as alt
from meridian_geox import api
from meridian_geox.visualizations import analysis_charts
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import report_text
import numpy as np
import pandas as pd


def _require_spec(chart: alt.TopLevelMixin | None) -> dict[str, Any]:
  """Spec of `chart` (None fails the test)."""
  assert chart is not None
  return report_test_utils.finite_spec(chart)


def _data_values(
    spec: dict[str, Any], layer: dict[str, Any]
) -> list[dict[str, Any]]:
  data = layer['data']
  if 'values' in data:
    return data['values']
  return spec['datasets'][data['name']]


def _layers(
    spec: dict[str, Any],
    mark_type: str,
    *,
    has_encoding: str | None = None,
) -> list[dict[str, Any]]:
  return [
      layer
      for layer in spec['layer']
      if layer['mark']['type'] == mark_type
      and (has_encoding is None or has_encoding in layer['encoding'])
  ]


def _find_layer(
    spec: dict[str, Any],
    mark_type: str,
    *,
    has_encoding: str | None = None,
) -> dict[str, Any]:
  matches = _layers(spec, mark_type, has_encoding=has_encoding)
  assert len(matches) == 1, f'Expected 1 {mark_type} layer, got {len(matches)}.'
  return matches[0]


def _phase_spans(spec: dict[str, Any]) -> list[tuple[str, int]]:
  phase_layer = _find_layer(spec, 'rect', has_encoding='x2')
  return [
      (
          row['phase'],
          (pd.Timestamp(row['end']) - pd.Timestamp(row['start'])).days,
      )
      for row in _data_values(spec, phase_layer)
  ]


def _milestone_rule(spec: dict[str, Any]) -> dict[str, Any]:
  # The hover guide is also a rule with x; it alone encodes opacity.
  (rule,) = [
      layer for layer in _layers(spec, 'rule', has_encoding='x')
      if 'opacity' not in layer['encoding']
  ]
  return rule


def _milestone_labels(spec: dict[str, Any]) -> list[str]:
  rule_layer = _milestone_rule(spec)
  return [row['label'] for row in _data_values(spec, rule_layer)]


def _pill_y_levels(spec: dict[str, Any]) -> tuple[set[float], set[str]]:
  rect_ys = {
      layer['encoding']['y']['value']
      for layer in _layers(spec, 'rect', has_encoding='y')
      if 'value' in layer['encoding']['y']
  }
  text_ys: set[float] = set()
  labels: set[str] = set()
  for layer in _layers(spec, 'text', has_encoding='y'):
    if 'value' in layer['encoding']['y']:
      text_ys.add(layer['encoding']['y']['value'])
      labels.update(row['label'] for row in _data_values(spec, layer))
  assert rect_ys == text_ys
  return rect_ys, labels


class AnalysisChartsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geos = report_test_utils.locations(6)
    self.design = report_test_utils.make_design(
        self.geos, {'cell_1': self.geos[:2]}
    )
    self.result, self.data = report_test_utils.make_analysis_inputs(
        self.design, observed_days=37
    )
    self.metrics = self.result.results['cell_1']
    self.window = report_data.analysis_window(self.result)

  def test_observed_counterfactual_with_cooldown(self):
    spec = _require_spec(
        analysis_charts.observed_counterfactual_chart(
            self.metrics, self.window, group_label='Treatment 1'
        )
    )
    self.assertEqual(
        _phase_spans(spec), [('Test', 30), ('Cooldown', 7)]
    )
    self.assertEqual(
        _data_values(spec, _milestone_rule(spec)),
        [
            {'date': '2020-03-31T00:00:00', 'label': 'Test start'},
            {'date': '2020-04-30T00:00:00', 'label': 'Cooldown'},
        ],
    )
    # Keeps full pretest range (starts 2020-01-01, 90 pretest + 37 test/cd).
    line_layer = _find_layer(spec, 'line')
    line_rows = _data_values(spec, line_layer)
    self.assertLen(line_rows, 2 * (90 + 37))
    self.assertEqual(
        {row['series'] for row in line_rows},
        {'Treatment 1 (observed)', 'Counterfactual (no ads change)'},
    )
    line_enc = line_layer['encoding']
    self.assertEqual(line_enc['y']['title'], 'Conversions in treatment geos')
    self.assertFalse(line_enc['y']['scale']['zero'])
    expected_domain = [
        'Counterfactual (no ads change)',
        'Treatment 1 (observed)',
    ]
    self.assertEqual(
        line_enc['color']['scale'],
        {
            'domain': expected_domain,
            'range': [charts.GREEN, charts.OBSERVED_COLOR],
        },
    )
    self.assertEqual(
        line_enc['strokeDash']['scale'],
        {'domain': expected_domain, 'range': [[5, 3], [1, 0]]},
    )
    self.assertEqual(spec['resolve']['scale']['color'], 'independent')

  def _hover_tips(self, spec):
    """Tooltip rows per date of a chart with the v3 hover guide."""
    (param,) = spec['params']
    self.assertEqual(
        param['select'],
        {
            'type': 'point',
            'fields': ['date'],
            'nearest': True,
            'on': 'pointerover',
            'clear': 'pointerout',
        },
    )
    (guide,) = [
        layer for layer in spec['layer']
        if layer.get('name') in param['views']
    ]
    self.assertEqual(guide['mark']['type'], 'rule')
    opacity = guide['encoding']['opacity']
    self.assertEqual(opacity['condition']['param'], param['name'])
    self.assertFalse(opacity['condition']['empty'])
    self.assertEqual(opacity['condition']['value'], 0.5)
    self.assertEqual(opacity['value'], 0.0)
    # One ordered tooltip object per kind of date, built in a Vega expression.
    self.assertEqual(guide['encoding']['tooltip']['field'], 'tooltip')
    (calc,) = guide['transform']
    self.assertEqual(calc['as'], 'tooltip')
    kinds = [
        re.findall(r'"([^"]+)": datum\["([^"]+)"\]', obj)
        for obj in re.findall(r'\{[^{}]*\}', calc['calculate'])
    ]
    return [
        {title: row[field] for title, field in kinds[row['tip_kind']]}
        for row in _data_values(spec, guide)
    ]

  def test_observed_counterfactual_hover_shows_both_series(self):
    spec = _require_spec(
        analysis_charts.observed_counterfactual_chart(self.metrics, self.window)
    )
    tips = self._hover_tips(spec)
    # One tooltip per day: 90 pretest days, then 37 test/cooldown days with CIs.
    self.assertLen(tips, 90 + 37)
    self.assertEqual(list(tips[0]), ['Date', 'Observed', 'Counterfactual'])
    self.assertEqual(
        list(tips[90]),
        ['Date', 'Observed', 'Counterfactual', 'CI lower', 'CI upper'],
    )
    cf = self.metrics.counterfactual_conversions
    first = cf[cf['lower_bound'].notna()].iloc[0]
    self.assertEqual(
        tips[90],
        {
            'Date': f'{first.name:%b} {first.name.day}, {first.name.year}',
            'Observed': report_text.format_number(first['observed'], 0),
            'Counterfactual': report_text.format_number(
                first['counterfactual'], 0
            ),
            'CI lower': report_text.format_number(first['lower_bound'], 0),
            'CI upper': report_text.format_number(first['upper_bound'], 0),
        },
    )

  def test_pointwise_hover_shows_gap_and_ci(self):
    spec = _require_spec(
        analysis_charts.pointwise_chart(self.metrics, self.window)
    )
    tips = self._hover_tips(spec)
    self.assertEqual(list(tips[0]), ['Date', 'Observed − counterfactual'])
    self.assertEqual(
        list(tips[-1]),
        ['Date', 'Observed − counterfactual', 'CI lower', 'CI upper'],
    )
    self.assertEqual(sum('CI lower' in tip for tip in tips), 37)

  def test_spend_pacing_hover_shows_both_groups(self):
    spend = report_data.spend_by_group(self.result, self.data, 'cell_1')
    spec = _require_spec(
        analysis_charts.spend_pacing_chart(spend, self.window, 'Treatment')
    )
    last_tip = self._hover_tips(spec)[-1]
    self.assertEqual(
        list(last_tip),
        ['Date', 'Treatment daily spend', 'Control daily spend'],
    )
    last = spend[spend['date'] == spend['date'].max()].set_index('group')
    self.assertEqual(
        last_tip['Treatment daily spend'],
        f"{report_text.format_number(last.loc['Treatment', 'spend'], 0)}"
        f" (index {last.loc['Treatment', 'index']:.0f})",
    )

  def test_observed_counterfactual_without_cooldown_and_value_mode(self):
    no_cd = report_test_utils.make_analysis_result(
        self.design, observed_days=30
    )
    window = report_data.analysis_window(no_cd)
    spec = _require_spec(
        analysis_charts.observed_counterfactual_chart(
            no_cd.results['cell_1'],
            window,
            response_is_value=True,
            currency_symbol='$',
        )
    )
    self.assertEqual(_phase_spans(spec), [('Test', 30)])
    self.assertEqual(_milestone_labels(spec), ['Test start'])
    self.assertEqual(
        _find_layer(spec, 'line')['encoding']['y']['title'],
        'Conversion value in treatment geos ($)',
    )
    last_tip = self._hover_tips(spec)[-1]
    for title in ('Observed', 'Counterfactual', 'CI lower', 'CI upper'):
      self.assertStartsWith(last_tip[title], '$')
    line_layer = _find_layer(spec, 'line')
    self.assertIn(
        {'field': 'value_label', 'title': 'Value', 'type': 'nominal'},
        line_layer['encoding']['tooltip'],
    )
    for row in _data_values(spec, line_layer):
      self.assertStartsWith(row['value_label'], '$')

  @parameterized.named_parameters(
      ('value', True, '−$1,234.5', 'Observed − counterfactual ($)'),
      ('count', False, '−1,234.5', 'Observed − counterfactual'),
  )
  def test_pointwise_chart_formats_gap_tooltip(
      self, response_is_value, expected_label, expected_y_title
  ):
    metrics = dataclasses.replace(
        self.metrics,
        pointwise_difference=self.metrics.pointwise_difference.assign(
            difference=-1_234.5
        ),
    )
    spec = _require_spec(
        analysis_charts.pointwise_chart(
            metrics,
            self.window,
            response_is_value=response_is_value,
            currency_symbol='$',
        )
    )
    line_layer = _find_layer(spec, 'line')
    self.assertEqual(line_layer['encoding']['y']['title'], expected_y_title)
    self.assertIn(
        {'field': 'difference_label', 'title': 'Daily gap', 'type': 'nominal'},
        line_layer['encoding']['tooltip'],
    )
    self.assertEqual(
        {row['difference_label'] for row in _data_values(spec, line_layer)},
        {expected_label},
    )

  def test_one_sided_infinite_bounds_preserve_infinity_tooltips(self):
    cf = self.metrics.counterfactual_conversions.copy()
    cf.loc[cf['upper_bound'].notna(), 'upper_bound'] = np.inf
    pw = self.metrics.pointwise_difference.copy()
    pw.loc[pw['lower_bound'].notna(), 'lower_bound'] = -np.inf
    metrics = dataclasses.replace(
        self.metrics, counterfactual_conversions=cf, pointwise_difference=pw
    )

    cf_finite = pd.concat(
        [cf['observed'], cf['counterfactual'], cf['lower_bound'].dropna()]
    )
    cf_high = float(cf_finite.max())
    cf_spec = _require_spec(
        analysis_charts.observed_counterfactual_chart(metrics, self.window)
    )
    cf_band_rows = _data_values(cf_spec, _find_layer(cf_spec, 'area'))
    self.assertLen(cf_band_rows, 37)
    self.assertTrue(all(row['upper_bound'] > cf_high for row in cf_band_rows))
    self.assertTrue(all(row['upper_label'] == '∞' for row in cf_band_rows))

    pw_low = float(pw['difference'].min())
    pw_spec = _require_spec(
        analysis_charts.pointwise_chart(metrics, self.window)
    )
    pw_band_rows = _data_values(pw_spec, _find_layer(pw_spec, 'area'))
    self.assertLen(pw_band_rows, 37)
    self.assertTrue(all(row['lower_bound'] < pw_low for row in pw_band_rows))
    self.assertTrue(all(row['lower_label'] == '−∞' for row in pw_band_rows))

  def test_two_sided_unbounded_ci_preserves_both_infinity_labels(self):
    pw_unbounded = self.metrics.pointwise_difference.copy()
    pw_unbounded.loc[pw_unbounded['lower_bound'].notna(), 'lower_bound'] = (
        -np.inf
    )
    pw_unbounded.loc[pw_unbounded['upper_bound'].notna(), 'upper_bound'] = (
        np.inf
    )
    spec = _require_spec(
        analysis_charts.pointwise_chart(
            dataclasses.replace(
                self.metrics, pointwise_difference=pw_unbounded
            ),
            self.window,
        )
    )
    ub_rows = _data_values(spec, _find_layer(spec, 'area'))
    self.assertLen(ub_rows, 37)
    self.assertTrue(all(r['lower_label'] == '−∞' for r in ub_rows))
    self.assertTrue(all(r['upper_label'] == '∞' for r in ub_rows))

  @parameterized.named_parameters(
      ('holdback', api.ExperimentType.HOLDBACK, 'Observed − counterfactual'),
      ('go_dark', api.ExperimentType.GO_DARK, 'Counterfactual − observed'),
  )
  def test_pointwise_chart_axis_labels_and_layers(
      self, experiment_type: api.ExperimentType, expected_y_title: str
  ):
    spec = _require_spec(
        analysis_charts.pointwise_chart(
            self.metrics, self.window, experiment_type=experiment_type
        )
    )
    line_layer = _find_layer(spec, 'line')
    self.assertEqual(line_layer['encoding']['y']['title'], expected_y_title)
    self.assertEqual(
        _find_layer(spec, 'rule', has_encoding='y')['mark']['strokeDash'],
        [4, 3],
    )
    self.assertEqual(
        [t['title'] for t in line_layer['encoding']['tooltip'] if 'title' in t],
        ['Date', 'Daily gap'],
    )

  @parameterized.named_parameters(
      ('interim_1_day', api.TimeGranularity.DAILY, 30, 1, [('Test', 1)],
       ['Test start']),
      ('daily_with_cooldown', api.TimeGranularity.DAILY, 30, 31,
       [('Test', 30), ('Cooldown', 1)], ['Test start', 'Cooldown']),
      ('weekly_with_cooldown', api.TimeGranularity.WEEKLY, 28, 42,
       [('Test', 28), ('Cooldown', 14)], ['Test start', 'Cooldown']),
      ('weekly_no_cooldown', api.TimeGranularity.WEEKLY, 28, 28, [('Test', 28)],
       ['Test start']),
  )
  def test_phase_bands_and_milestones(
      self,
      granularity: api.TimeGranularity,
      duration_days: int,
      observed_days: int,
      expected_spans: list[tuple[str, int]],
      expected_milestones: list[str],
  ):
    design = report_test_utils.make_design(
        self.geos,
        {'cell_1': self.geos[:2]},
        time_granularity=granularity,
        experiment_duration=datetime.timedelta(days=duration_days),
    )
    result = report_test_utils.make_analysis_result(
        design, observed_days=observed_days
    )
    window = report_data.analysis_window(result)
    spec = _require_spec(
        analysis_charts.pointwise_chart(result.results['cell_1'], window)
    )
    self.assertEqual(_phase_spans(spec), expected_spans)
    self.assertEqual(_milestone_labels(spec), expected_milestones)

  def test_weekly_gap_tooltip_and_spend_y_axis_title(self):
    weekly_design = report_test_utils.make_design(
        self.geos,
        {'cell_1': self.geos[:2]},
        time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=3),
    )
    weekly_result, weekly_data = report_test_utils.make_analysis_inputs(
        weekly_design
    )
    weekly_window = report_data.analysis_window(weekly_result)
    pw_spec = _require_spec(
        analysis_charts.pointwise_chart(
            weekly_result.results['cell_1'], weekly_window
        )
    )
    tooltips = _find_layer(pw_spec, 'line')['encoding']['tooltip']
    self.assertEqual(
        [t['title'] for t in tooltips if 'title' in t], ['Week', 'Weekly gap']
    )
    # Weekly hovers name the whole week: the last one starts on Apr 13.
    cf_spec = _require_spec(
        analysis_charts.observed_counterfactual_chart(
            weekly_result.results['cell_1'], weekly_window
        )
    )
    for spec in (pw_spec, cf_spec):
      last_tip = self._hover_tips(spec)[-1]
      self.assertNotIn('Date', last_tip)
      self.assertEqual(last_tip['Week'], 'Apr 13 – Apr 19, 2020')
    spend = report_data.spend_by_group(weekly_result, weekly_data, 'cell_1')
    spend_spec = _require_spec(
        analysis_charts.spend_pacing_chart(spend, weekly_window, 'Treatment')
    )
    self.assertEqual(
        _find_layer(spend_spec, 'line')['encoding']['y']['title'],
        'Weekly spend (pretest = 100)',
    )

  def test_spend_pacing_chart_multicell_labels_and_lookback(self):
    multi_design = report_test_utils.make_multicell_design(self.geos)
    multi_result, multi_data = report_test_utils.make_analysis_inputs(
        multi_design
    )
    window = report_data.analysis_window(multi_result)
    spend = report_data.spend_by_group(multi_result, multi_data, 'cell_1')
    spec = _require_spec(
        analysis_charts.spend_pacing_chart(
            spend, window, 'Treatment 1', planned_change=-1.0
        )
    )
    line_layer = _find_layer(spec, 'line')
    self.assertEqual(
        line_layer['encoding']['color']['scale'],
        {
            'domain': ['Treatment 1', 'Control'],
            'range': [charts.treatment_color(0), charts.CONTROL_COLOR],
        },
    )
    # Trims spend display to 28-day pretest lookback + 30 test days = 58 dates.
    spend_rows = _data_values(spec, line_layer)
    self.assertLen({row['date'] for row in spend_rows}, 58)
    # Go-dark treatment index drops to 0 during the test; control stays at 100.
    test_rows = [row for row in spend_rows if row['date'] >= '2020-03-31']
    treat_indices = [
        row['index'] for row in test_rows if row['group'] == 'Treatment 1'
    ]
    ctrl_indices = [
        row['index'] for row in test_rows if row['group'] == 'Control'
    ]
    self.assertTrue(all(v == 0.0 for v in treat_indices))
    self.assertTrue(all(abs(v - 100.0) < 1e-6 for v in ctrl_indices))

  @parameterized.named_parameters(
      ('full_go_dark', -1.0, 0.0, 'Planned treatment level (0)'),
      ('heavy_up_plus_100pct', 1.0, 200.0, 'Planned treatment level (200)'),
      ('partial_go_dark_minus_50pct', -0.5, 50.0,
       'Planned treatment level (50)'),
  )
  def test_spend_pacing_planned_level(
      self,
      planned_change: float,
      expected_level: float,
      expected_label: str,
  ):
    spend = report_data.spend_by_group(self.result, self.data, 'cell_1')
    spec = _require_spec(
        analysis_charts.spend_pacing_chart(
            spend, self.window, 'Treatment', planned_change=planned_change
        )
    )
    planned_rule = _find_layer(spec, 'rule', has_encoding='y')
    self.assertEqual(
        _data_values(spec, planned_rule),
        [{'y': expected_level, 'label': expected_label}],
    )

  def test_spend_pacing_without_plan(self):
    spend = report_data.spend_by_group(self.result, self.data, 'cell_1')
    spec = _require_spec(
        analysis_charts.spend_pacing_chart(spend, self.window, 'Treatment')
    )
    self.assertEmpty(_layers(spec, 'rule', has_encoding='y'))
    self.assertNotIn('Planned treatment level', json.dumps(spec))

  def test_spend_pacing_returns_none(self):
    empty_spend = pd.DataFrame(columns=['date', 'group', 'spend', 'index'])
    self.assertIsNone(
        analysis_charts.spend_pacing_chart(
            empty_spend, self.window, 'Treatment'
        )
    )
    nan_spend = report_data.spend_by_group(self.result, self.data, 'cell_1')
    nan_spend['index'] = float('nan')
    self.assertIsNone(
        analysis_charts.spend_pacing_chart(nan_spend, self.window, 'Treatment')
    )
    treat_zero_data = self.data.copy()
    treat_zero_data.loc[
        (treat_zero_data[api.LOCATION].isin(self.geos[:2]))
        & (treat_zero_data[api.DATE] < self.window.start),
        api.SPEND,
    ] = 0.0
    zero_treat_spend = report_data.spend_by_group(
        self.result, treat_zero_data, 'cell_1'
    )
    self.assertIsNone(
        analysis_charts.spend_pacing_chart(
            zero_treat_spend, self.window, 'Treatment'
        )
    )

  def test_spend_pacing_drops_zero_pretest_control_from_legend(self):
    partial_data = self.data.copy()
    partial_data.loc[
        (partial_data[api.LOCATION].isin(self.design.control_geos))
        & (partial_data[api.DATE] < self.window.start),
        api.SPEND,
    ] = 0.0
    partial = report_data.spend_by_group(self.result, partial_data, 'cell_1')
    spec = _require_spec(
        analysis_charts.spend_pacing_chart(partial, self.window, 'Treatment')
    )
    line_layer = _find_layer(spec, 'line')
    self.assertEqual(
        line_layer['encoding']['color']['scale'],
        {'domain': ['Treatment'], 'range': [charts.treatment_color(0)]},
    )
    spend_rows = _data_values(spec, line_layer)
    self.assertTrue(all(row['group'] == 'Treatment' for row in spend_rows))
    self.assertTrue(all(np.isfinite(row['index']) for row in spend_rows))

  def test_spend_pacing_long_washout_anchors_pretest_lookback(self):
    gap_window = report_data.AnalysisWindow(
        start=pd.Timestamp('2020-05-01'),
        end=pd.Timestamp('2020-05-30'),
        planned_days=30,
    )
    pre_dates = pd.date_range('2020-01-01', '2020-03-31')
    test_dates = pd.date_range('2020-05-01', '2020-05-30')
    gap_rows = []
    for dt in list(pre_dates) + list(test_dates):
      is_pre = dt < pd.Timestamp('2020-05-01')
      gap_rows.append({
          'date': dt,
          'group': 'Treatment',
          'spend': 100.0 if is_pre else 200.0,
          'index': 100.0 if is_pre else 200.0,
      })
      gap_rows.append({
          'date': dt,
          'group': 'Control',
          'spend': 100.0,
          'index': 100.0,
      })
    spec = _require_spec(
        analysis_charts.spend_pacing_chart(
            pd.DataFrame(gap_rows), gap_window, 'Treatment'
        )
    )
    gap_rows_plotted = _data_values(spec, _find_layer(spec, 'line'))
    pre_plotted = [r for r in gap_rows_plotted if r['date'] < '2020-05-01']
    self.assertNotEmpty(pre_plotted)
    self.assertEqual(min(r['date'] for r in pre_plotted), '2020-03-03T00:00:00')

  def test_milestone_pills_stagger_on_compressed_horizon(self):
    standard_spec = _require_spec(
        analysis_charts.observed_counterfactual_chart(
            self.metrics, self.window
        )
    )
    std_ys, std_labels = _pill_y_levels(standard_spec)
    self.assertLen(std_ys, 1)
    self.assertEqual(std_labels, {'Test start', 'Cooldown'})

    pre_dates = pd.date_range('2019-01-01', periods=365)
    test_start = pre_dates[-1] + pd.Timedelta(days=1)
    test_dates = pd.date_range(test_start, periods=21)
    all_dates = pre_dates.append(test_dates)
    compressed_cf = pd.DataFrame(
        {
            'observed': np.full(len(all_dates), 1_000.0),
            'counterfactual': np.full(len(all_dates), 980.0),
            'lower_bound': np.nan,
            'upper_bound': np.nan,
        },
        index=all_dates,
    )
    compressed_window = report_data.AnalysisWindow(
        start=test_start, end=test_dates[-1], planned_days=14
    )
    compressed_spec = _require_spec(
        analysis_charts.observed_counterfactual_chart(
            dataclasses.replace(
                self.metrics, counterfactual_conversions=compressed_cf
            ),
            compressed_window,
        )
    )
    comp_ys, comp_labels = _pill_y_levels(compressed_spec)
    self.assertLen(comp_ys, 2)
    self.assertEqual(comp_labels, {'Test start', 'Cooldown'})

  def test_charts_return_none_when_all_rows_fall_after_window_end(self):
    early_window = report_data.AnalysisWindow(
        start=pd.Timestamp('2019-01-01'),
        end=pd.Timestamp('2019-01-30'),
        planned_days=30,
    )
    self.assertIsNone(
        analysis_charts.observed_counterfactual_chart(
            self.metrics, early_window
        )
    )
    self.assertIsNone(
        analysis_charts.pointwise_chart(self.metrics, early_window)
    )
    self.assertIsNone(
        analysis_charts.cumulative_lift_chart(self.metrics, early_window)
    )

  def test_cumulative_lift_with_cooldown(self):
    positive = report_test_utils.make_analysis_result(
        self.design, observed_days=37, lift=3_700.0
    )
    spec = _require_spec(
        analysis_charts.cumulative_lift_chart(
            positive.results['cell_1'], report_data.analysis_window(positive)
        )
    )
    self.assertEqual(_phase_spans(spec), [('Cooldown', 7)])
    self.assertEqual(_milestone_labels(spec), ['Cooldown'])
    line_layer = _find_layer(spec, 'line')
    line_rows = _data_values(spec, line_layer)
    self.assertLen(line_rows, 37)
    self.assertEqual(line_rows[0]['date'], '2020-03-31T00:00:00')
    self.assertEqual(
        line_layer['encoding']['y']['title'],
        'Cumulative incremental conversions',
    )
    self.assertEqual(line_layer['mark']['color'], charts.PURPLE)
    self.assertEqual(line_layer['mark']['point'], 'transparent')
    self.assertEqual(
        [t['title'] for t in line_layer['encoding']['tooltip'] if 'title' in t],
        ['Date', 'Cumulative conversions'],
    )
    self.assertEmpty(_layers(spec, 'rule', has_encoding='y'))

  def test_cumulative_lift_weekly_cooldown(self):
    design = report_test_utils.make_design(
        self.geos,
        {'cell_1': self.geos[:2]},
        time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(days=28),
    )
    result = report_test_utils.make_analysis_result(design, observed_days=42)
    spec = _require_spec(
        analysis_charts.cumulative_lift_chart(
            result.results['cell_1'], report_data.analysis_window(result)
        )
    )
    self.assertEqual(_phase_spans(spec), [('Cooldown', 14)])
    self.assertEqual(_milestone_labels(spec), ['Cooldown'])
    # Weekly ticks sit on the data's own week starts.
    line_layer = _find_layer(spec, 'line')
    first = pd.Timestamp(_data_values(spec, line_layer)[0]['date'])
    axis = line_layer['encoding']['x']['axis']
    self.assertNotIn('tickMinStep', axis)
    self.assertEqual(
        axis['values'][0],
        {'year': first.year, 'month': first.month, 'date': first.day},
    )

  def test_cumulative_lift_adds_zero_rule_when_negative(self):
    negative = report_test_utils.make_analysis_result(
        self.design, observed_days=30, lift=-2_000.0, half_width=400.0
    )
    neg_spec = _require_spec(
        analysis_charts.cumulative_lift_chart(
            negative.results['cell_1'], report_data.analysis_window(negative)
        )
    )
    neg_rule = _find_layer(neg_spec, 'rule', has_encoding='y')
    self.assertEqual(_data_values(neg_spec, neg_rule), [{'y': 0.0}])
    self.assertEqual(neg_rule['mark']['color'], charts.GREY_700)

    # Positive point estimates whose CI lower bound dips below zero also show 0.
    dip_spec = _require_spec(
        analysis_charts.cumulative_lift_chart(self.metrics, self.window)
    )
    dip_rule = _find_layer(dip_spec, 'rule', has_encoding='y')
    self.assertEqual(_data_values(dip_spec, dip_rule), [{'y': 0.0}])

  def test_cumulative_lift_value_mode_without_cooldown(self):
    no_cd = report_test_utils.make_analysis_result(
        self.design, observed_days=30
    )
    spec = _require_spec(
        analysis_charts.cumulative_lift_chart(
            no_cd.results['cell_1'],
            report_data.analysis_window(no_cd),
            response_is_value=True,
            currency_symbol='$',
        )
    )
    self.assertEmpty(_layers(spec, 'rect', has_encoding='x2'))
    self.assertEmpty(_layers(spec, 'rule', has_encoding='x'))
    line_layer = _find_layer(spec, 'line')
    self.assertEqual(
        line_layer['encoding']['y']['title'],
        'Cumulative incremental conversion value ($)',
    )
    self.assertEqual(
        [t['title'] for t in line_layer['encoding']['tooltip'] if 'title' in t],
        ['Date', 'Cumulative value'],
    )
    self.assertStartsWith(
        _data_values(spec, line_layer)[-1]['value_label'], '$'
    )

  def test_cumulative_lift_single_day_enables_point_marker(self):
    interim = report_test_utils.make_analysis_result(
        self.design, observed_days=1
    )
    spec = _require_spec(
        analysis_charts.cumulative_lift_chart(
            interim.results['cell_1'], report_data.analysis_window(interim)
        )
    )
    line_layer = _find_layer(spec, 'line')
    self.assertLen(_data_values(spec, line_layer), 1)
    self.assertEqual(line_layer['mark']['point'], {'color': charts.PURPLE})
    ci_whisker = _find_layer(spec, 'bar', has_encoding='y2')
    self.assertLen(_data_values(spec, ci_whisker), 1)
    self.assertEqual(ci_whisker['mark']['color'], charts.PURPLE)

  def test_cumulative_lift_sorts_and_trims_to_window(self):
    cum = self.metrics.cumulative_lift
    padded = pd.concat([
        cum.iloc[:3].set_axis(cum.index[:3] - pd.Timedelta(days=30)),
        cum,
        cum.iloc[:3].set_axis(cum.index[-3:] + pd.Timedelta(days=30)),
    ]).iloc[::-1]
    spec = _require_spec(
        analysis_charts.cumulative_lift_chart(
            dataclasses.replace(self.metrics, cumulative_lift=padded),
            self.window,
        )
    )
    dates = [
        row['date'] for row in _data_values(spec, _find_layer(spec, 'line'))
    ]
    self.assertLen(dates, 37)
    self.assertEqual(dates, sorted(dates))
    self.assertEqual(pd.Timestamp(dates[0]), self.window.start)
    self.assertEqual(pd.Timestamp(dates[-1]), self.window.end)

  def test_cumulative_lift_one_sided_infinite_bounds(self):
    cum = self.metrics.cumulative_lift.copy()
    cum['upper_bound'] = np.inf
    metrics = dataclasses.replace(self.metrics, cumulative_lift=cum)
    spec = _require_spec(
        analysis_charts.cumulative_lift_chart(metrics, self.window)
    )
    band_rows = _data_values(spec, _find_layer(spec, 'area'))
    self.assertLen(band_rows, 37)
    self.assertTrue(all(row['upper_label'] == '∞' for row in band_rows))

    # Negative one-sided lift (upper_bound=+inf) must visibly cross y = 0.
    neg = report_test_utils.make_analysis_result(
        self.design, observed_days=30, lift=-2_000.0, half_width=400.0
    )
    neg_metrics = neg.results['cell_1']
    neg_cum = neg_metrics.cumulative_lift.copy()
    neg_cum['upper_bound'] = np.inf
    neg_spec = _require_spec(
        analysis_charts.cumulative_lift_chart(
            dataclasses.replace(neg_metrics, cumulative_lift=neg_cum),
            report_data.analysis_window(neg),
        )
    )
    neg_band = _data_values(neg_spec, _find_layer(neg_spec, 'area'))
    self.assertTrue(all(row['upper_bound'] > 0.0 for row in neg_band))

  def test_cumulative_lift_without_ci_still_plots_line(self):
    cum = self.metrics.cumulative_lift.copy()
    cum[['lower_bound', 'upper_bound']] = np.nan
    spec = _require_spec(
        analysis_charts.cumulative_lift_chart(
            dataclasses.replace(self.metrics, cumulative_lift=cum), self.window
        )
    )
    self.assertLen(_data_values(spec, _find_layer(spec, 'line')), 37)
    self.assertEmpty(_data_values(spec, _find_layer(spec, 'area')))

  @parameterized.named_parameters(
      ('empty', slice(0, 0), None),
      ('all_nan', slice(None), np.nan),
      ('trailing_nan', slice(-1, None), np.nan),
      ('trailing_inf', slice(-1, None), np.inf),
  )
  def test_cumulative_lift_returns_none(self, rows: slice, fill: float | None):
    cum = self.metrics.cumulative_lift.copy()
    if fill is None:
      cum = cum.iloc[rows]
    else:
      cum.iloc[rows, cum.columns.get_loc('lift')] = fill
    self.assertIsNone(
        analysis_charts.cumulative_lift_chart(
            dataclasses.replace(self.metrics, cumulative_lift=cum), self.window
        )
    )

  def test_cumulative_icpd_with_target_and_cooldown(self):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=37, lift=3_700.0, icpd=2.773
    )
    spec = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            result.results['cell_1'],
            report_data.analysis_window(result),
            target_cpic=1.0,
            currency_symbol='$',
        )
    )
    self.assertEqual(_phase_spans(spec), [('Cooldown', 7)])
    self.assertEqual(_milestone_labels(spec), ['Cooldown'])
    line_layer = _find_layer(spec, 'line')
    self.assertLen(_data_values(spec, line_layer), 37)
    self.assertEqual(line_layer['mark']['point'], 'transparent')
    self.assertEqual(
        line_layer['encoding']['y']['title'],
        'Incremental conversions per $1',
    )
    self.assertEqual(
        [t['title'] for t in line_layer['encoding']['tooltip'] if 'title' in t],
        ['Date', 'Cumulative iCPD'],
    )
    target_rule = _find_layer(spec, 'rule', has_encoding='y')
    self.assertEqual(
        _data_values(spec, target_rule),
        [{'y': 1.0, 'label': 'Target CpIC $1.00 = 1.000 per $1'}],
    )
    target_texts = [
        layer
        for layer in _layers(spec, 'text', has_encoding='y')
        if 'value' not in layer['encoding']['y']
    ]
    self.assertLen(target_texts, 1)
    self.assertEqual(target_texts[0]['mark']['align'], 'left')
    self.assertEqual(target_texts[0]['mark']['baseline'], 'bottom')
    self.assertEqual(target_texts[0]['mark']['dy'], -3)
    self.assertEqual(target_texts[0]['encoding']['x'], {'value': 4})

  def test_cumulative_icpd_target_label_matches_takeaway_precision(self):
    # 0.0012 vs. 1/700 would both print 0.001, so both gain a digit.
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=30, icpd=0.0012
    )
    spec = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            result.results['cell_1'],
            report_data.analysis_window(result),
            target_cpic=700.0,
            currency_symbol='$',
        )
    )
    target_rule = _layers(spec, 'rule', has_encoding='y')[-1]
    self.assertEqual(
        _data_values(spec, target_rule)[0]['label'],
        'Target CpIC $700.00 = 0.0014 per $1',
    )

  def test_cumulative_icpd_flips_target_label_below_when_near_top(self):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=30, lift=3_000.0, icpd=2.0
    )
    spec = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            result.results['cell_1'],
            report_data.analysis_window(result),
            target_cpic=cast(float, np.float32(0.25)),
            currency_symbol='$',
        )
    )
    target_texts = [
        layer
        for layer in _layers(spec, 'text', has_encoding='y')
        if 'value' not in layer['encoding']['y']
    ]
    self.assertLen(target_texts, 1)
    self.assertEqual(target_texts[0]['mark']['baseline'], 'top')
    self.assertEqual(target_texts[0]['mark']['dy'], 4)

  def test_cumulative_icpd_value_mode_and_no_currency(self):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=30, lift=3_000.0, icpd=4.5
    )
    window = report_data.analysis_window(result)
    metrics = result.results['cell_1']

    no_target = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            metrics, window, response_is_value=True, currency_symbol='$'
        )
    )
    self.assertEmpty(_layers(no_target, 'rule', has_encoding='y'))
    self.assertEmpty(_layers(no_target, 'rect', has_encoding='x2'))
    no_target_line = _find_layer(no_target, 'line')
    self.assertEqual(
        no_target_line['encoding']['y']['title'],
        'Incremental conversion value per $1',
    )
    self.assertEqual(
        [
            t['title']
            for t in no_target_line['encoding']['tooltip']
            if 'title' in t
        ],
        ['Date', 'Cumulative iCPD'],
    )

    with_target = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            metrics,
            window,
            target_cpic=0.25,
            response_is_value=True,
            currency_symbol='$',
        )
    )
    self.assertEqual(
        _data_values(
            with_target, _find_layer(with_target, 'rule', has_encoding='y')
        ),
        [{'y': 4.0, 'label': 'Target CpIC 0.25 = 4.00 per $1'}],
    )

    no_currency = _require_spec(
        analysis_charts.cumulative_icpd_chart(metrics, window)
    )
    self.assertEqual(
        _find_layer(no_currency, 'line')['encoding']['y']['title'],
        'Incremental conversions per unit spend',
    )

  def test_cumulative_icpd_drops_non_finite_rows_and_clamps_one_sided_inf(self):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=37, icpd=2.0
    )
    window = report_data.analysis_window(result)
    metrics = result.results['cell_1']
    assert metrics.cumulative_icpd is not None
    icpd_df = metrics.cumulative_icpd.copy()
    icpd_df.iloc[:3] = np.nan  # Zero ramp-up spend.
    icpd_df.iloc[10, icpd_df.columns.get_loc('icpd')] = np.inf
    icpd_df.iloc[3:, icpd_df.columns.get_loc('lower_bound')] = -np.inf
    spec = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            dataclasses.replace(metrics, cumulative_icpd=icpd_df), window
        )
    )
    self.assertLen(_data_values(spec, _find_layer(spec, 'line')), 33)
    band_rows = _data_values(spec, _find_layer(spec, 'area'))
    self.assertLen(band_rows, 33)
    self.assertTrue(all(row['lower_label'] == '−∞' for row in band_rows))
    self.assertTrue(all(row['lower_bound'] < 0.0 for row in band_rows))
    zero_rule = _find_layer(spec, 'rule', has_encoding='y')
    self.assertEqual(_data_values(spec, zero_rule), [{'y': 0.0}])
    self.assertEqual(zero_rule['mark']['color'], charts.GREY_700)

    # One-sided upper_bound=+inf must extend past a target line above the data.
    pos_inf_df = metrics.cumulative_icpd.copy()
    pos_inf_df['upper_bound'] = np.inf
    target_spec = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            dataclasses.replace(metrics, cumulative_icpd=pos_inf_df),
            window,
            target_cpic=0.25,
            currency_symbol='$',
        )
    )
    target_band = _data_values(target_spec, _find_layer(target_spec, 'area'))
    self.assertTrue(all(row['upper_bound'] > 4.0 for row in target_band))

  def test_cumulative_icpd_dims_zero_rule_next_to_target(self):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=30, icpd=-0.5
    )
    spec = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            result.results['cell_1'],
            report_data.analysis_window(result),
            target_cpic=1.0,
            currency_symbol='$',
        )
    )
    y_rules = _layers(spec, 'rule', has_encoding='y')
    self.assertLen(y_rules, 2)
    self.assertEqual(_data_values(spec, y_rules[0]), [{'y': 0.0}])
    self.assertEqual(y_rules[0]['mark']['color'], charts.GREY_500)
    self.assertEqual(_data_values(spec, y_rules[1])[0]['y'], 1.0)
    self.assertEqual(y_rules[1]['mark']['color'], charts.GREY_700)

  def test_cumulative_icpd_single_day_and_small_target_precision(self):
    interim = report_test_utils.make_analysis_result(
        self.design, observed_days=1, icpd=0.0004
    )
    window = report_data.analysis_window(interim)
    spec = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            interim.results['cell_1'],
            window,
            target_cpic=2_000.0,
            currency_symbol='$',
        )
    )
    line_layer = _find_layer(spec, 'line')
    self.assertEqual(line_layer['mark']['point'], {'color': charts.PURPLE})
    self.assertRegex(
        _data_values(spec, line_layer)[0]['value_label'], r'^0\.\d{4}$'
    )
    self.assertEqual(
        _data_values(spec, _find_layer(spec, 'rule', has_encoding='y')),
        [{'y': 0.0005, 'label': 'Target CpIC $2,000.00 = 0.0005 per $1'}],
    )
    self.assertLen(_layers(spec, 'bar', has_encoding='y2'), 1)

    no_target_spec = _require_spec(
        analysis_charts.cumulative_icpd_chart(
            interim.results['cell_1'], window, currency_symbol='$'
        )
    )
    no_target_line = _find_layer(no_target_spec, 'line')
    self.assertRegex(
        _data_values(no_target_spec, no_target_line)[0]['value_label'],
        r'^0\.\d{4}$',
    )

  @parameterized.named_parameters(
      ('empty', slice(0, 0), None),
      ('all_nan', slice(None), np.nan),
      ('all_inf', slice(None), np.inf),
      ('trailing_nan', slice(-1, None), np.nan),
      ('trailing_neg_inf', slice(-1, None), -np.inf),
  )
  def test_cumulative_icpd_returns_none(self, rows: slice, fill: float | None):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=30, icpd=2.0
    )
    metrics = result.results['cell_1']
    assert metrics.cumulative_icpd is not None
    icpd_df = metrics.cumulative_icpd.copy()
    if fill is None:
      icpd_df = icpd_df.iloc[rows]
    else:
      icpd_df.iloc[rows, icpd_df.columns.get_loc('icpd')] = fill
    self.assertIsNone(
        analysis_charts.cumulative_icpd_chart(
            dataclasses.replace(metrics, cumulative_icpd=icpd_df),
            report_data.analysis_window(result),
            target_cpic=1.0,
        )
    )

  def test_cumulative_icpd_returns_none_when_missing_or_out_of_window(self):
    self.assertIsNone(
        analysis_charts.cumulative_icpd_chart(self.metrics, self.window)
    )
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=30, icpd=2.0
    )
    early_window = report_data.AnalysisWindow(
        start=pd.Timestamp('2019-01-01'),
        end=pd.Timestamp('2019-01-30'),
        planned_days=30,
    )
    self.assertIsNone(
        analysis_charts.cumulative_icpd_chart(
            result.results['cell_1'], early_window
        )
    )

  @parameterized.named_parameters(
      ('zero', 0.0),
      ('negative', -1.0),
      ('nan', float('nan')),
      ('inf', float('inf')),
      ('subnormal', 1e-310),
      ('bool', True),
      ('np_bool', np.bool_(True)),
  )
  def test_cumulative_icpd_invalid_target_cpic_raises(self, bad_target: Any):
    with self.assertRaisesRegex(ValueError, 'target_cpic'):
      analysis_charts.cumulative_icpd_chart(
          self.metrics, self.window, target_cpic=bad_target
      )


class EffectTotalsChartTest(absltest.TestCase):

  def _result(self, types=None, lift=None):
    geos = report_test_utils.locations(8)
    design = report_test_utils.make_design(
        geos, {'cell_1': geos[:2]}, types, target_budget=None
    )
    result = report_test_utils.make_analysis_result(design)
    if lift is None:
      return result
    return dataclasses.replace(result, results={
        cell: dataclasses.replace(metrics, lift=lift)
        for cell, metrics in result.results.items()
    })

  def _spec(self, result=None, **kwargs):
    return _require_spec(analysis_charts.effect_totals_chart(
        result or self._result(), 'cell_1', **kwargs
    ))

  def _rows(self, spec, panel, layer=0):
    """Data rows of one layer of the left (0) or right (1) panel."""
    node = spec['hconcat'][panel]
    if 'data' in node['layer'][layer]:
      node = node['layer'][layer]
    return _data_values(spec, node)

  def test_effect_totals(self):
    spec = self._spec()
    left, right = spec['hconcat']
    self.assertEqual(left['layer'][0]['mark']['type'], 'bar')
    self.assertEqual(
        (left['title']['text'], right['title']['text']),
        ('Counterfactual vs. observed',
         'Incremental = observed − counterfactual'),
    )
    self.assertEqual(right['title']['anchor'], 'start')
    # Axis titles keep the shared chart weight.
    for panel in (left, right):
      self.assertNotIn(
          'titleFontWeight', panel['layer'][0]['encoding']['x']['axis']
      )

  def test_go_dark_effect_is_counterfactual_minus_observed(self):
    spec = self._spec(self._result({'cell_1': api.ExperimentType.GO_DARK}))
    self.assertEqual(
        spec['hconcat'][1]['title']['text'],
        'Incremental = counterfactual − observed',
    )

  def test_windowed_totals_and_panel_sizes(self):
    result = self._result()
    spec = self._spec(result)
    window = report_data.analysis_window(result)
    totals = report_data.window_totals(result.results['cell_1'], window)
    assert totals is not None
    self.assertEqual(
        [(r['row'], r['total'], r['total_label'])
         for r in self._rows(spec, 0)],
        [('Counterfactual', totals.counterfactual,
          report_text.short_money(totals.counterfactual)),
         ('Observed', totals.observed,
          report_text.short_money(totals.observed))],
    )
    self.assertEqual(
        spec['hconcat'][0]['layer'][0]['encoding']['x']['title'],
        f'Conversions in treatment geos, {window.observed_days} days',
    )
    lift = result.results['cell_1'].lift
    (row,) = self._rows(spec, 1)
    self.assertEqual(
        (row['row'], row['point'], row['lower'], row['upper'],
         row['lower_cap'], row['upper_cap'], row['label_x']),
        ('Incremental', lift.point_estimate, lift.lower_bound,
         lift.upper_bound, lift.lower_bound, lift.upper_bound,
         lift.upper_bound),
    )
    left, right = spec['hconcat']
    self.assertEqual((left['height'], right['height']), (52, 52))
    self.assertEqual(
        (left['width'], right['width']),
        (charts.DEFAULT_WIDTH // 2, charts.DEFAULT_WIDTH // 2),
    )

  def test_weekly_axis_title(self):
    geos = report_test_utils.locations(8)
    design = report_test_utils.make_design(
        geos, {'cell_1': geos[:2]}, target_budget=None,
        time_granularity=api.TimeGranularity.WEEKLY,
    )
    result, _ = report_test_utils.make_analysis_inputs(design)
    window = report_data.analysis_window(result)
    spec = self._spec(result)
    self.assertEqual(
        spec['hconcat'][0]['layer'][0]['encoding']['x']['title'],
        'Conversions in treatment geos,'
        f' {report_text.duration_label(window.observed_days, True)}',
    )

  def test_tooltip_on_every_layer(self):
    spec = self._spec()
    # Bar, whisker, both caps and label (not the zero rule).
    for layer in spec['hconcat'][1]['layer'][:5]:
      self.assertEqual(
          [t['field'] for t in layer['encoding']['tooltip']],
          ['point_tip', 'lower_tip', 'upper_tip'],
      )

  def test_one_sided_bounds_are_clamped_without_cap(self):
    spec = self._spec(self._result(
        lift=api.Estimate(1_000, 600, math.inf, 1.0, 0.01)
    ))
    (row,) = self._rows(spec, 1)
    self.assertTrue(math.isfinite(row['upper']))
    self.assertGreater(row['upper'], 1_000)
    # The unbounded side keeps its whisker but gets no end cap.
    self.assertEqual((row['lower_cap'], row['upper_cap']), (600, None))
    self.assertEqual((row['lower_tip'], row['upper_tip']), ('600', '∞'))
    self.assertEqual(row['label_x'], 1_000)  # The finite point estimate.
    with self.assertRaises(ValueError):
      analysis_charts.effect_totals_chart(self._result(), 'cell_9')

  def test_unbounded_both_sides_pads_one_unit(self):
    (row,) = self._rows(self._spec(self._result(
        lift=api.Estimate(0.0, -math.inf, math.inf, 1.0, 0.5)
    )), 1)
    self.assertEqual(
        (row['lower'], row['upper'], row['lower_cap'], row['upper_cap']),
        (-1.0, 1.0, None, None),
    )

  def test_invalid_ci_drops_whisker_and_caps(self):
    for lower, upper in (
        (math.nan, 1_400.0),
        (600.0, math.nan),
        (math.inf, math.inf),
        (-math.inf, -math.inf),
        (1_400.0, 600.0),
    ):
      with self.subTest(lower=lower, upper=upper):
        (row,) = self._rows(self._spec(self._result(
            lift=api.Estimate(1_000, lower, upper, 1.0, 0.01)
        )), 1)
        self.assertEqual(
            (row['lower'], row['upper'], row['lower_cap'], row['upper_cap']),
            (None, None, None, None),
        )
        # The label stays at the point, not at an undrawn bound.
        self.assertEqual(row['label_x'], 1_000)
        self.assertEqual(
            (row['lower_tip'], row['upper_tip']),
            (report_text.format_money(lower, ''),
             report_text.format_money(upper, '')),
        )

  def test_totals_tooltip_on_bars_and_labels(self):
    spec = self._spec()
    # Bars and their labels.
    for layer in spec['hconcat'][0]['layer']:
      self.assertEqual(
          [t['field'] for t in layer['encoding']['tooltip']],
          ['row', 'total_tip'],
      )
    self.assertNotIn('series', self._rows(spec, 0)[0])

  def test_cell_missing_from_design(self):
    result = self._result()
    metrics = result.results['cell_1']
    extra = dataclasses.replace(
        result, results={**result.results, 'cell_9': metrics}
    )
    with self.assertRaises(ValueError):
      analysis_charts.effect_totals_chart(extra, 'cell_9')

  def test_count_labels_use_report_text(self):
    spec = self._spec(self._result(
        lift=api.Estimate(2.5e9, 1e9, 4e9, 1.0, 0.01)
    ))
    (row,) = self._rows(spec, 1)
    self.assertEqual((row['point_label'], row['point_tip']),
                     ('2.5B', '2,500,000,000'))
    self.assertNotIn('calculate', json.dumps(spec))

  def test_value_mode(self):
    spec = self._spec(response_is_value=True, currency_symbol='$')
    left, right = spec['hconcat']
    self.assertStartsWith(
        left['layer'][0]['encoding']['x']['title'],
        'Conversion value in treatment geos',
    )
    self.assertEqual(
        right['layer'][0]['encoding']['x']['title'],
        'Incremental conversion value (90% CI)',
    )
    total = self._rows(spec, 0)[0]
    self.assertStartsWith(total['total_label'], '$')
    self.assertStartsWith(total['total_tip'], '$')
    (effect,) = self._rows(spec, 1)
    self.assertEqual(
        (effect['point_label'], effect['point_tip'], effect['lower_tip'],
         effect['upper_tip']),
        ('$1.0k', '$1,000', '$600', '$1,400'),
    )
    # The currency symbol only applies in value mode.
    (count,) = self._rows(self._spec(currency_symbol='$'), 1)
    self.assertEqual(count['point_label'], '1.0k')

  def test_negative_euro_values(self):
    spec = self._spec(
        self._result(lift=api.Estimate(-1_500, -2_000, -1_000, 1.0, 0.01)),
        response_is_value=True, currency_symbol='€',
    )
    (effect,) = self._rows(spec, 1)
    self.assertEqual(
        (effect['point_label'], effect['point_tip'], effect['lower_tip']),
        ('−€1.5k', '−€1,500', '−€2,000'),
    )

  def test_missing_and_outside_values(self):
    nan, inf = math.nan, math.inf
    # A NaN bound: 'n/a' tooltip, no NaN in the JSON and no whisker.
    spec = self._spec(self._result(
        lift=api.Estimate(1_000, nan, 1_400, 1.0, 0.01)
    ))
    self.assertNotIn('NaN', json.dumps(spec))
    (row,) = self._rows(spec, 1)
    self.assertEqual(
        (row['lower'], row['lower_cap'], row['lower_tip'], row['upper']),
        (None, None, 'n/a', None),
    )
    # The point above its (finite) interval: the label sits at the point.
    (row,) = self._rows(self._spec(self._result(
        lift=api.Estimate(3_000, 100, 1_700, 1.0, 0.01)
    )), 1)
    self.assertEqual((row['point'], row['label_x']), (3_000, 3_000))
    # An infinite point: no bar, a '∞' label at zero.
    (row,) = self._rows(self._spec(self._result(
        lift=api.Estimate(inf, 600, inf, 1.0, 0.01)
    )), 1)
    self.assertEqual(
        (row['point'], row['label_x'], row['point_label'], row['point_tip']),
        (None, 0.0, '∞', '∞'),
    )

  def test_no_window_totals(self):
    result = self._result()
    empty = dataclasses.replace(result, results={
        cell: dataclasses.replace(
            metrics, counterfactual_conversions=(
                metrics.counterfactual_conversions.iloc[:0]
            )
        )
        for cell, metrics in result.results.items()
    })
    self.assertIsNone(analysis_charts.effect_totals_chart(empty, 'cell_1'))

  def test_density_chart(self):
    estimate = api.Estimate(2.77, 1.02, 3.05, 0.6, 0.01)
    spec = _require_spec(
        analysis_charts.density_chart(
            estimate, level=0.9, x_title='iCPD', value_format=',.3f',
            target=1.0,
        )
    )
    # CI area, curve, point, zero and target rules.
    self.assertLen(spec['layer'], 5)
    self.assertIsNone(
        analysis_charts.density_chart(
            api.Estimate(1.0, 1.0, 1.0, 0.0, 0.5),
            level=0.9, x_title='x', value_format=',.0f',
        )
    )

  def _density_rows(self, chart):
    spec = _require_spec(chart)
    return spec, _data_values(spec, spec['layer'][1])

  def test_density_handles_flipped_bounds(self):
    estimate = api.Estimate(0.5, 0.7, 0.3, 0.0, 0.01)
    chart = analysis_charts.density_chart(
        estimate, level=0.9, x_title='iCPD', value_format=',.2f'
    )
    _, values = self._density_rows(chart)
    shaded = [v['x'] for v in values if v['in_ci']]
    self.assertEqual((min(shaded), max(shaded)), (0.3, 0.7))

  def test_split_normal_keeps_peak_and_bounds(self):
    # A skewed CI (as from signed placebo quantiles).
    estimate = api.Estimate(2.7729, 1.0203, 3.0498, 0.6, 0.01)
    chart = analysis_charts.density_chart(
        estimate, level=0.9, x_title='iCPD', value_format=',.3f'
    )
    assert chart is not None
    _, rows = self._density_rows(chart)
    peak = max(rows, key=lambda r: r['density'])
    self.assertAlmostEqual(peak['x'], estimate.point_estimate)
    shaded = [r['x'] for r in rows if r['in_ci']]
    # The shading ends exactly on the reported bounds.
    self.assertEqual((min(shaded), max(shaded)), (1.0203, 3.0498))

  def test_one_sided_ci_uses_one_sided_critical_value(self):
    # TestType.ONE_SIDED at 90%: lower = point - inv_cdf(0.9) · sd.
    sd = 0.2 / statistics.NormalDist().inv_cdf(0.9)
    estimate = api.Estimate(0.5, 0.3, math.inf, sd, 0.01)
    chart = analysis_charts.density_chart(
        estimate, level=0.9, x_title='x', value_format=',.2f'
    )
    assert chart is not None
    _, rows = self._density_rows(chart)
    points = sorted((r['x'], r['density'], r['in_ci']) for r in rows)
    peak = max(d for _, d, _ in points)
    self.assertAlmostEqual(peak, 1 / (sd * math.sqrt(2 * math.pi)))
    shaded = [(v, d) for v, d, inside in points if inside]
    coverage = sum(
        (v2 - v1) * (d1 + d2) / 2
        for (v1, d1), (v2, d2) in zip(shaded, shaded[1:])
    )
    self.assertAlmostEqual(coverage, 0.9, places=2)
    # Without a standard deviation, an unbounded side has no spread.
    self.assertIsNone(analysis_charts.density_chart(
        api.Estimate(0.5, 0.3, math.inf, 0.0, 0.01),
        level=0.9, x_title='x', value_format=',.2f',
    ))

  def test_bound_on_wrong_side_uses_standard_deviation(self):
    # OUTSIDE_CI: the point lies above its upper bound.
    chart = analysis_charts.density_chart(
        api.Estimate(3.0, 1.0, 2.9, 0.5, 0.01),
        level=0.9, x_title='x', value_format=',.2f',
    )
    assert chart is not None
    _, rows = self._density_rows(chart)
    # The right tail reaches 4 standard deviations (0.5), not 4 · 0.1 / z.
    self.assertAlmostEqual(max(r['x'] for r in rows), 5.0)


if __name__ == '__main__':
  absltest.main()
