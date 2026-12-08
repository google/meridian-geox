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
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import altair as alt
from meridian_geox import api
from meridian_geox.visualizations import analysis_charts
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
import numpy as np
import pandas as pd


def _reject_non_finite(token: str) -> Any:
  raise ValueError(f'Non-finite JSON constant in chart spec: {token!r}.')


def _spec(chart: alt.TopLevelMixin) -> dict[str, Any]:
  return json.loads(
      charts.to_json(chart), parse_constant=_reject_non_finite
  )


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


def _milestone_labels(spec: dict[str, Any]) -> list[str]:
  rule_layer = _find_layer(spec, 'rule', has_encoding='x')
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

  def _require_spec(self, chart: alt.TopLevelMixin | None) -> dict[str, Any]:
    self.assertIsNotNone(chart)
    assert chart is not None
    return _spec(chart)

  def test_observed_counterfactual_with_cooldown(self):
    spec = self._require_spec(
        analysis_charts.observed_counterfactual_chart(
            self.metrics, self.window, group_label='Treatment 1'
        )
    )
    self.assertEqual(
        _phase_spans(spec), [('Test', 30), ('Cooldown', 7)]
    )
    self.assertEqual(
        _data_values(spec, _find_layer(spec, 'rule', has_encoding='x')),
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

  def test_observed_counterfactual_without_cooldown_and_value_mode(self):
    no_cd = report_test_utils.make_analysis_result(
        self.design, observed_days=30
    )
    window = report_data.analysis_window(no_cd)
    spec = self._require_spec(
        analysis_charts.observed_counterfactual_chart(
            no_cd.results['cell_1'], window, response_is_value=True
        )
    )
    self.assertEqual(_phase_spans(spec), [('Test', 30)])
    self.assertEqual(_milestone_labels(spec), ['Test start'])
    self.assertEqual(
        _find_layer(spec, 'line')['encoding']['y']['title'],
        'Conversion value in treatment geos',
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
    cf_spec = self._require_spec(
        analysis_charts.observed_counterfactual_chart(metrics, self.window)
    )
    cf_band_rows = _data_values(cf_spec, _find_layer(cf_spec, 'area'))
    self.assertLen(cf_band_rows, 37)
    self.assertTrue(all(row['upper_bound'] > cf_high for row in cf_band_rows))
    self.assertTrue(all(row['upper_label'] == '∞' for row in cf_band_rows))

    pw_low = float(pw['difference'].min())
    pw_spec = self._require_spec(
        analysis_charts.pointwise_chart(metrics, self.window)
    )
    pw_band_rows = _data_values(pw_spec, _find_layer(pw_spec, 'area'))
    self.assertLen(pw_band_rows, 37)
    self.assertTrue(all(row['lower_bound'] < pw_low for row in pw_band_rows))
    self.assertTrue(all(row['lower_label'] == '-∞' for row in pw_band_rows))

  def test_two_sided_unbounded_ci_preserves_both_infinity_labels(self):
    pw_unbounded = self.metrics.pointwise_difference.copy()
    pw_unbounded.loc[pw_unbounded['lower_bound'].notna(), 'lower_bound'] = (
        -np.inf
    )
    pw_unbounded.loc[pw_unbounded['upper_bound'].notna(), 'upper_bound'] = (
        np.inf
    )
    spec = self._require_spec(
        analysis_charts.pointwise_chart(
            dataclasses.replace(
                self.metrics, pointwise_difference=pw_unbounded
            ),
            self.window,
        )
    )
    ub_rows = _data_values(spec, _find_layer(spec, 'area'))
    self.assertLen(ub_rows, 37)
    self.assertTrue(all(r['lower_label'] == '-∞' for r in ub_rows))
    self.assertTrue(all(r['upper_label'] == '∞' for r in ub_rows))

  @parameterized.named_parameters(
      ('holdback', api.ExperimentType.HOLDBACK, 'Observed − counterfactual'),
      ('go_dark', api.ExperimentType.GO_DARK, 'Counterfactual − observed'),
  )
  def test_pointwise_chart_axis_labels_and_layers(
      self, experiment_type: api.ExperimentType, expected_y_title: str
  ):
    spec = self._require_spec(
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
        ['Daily gap'],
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
    spec = self._require_spec(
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
    pw_spec = self._require_spec(
        analysis_charts.pointwise_chart(
            weekly_result.results['cell_1'], weekly_window
        )
    )
    tooltips = _find_layer(pw_spec, 'line')['encoding']['tooltip']
    self.assertEqual(
        [t['title'] for t in tooltips if 'title' in t], ['Weekly gap']
    )
    spend = report_data.spend_by_group(weekly_result, weekly_data, 'cell_1')
    spend_spec = self._require_spec(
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
    spec = self._require_spec(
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
    spec = self._require_spec(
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
    spec = self._require_spec(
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
    spec = self._require_spec(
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
    spec = self._require_spec(
        analysis_charts.spend_pacing_chart(
            pd.DataFrame(gap_rows), gap_window, 'Treatment'
        )
    )
    gap_rows_plotted = _data_values(spec, _find_layer(spec, 'line'))
    pre_plotted = [r for r in gap_rows_plotted if r['date'] < '2020-05-01']
    self.assertNotEmpty(pre_plotted)
    self.assertEqual(min(r['date'] for r in pre_plotted), '2020-03-03T00:00:00')

  def test_milestone_pills_stagger_on_compressed_horizon(self):
    standard_spec = self._require_spec(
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
    compressed_spec = self._require_spec(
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


if __name__ == '__main__':
  absltest.main()
