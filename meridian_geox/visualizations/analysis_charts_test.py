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

"""Tests for GeoX analysis charts."""

import json
from typing import Any

from absl.testing import absltest
from meridian_geox import api
from meridian_geox.visualizations import analysis_charts
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils


def _spec(chart: Any) -> dict[str, Any]:
  return json.loads(charts.to_json(chart))


def _totals_spec(
    experiment_types: dict[str, api.ExperimentType] | None = None, **kwargs
) -> dict[str, Any]:
  """Effect totals chart spec of a 1-cell test with 2 of 8 treatment geos."""
  geos = report_test_utils.locations(8)
  design = report_test_utils.make_design(
      geos, {'cell_1': geos[:2]}, experiment_types, target_budget=None
  )
  return _spec(analysis_charts.effect_totals_chart(
      report_test_utils.make_analysis_result(design), {'cell_1': 'Treatment'},
      **kwargs,
  ))


class AnalysisChartsTest(absltest.TestCase):

  def test_effect_totals(self):
    spec = _totals_spec()
    self.assertLen(spec['hconcat'], 2)
    self.assertEqual(spec['hconcat'][0]['layer'][0]['mark']['type'], 'bar')
    self.assertEqual(
        spec['hconcat'][1]['title'], 'Incremental = observed − counterfactual'
    )

  def test_go_dark_effect_is_counterfactual_minus_observed(self):
    spec = _totals_spec({'cell_1': api.ExperimentType.GO_DARK}, cell='cell_1')
    self.assertEqual(
        spec['hconcat'][1]['title'], 'Incremental = counterfactual − observed'
    )

  def test_density_chart(self):
    estimate = api.Estimate(2.77, 1.02, 3.05, 0.6, 0.01)
    spec = _spec(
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

  def test_reciprocal_density_is_positive(self):
    chart = analysis_charts.density_chart(
        api.Estimate(2.77, 1.02, 3.05, 0.6, 0.01),
        level=0.9, x_title='iCPA', value_format=',.2f', reciprocal=True,
    )
    assert chart is not None
    spec = _spec(chart)
    data = spec['layer'][1]['data']
    values = data.get('values') or spec['datasets'][data['name']]
    self.assertTrue(all(v['x'] > 0 for v in values))
    # Point, CI area and curve; no zero rule for iCPA.
    self.assertLen(spec['layer'], 3)


  def _fixture(self):
    geos = report_test_utils.locations(8)
    design = report_test_utils.make_design(
        geos, {'cell_1': geos[:2]}, target_budget=None
    )
    result = report_test_utils.make_analysis_result(design)
    return (
        design, result, result.results['cell_1'],
        report_data.analysis_window(result),
    )

  def test_observed_counterfactual_and_gap(self):
    _, _, metrics, window = self._fixture()
    spec = _spec(analysis_charts.observed_counterfactual_chart(metrics, window))
    # Test + cooldown shading, CI band, lines and the test start marker.
    self.assertLen(spec['layer'], 5)
    self.assertIn('Test start', str(spec))
    phase_data = spec['layer'][0]['data']
    values = phase_data.get('values') or spec['datasets'][phase_data['name']]
    self.assertEqual([v['phase'] for v in values], ['Test', 'Cooldown'])
    self.assertLen(
        _spec(analysis_charts.pointwise_chart(metrics, window))['layer'], 6
    )

  def test_spend_pacing(self):
    design, result, _, window = self._fixture()
    data = report_test_utils.make_analysis_data(design)
    spend = report_data.daily_spend_by_group(result, data, 'cell_1')
    chart = analysis_charts.spend_pacing_chart(
        spend, window, ['Treatment'], planned_change=-1.0
    )
    assert chart is not None
    spec = _spec(chart)
    # Phases, spend lines, test start (rule + label), planned level (2).
    self.assertLen(spec['layer'], 6)
    self.assertIn('Planned treatment level (0)', str(spec))
    self.assertIn('pretest = 100', str(spec))


  def test_cumulative(self):
    design, _, metrics, window = self._fixture()
    self.assertLen(
        _spec(analysis_charts.cumulative_chart(metrics, window))['layer'], 4
    )
    icpd = analysis_charts.cumulative_icpd_chart(metrics, window)
    assert icpd is not None
    self.assertLen(_spec(icpd)['layer'], 4)
    no_spend = report_test_utils.make_analysis_result(design, icpd=None)
    self.assertIsNone(
        analysis_charts.cumulative_icpd_chart(
            no_spend.results['cell_1'], window
        )
    )


if __name__ == '__main__':
  absltest.main()
