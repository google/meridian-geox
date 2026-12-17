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

"""Tests for the GeoX analysis summarizer."""

import dataclasses
import datetime
import math
from typing import Any

from absl.testing import absltest
from meridian_geox import api
from meridian_geox.visualizations import analysis_summarizer
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import report_text


def _map_config() -> maps.MapConfig:
  return maps.map_config_from_table(
      report_test_utils.boundary_table(report_test_utils.locations(3)),
      region_name='United States',
  )[0]


class AnalysisSummarizerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    geos = report_test_utils.locations(10)
    self.design = report_test_utils.make_design(geos, {'cell_1': geos[:3]})

  def _html(self, result, **kwargs) -> str:
    keys = ('geo_metadata', 'map_config', 'currency_symbol')
    options = {k: kwargs.pop(k) for k in keys if k in kwargs}
    return analysis_summarizer.AnalysisSummarizer(**options).summarize(
        result, **kwargs
    )

  def test_page(self):
    html = self._html(
        report_test_utils.make_analysis_result(self.design, icpd=0.5),
        data=report_test_utils.make_analysis_data(self.design),
        currency_symbol='$',
    )
    for text in (
        'GeoX experiment analysis', 'Status:', 'Test window complete',
        'Cooldown:', 'Regions split:', '3 treatment, 7 control, 0 excluded',
        'Holdback · ads show only', 'Alpha:', '0.1 · 90% CIs',
        'id="executive"', 'Test objective: Measure incremental conversions',
        'id="results"', 'Detailed results',
    ):
      self.assertIn(text, html)
    # Cards 1-5 render in order; Cards 2 and 4 are in the Full report only.
    views = (
        ('executive', 'all_views'),
        ('results', 'full_only'),
        ('counterfactual', 'all_views'),
        ('cumulative', 'full_only'),
        ('geos', 'all_views'),
    )
    starts = [
        html.index(f'<card id="{card}" data-report-view="{view}">')
        for card, view in views
    ]
    self.assertEqual(starts, sorted(starts))
    # `data` adds spend pacing to Card 3; without `map_config`, Card 5 has no
    # map chart.
    self.assertIn(report_text.SPEND_PACING_TITLE, html)
    self.assertNotIn('geos-map', html)
    # The design's default holdback CpIC ($1.00) is not used as a target, in
    # Cards 1-2 or in Card 4.
    for phrase in ('at or above your', 'below your', '1.000 target',
                   'Target CpIC'):
      self.assertNotIn(phrase, html)
    self.assertIn('How has efficiency evolved?', html)

  def test_invalid_target(self):
    result = report_test_utils.make_analysis_result(self.design, icpd=0.5)
    # Also bools, subnormals (1 / x overflows) and non-numbers, as in Card 4.
    targets: tuple[Any, ...] = (0.0, -1.0, math.nan, math.inf, True, 1e-320,
                                '1')
    for target in targets:
      with self.assertRaises(ValueError):
        self._html(result, target_cpic=target)

  def test_weekly(self):
    geos = report_test_utils.locations(10)
    design = report_test_utils.make_design(
        geos, {'cell_1': geos[:3]}, time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=4),
    )
    result, data = report_test_utils.make_analysis_inputs(design)
    html = self._html(result, data=data)
    window = report_data.analysis_window(result)
    last = window.start + datetime.timedelta(days=window.test_days - 1)
    test = report_text.date_range(window.start, last)
    self.assertIn(f'<span>Test:</span> {test} (4 weeks)', html)
    self.assertIn('Treatment weekly spend', html)
    self.assertIn('4-week holdback test', html)
    self.assertIn(report_text.gap_title('week'), html)
    self.assertIn('id="cumulative"', html)

  def test_degenerate_icpd(self):
    html = self._html(report_test_utils.with_degenerate_icpd(
        report_test_utils.make_analysis_result(self.design, icpd=0.5)
    ))
    self.assertNotIn('(implied)', html)
    self.assertNotIn('Cost per extra conversion', html)
    self.assertIn('— not estimable', html)

  def test_skips_cards_with_nothing_to_plot(self):
    result = report_test_utils.make_analysis_result(self.design, icpd=0.5)
    metrics = result.results['cell_1']
    no_series = dataclasses.replace(
        result,
        results={
            'cell_1': dataclasses.replace(
                metrics,
                counterfactual_conversions=metrics.counterfactual_conversions[
                    :0
                ],
                pointwise_difference=metrics.pointwise_difference[:0],
                cumulative_lift=metrics.cumulative_lift[:0],
                cumulative_icpd=None,
            )
        },
    )
    html = self._html(no_series)
    self.assertNotIn('id="counterfactual"', html)
    self.assertNotIn('id="cumulative"', html)
    self.assertIn('id="executive"', html)
    self.assertIn('id="geos"', html)

  def test_empty_results(self):
    result = report_test_utils.make_analysis_result(self.design, icpd=0.5)
    empty = api.AnalysisResult(
        results={}, analysis_config=result.analysis_config
    )
    with self.assertRaises(ValueError):
      analysis_summarizer.AnalysisSummarizer().summarize(empty)

  def test_header_chips(self):
    result = report_test_utils.make_analysis_result(self.design, icpd=0.5)
    window = report_data.analysis_window(result)
    html = self._html(result, map_config=_map_config())
    # The calendar end of the test (weekly periods end 6 days after their date).
    last = window.start + datetime.timedelta(days=window.test_days - 1)
    test = report_text.date_range(window.start, last)
    self.assertIn(f'<span>Test:</span> {test} (30 days)', html)
    # The design's geo count, not the map's 3 polygons.
    self.assertIn('<span>Region:</span> United States (10 geos)', html)
    self.assertIn('geos-map', html)  # Card 5 draws the map.

  def test_variants(self):
    geos = report_test_utils.locations(10)
    data = report_test_utils.make_analysis_data(self.design)
    # Upper-case input columns; the target CpIC is explicit.
    html = self._html(
        report_test_utils.make_analysis_result(self.design, icpd=0.5),
        data=data.rename(columns=str.upper), currency_symbol='$',
        target_cpic=3.0,
    )
    self.assertIn('at or above your 0.333 target', html)
    self.assertNotIn('1.000 target', html)  # Not the design's own CpIC.
    # Card 4 draws the same target.
    self.assertIn('Is efficiency on target?', html)
    self.assertIn('Target CpIC $3.00 = 0.333 per $1', html)
    self.assertIn('Treatment daily spend', html)
    for old_term in ('iCPA', 'iROAS'):
      self.assertNotIn(old_term, html)
    interim = self._html(
        report_test_utils.make_analysis_result(
            self.design, observed_days=14, icpd=0.5
        )
    )
    self.assertIn('In progress (day 14 of 30)', interim)
    self.assertNotIn('<span>Cooldown:</span>', interim)
    multi = report_test_utils.make_design(
        geos, {'cell_1': geos[:2], 'cell_2': geos[2:4]},
        {'cell_1': api.ExperimentType.GO_DARK,
         'cell_2': api.ExperimentType.HEAVY_UP},
    )
    issue = sorted(multi.designs['cell_1'].treatment_geos)[0]
    multi_html = self._html(
        report_test_utils.make_analysis_result(multi, icpd=0.5),
        data=report_test_utils.make_analysis_data(multi, spend_issue_geo=issue),
        geo_metadata={geo: f'Geo {geo}' for geo in geos},
    )
    self.assertIn('2-cell geo test', multi_html)
    self.assertIn(f'kept spending: Geo {issue}', multi_html)
    # Card 5 names geos through `geo_metadata` too.
    start = multi_html.index('<card id="geos"')
    geos_card = multi_html[start : multi_html.index('</card>', start)]
    self.assertRegex(geos_card, r'Geo \d+')
    value = self._html(
        report_test_utils.make_analysis_result(self.design, icpd=0.5),
        response_is_value=True, currency_symbol='$',
    )
    self.assertIn('Measure incremental conversion value', value)
    self.assertIn('Cumulative incremental conversion value', value)
    self.assertIn('Cumulative iCPD is', value)
    value_target = self._html(
        report_test_utils.make_analysis_result(self.design, icpd=0.5),
        response_is_value=True, currency_symbol='$', target_cpic=0.5,
    )
    self.assertIn('Target CpIC $0.50 = 2.00 per $1', value_target)
    for old_term in ('iCPA', 'iROAS'):
      self.assertNotIn(old_term, value)
      self.assertNotIn(old_term, value_target)


if __name__ == '__main__':
  absltest.main()
