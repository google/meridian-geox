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

import os
import tempfile

from absl.testing import absltest
from meridian_geox import api
from meridian_geox.visualizations import analysis_summarizer
from meridian_geox.visualizations import report_test_utils


class AnalysisSummarizerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.tmp = self.enter_context(tempfile.TemporaryDirectory())
    geos = report_test_utils.locations(10)
    self.design = report_test_utils.make_design(geos, {'cell_1': geos[:3]})

  def _html(self, result, **kwargs) -> str:
    return analysis_summarizer.AnalysisSummarizer(
        result, **kwargs
    ).generate_html()

  def test_page(self):
    html = self._html(
        report_test_utils.make_analysis_result(self.design),
        data=report_test_utils.make_analysis_data(self.design),
        currency_symbol='$',
    )
    for text in (
        'GeoX experiment analysis', 'Status:', 'Test window complete',
        'Cooldown:', 'Regions split:', '3 treatment, 7 control, 0 excluded',
        'Holdback · ads show only', 'Alpha:', '0.1 · 90% CIs',
        'id="executive"', 'Test objective: Measure incremental conversions',
        'id="results"', 'Detailed results', 'id="counterfactual"',
        'id="cumulative"', 'id="regions"',
    ):
      self.assertIn(text, html)
    self.assertTrue(
        analysis_summarizer.AnalysisSummarizer(
            report_test_utils.make_analysis_result(self.design)
        ).to_iframe().startswith('<iframe')
    )

  def test_degenerate_icpd(self):
    html = self._html(report_test_utils.with_degenerate_icpd(
        report_test_utils.make_analysis_result(self.design)
    ))
    self.assertNotIn('(implied)', html)
    self.assertNotIn('Cost per extra conversion', html)
    self.assertIn('— not estimable', html)

  def test_output_analysis_summary(self):
    path = analysis_summarizer.AnalysisSummarizer(
        report_test_utils.make_analysis_result(self.design)
    ).output_analysis_summary('analysis.html', self.tmp)
    self.assertTrue(os.path.exists(path))

  def test_empty_results(self):
    result = report_test_utils.make_analysis_result(self.design)
    empty = api.AnalysisResult(
        results={}, analysis_config=result.analysis_config
    )
    with self.assertRaises(ValueError):
      analysis_summarizer.AnalysisSummarizer(empty)


if __name__ == '__main__':
  absltest.main()
