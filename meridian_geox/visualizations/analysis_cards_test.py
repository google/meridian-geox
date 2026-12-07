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

"""Tests for the GeoX analysis card builders."""

import re

from absl.testing import absltest
from meridian_geox import api
from meridian_geox.visualizations import analysis_cards
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations import summarizer_base


_GO_DARK_HEAVY_UP = {
    'cell_1': api.ExperimentType.GO_DARK,
    'cell_2': api.ExperimentType.HEAVY_UP,
}


class AnalysisCardsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    geos = report_test_utils.locations(10)
    self.design = report_test_utils.make_design(geos, {'cell_1': geos[:3]})

  def _executive(
      self, result, data=None, response_is_value=False
  ) -> tuple[str, str]:
    """Text of the rendered Executive summary card (tags removed) and page."""
    design = result.analysis_config.design
    goals = report_data.default_goals(design, report_data.DesignGoals())
    text = report_text.AnalysisText(
        response_is_value, '$', goals.target_cpic
    )
    card = analysis_cards.executive_summary_card(
        result,
        report_data.cell_readouts(result, data, None, response_is_value),
        text=text,
        response_is_value=response_is_value,
    )
    html = summarizer_base.BaseSummarizer()._render_html(
        title='GeoX experiment analysis', subtitle='', chips=[], cards=[card]
    )
    start = html.index('<card id="executive"')
    end = html.find('<card ', start + 1)
    card_html = html[start:end if end > 0 else None]
    return ' '.join(re.sub(r'<[^>]+>', ' ', card_html).split()), html

  def test_executive_complete(self):
    text, html = self._executive(
        report_test_utils.make_analysis_result(self.design),
        data=report_test_utils.make_analysis_data(self.design),
    )
    for expected in (
        'Test objective: Measure incremental conversions from a 30-day'
        ' holdback test (Mar 31 – Apr 29, 2020 + 7-day cooldown) across 3'
        ' treatment and 7 control regions.',
        'Your Holdback campaign drove ~1.0k incremental conversions, at $2.00'
        ' incremental CPA',
        'Suggested next step: Incremental CPA ($2.00) is above your $1.00'
        ' target. Use these findings and confidence intervals to inform'
        ' future budget decisions and MMM calibration. Learn more',
        'Did it drive extra conversions? YES A statistically significant lift'
        ' in conversions.',
        'Extra conversions 1.0k 90% CI: 600 – 1.4k over 37 analysed days',
        'Lift 3.3% 90% CI: 2.0% – 4.7% vs. expected without the change',
        'Cost per extra conversion $2.00 90% CI: $1.43 – $3.33 above your'
        ' $1.00 target',
        'Campaign spend (implied) $2.0k implied by the estimates, no interval',
        'iCPA = campaign spend ÷ extra conversions.',
        'ℹ Observed spend during the test Treatment daily spend rose +50% vs.'
        ' pretest while control stayed flat. Observed from input spend data;'
        ' verify against your original test plan.',
        'Estimates (90% CI in brackets) Show confidence intervals and'
        ' p-values',
        'Key metrics first. Download CSV',
        'Metric Estimate p-value',
        'Lift 3.33% [2.00%, 4.67%] 0.010',
        f'{report_text.ICPD_METRIC} 0.5 [0.3, 0.7] 0.010',
        'Includes ~811 extra conversions during the 30-day test (90% CI: 451'
        ' – 1.2k) and ~189 delayed conversions captured in the 7-day cooldown',
    ):
      self.assertIn(expected, text)
    self.assertIn('How many extra conversions did the campaign drive?', html)
    for old in ('What this means', 'Next steps', 'Objective: measure',
                'Was the test run as planned?'):
      self.assertNotIn(old, text)

  def test_executive_degenerate_icpd(self):
    text, _ = self._executive(report_test_utils.with_degenerate_icpd(
        report_test_utils.make_analysis_result(self.design)
    ))
    self.assertIn(f'{report_text.ICPD_METRIC} — not estimable 0.500', text)

  def test_executive_too_early(self):
    text, _ = self._executive(
        report_test_utils.make_analysis_result(self.design, observed_days=14)
    )
    for expected in (
        '(Mar 31 – Apr 29, 2020; interim readout, day 14 of 30)',
        'Too early to call · ~1.0k estimated incremental conversions so far,'
        ' at $2.00 incremental CPA',
        'Suggested next step: Wait until the planned test end (2020-04-29)'
        ' and re-run analyze() before making budget decisions or calibrating'
        ' your MMM. Results cover 14 of 30 planned test days and may change.',
        'TOO EARLY Day 14 of 30: a significant lift so far.',
        'The analysis window covers 14 of the 30 planned test days. Re-run'
        ' analyze() with analysis_end_date on or after 2020-04-29 for the'
        ' full result.',
    ):
      self.assertIn(expected, text)

  def test_executive_no_lift(self):
    text, _ = self._executive(
        report_test_utils.make_analysis_result(
            self.design, lift=100, half_width=400
        )
    )
    for expected in (
        'No statistically significant incremental conversions detected for'
        ' your Holdback campaign',
        'The estimated effect is not statistically significant, so the data'
        ' are consistent with no effect. Lifts larger than about 1.7% are'
        ' unlikely (the top of the 90% CI); smaller effects cannot be ruled'
        ' out. Suggested next step: Use this bound to inform future budget'
        ' decisions, or plan a larger spend change, longer test, or more'
        ' treatment regions to detect smaller effects.',
        'NO No statistically significant effect.',
        '90% CI: -300 – 500 not statistically significant',
        'Cost per extra conversion — needs a significant lift',
        'No spend data was passed',
    ):
      self.assertIn(expected, text)

  def test_executive_multicell(self):
    geos = report_test_utils.locations(10)
    design = report_test_utils.make_design(
        geos, {'cell_1': geos[:2], 'cell_2': geos[2:4]}, _GO_DARK_HEAVY_UP,
        target_budget=None,
    )
    result = report_test_utils.make_analysis_result(design)
    text, html = self._executive(
        result, data=report_test_utils.make_analysis_data(design)
    )
    for expected in (
        'from a 30-day 2-cell geo test',
        'Treatment 1 ads drove ~1.0k incremental conversions, $2.00 iCPA;'
        ' Treatment 2 drove ~1.0k incremental conversions, $2.00 iCPA',
        'Suggested next step: Compare each cell’s incremental efficiency'
        ' against your targets',
        'Treatment 1: extra conversions? YES',
        'Treatment 1: Lift 3.3% 90% CI: 2.0% – 4.7% share of treatment-geo'
        ' conversions driven by ads',
        'Treatment 2: Lift 3.3% 90% CI: 2.0% – 4.7% vs. expected without the'
        ' change',
        'Treatment 1: ✓ Treatment daily spend fell 100% vs. pretest while'
        ' control stayed flat (planned 100% reduction).',
        'Treatment 2: ✓ Treatment daily spend changed +100% vs. pretest'
        ' while control stayed flat (planned +100%).',
        'Cell Metric Estimate p-value',
    ):
      self.assertIn(expected, text)
    self.assertRegex(html, r'campaign drive\? (—|\\u2014) Treatment 2')
    issue_geo = sorted(design.designs['cell_1'].treatment_geos)[0]
    text, _ = self._executive(
        result,
        data=report_test_utils.make_analysis_data(
            design, spend_issue_geo=issue_geo
        ),
    )
    for expected in (
        'MMM calibration. ⚠ Observed spend anomaly in Treatment 1; review'
        ' &#34;Observed spend during the test&#34; below before acting on'
        ' this.',
        'YES A statistically significant lift in conversions. ⚠ Observed'
        ' spend anomaly (see below).',
        '⚠ Observed spend during the test',
        'Treatment 1: ⚠ Treatment daily spend fell',
        f'overall, but some treatment geos kept spending. 1 treatment geo kept'
        f' spending: {issue_geo}.',
    ):
      self.assertIn(expected, text)

  def test_executive_value(self):
    text, _ = self._executive(
        report_test_utils.make_analysis_result(self.design),
        response_is_value=True,
    )
    for expected in (
        'Measure incremental conversion value',
        'Your Holdback campaign drove ~$1.0k incremental conversion value, at'
        ' 0.50 incremental ROAS',
        'Return per unit of spend 0.50',
        'iROAS = conversion value ÷ campaign spend.',
    ):
      self.assertIn(expected, text)


  def _details(self, result) -> str:
    """Text of the rendered Detailed results card."""
    design = result.analysis_config.design
    goals = report_data.default_goals(design, report_data.DesignGoals())
    text = report_text.AnalysisText(False, '$', goals.target_cpic)
    card = analysis_cards.detailed_results_card(
        result, report_data.cell_readouts(result), text=text
    )
    self.assertEqual(card[0].report_view, 'full_only')
    html = summarizer_base.BaseSummarizer()._render_html(
        title='t', subtitle='', chips=[], cards=[card]
    )
    return ' '.join(re.sub(r'<[^>]+>', ' ', html).split())

  def test_detailed_results(self):
    text = self._details(report_test_utils.make_analysis_result(self.design))
    for expected in (
        'Detailed results',
        'How the observed and counterfactual totals give the effect',
        'Observed in treatment geos − ',
        'Counterfactual (expected) = 1.0k Incremental · 90% CI [600, 1.4k]',
        'What did each incremental conversion cost?',
        'Most likely $2.00 per incremental conversion (90% CI $1.43–$3.33),'
        ' above your $1.00 target.',
        'How many conversions did each unit of spend buy?',
        'Most likely 0.500 (90% CI 0.300 to 0.700).',
    ):
      self.assertIn(expected, text)

  def test_detailed_results_without_lift(self):
    text = self._details(report_test_utils.make_analysis_result(
        self.design, lift=100, half_width=400
    ))
    self.assertIn('How large is the lift, and how sure are we?', text)
    self.assertIn('so no effect can be confirmed.', text)
    self.assertNotIn('What did each incremental conversion cost?', text)


  def test_counterfactual(self):
    result = report_test_utils.make_analysis_result(self.design)
    goals = report_data.default_goals(self.design, report_data.DesignGoals())
    data = report_test_utils.make_analysis_data(self.design)
    card = analysis_cards.counterfactual_card(
        result,
        report_data.cell_readouts(result, data),
        text=report_text.AnalysisText(False, '$', goals.target_cpic),
        data=data,
    )
    html = summarizer_base.BaseSummarizer()._render_html(
        title='t', subtitle='', chips=[], cards=[card]
    )
    for expected in (
        'Observed vs. counterfactual',
        'Before the test start marker the counterfactual should track',
        'Did treatment geos beat the expected trend after launch?',
        'How big was the daily gap?',
        'Did spend change as planned?',
        'Treatment daily spend rose +50% vs. pretest',
    ):
      self.assertIn(expected, html)


  def test_cumulative(self):
    result = report_test_utils.make_analysis_result(self.design)
    card = analysis_cards.cumulative_card(
        result,
        report_data.cell_readouts(result),
        text=report_text.AnalysisText(currency_symbol='$'),
    )
    self.assertEqual(card[0].report_view, 'full_only')
    html = summarizer_base.BaseSummarizer()._render_html(
        title='t', subtitle='', chips=[], cards=[card]
    )
    for expected in (
        'Cumulative effect',
        'cumulative extra conversions',
        'cumulative extra conversions reached +1,000 (90% CI: +600 – +1,400)',
        'cumulative iCPD',
    ):
      self.assertIn(expected, html)


  def test_regions(self):
    result = report_test_utils.make_analysis_result(self.design)
    base = summarizer_base.BaseSummarizer()
    card = analysis_cards.regions_card(
        result,
        base._geo_assignment_blocks(
            self.design,
            chart_id='geo-chart',
            framing=charts.Framing(report_text.MAP_TITLE),
        ),
    )
    html = base._render_html(title='t', subtitle='', chips=[], cards=[card])
    self.assertIn('Regions split', html)
    self.assertIn('TBR estimates one pooled effect', html)


if __name__ == '__main__':
  absltest.main()
