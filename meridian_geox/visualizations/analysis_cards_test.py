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

"""Tests for GeoX analysis HTML card builders."""

import dataclasses
import datetime
import json
from typing import Any

from absl.testing import absltest
from meridian_geox import api
from meridian_geox.visualizations import analysis_cards
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter
import pandas as pd


def _extract_chart_specs(html: str) -> dict[str, Any]:
  marker = '<script type="application/json" id="geox-specs">'
  return json.loads(html.split(marker)[1].split('</script>')[0])


def _row_chart_ids(blocks: tuple[formatter.Spec, ...]) -> list[list[str]]:
  rows: list[list[str]] = []
  for block in blocks:
    assert isinstance(block, formatter.RowSpec)
    ids: list[str] = []
    for spec in block.specs:
      assert isinstance(spec, formatter.ChartSpec)
      ids.append(spec.id)
    rows.append(ids)
  return rows


class AnalysisCardsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.geos = report_test_utils.locations(6)
    self.single_design = report_test_utils.make_design(
        self.geos, {'cell_1': self.geos[:2]}
    )
    self.multicell_design = report_test_utils.make_multicell_design(self.geos)

  def _card(
      self, result: api.AnalysisResult, **kwargs: Any
  ) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
    card = analysis_cards.observed_counterfactual_card(result, **kwargs)
    self.assertIsNotNone(card)
    assert card is not None
    return card

  def _render_card(
      self,
      result: api.AnalysisResult,
      *,
      data=None,
      geo_metadata=None,
      response_is_value: bool = False,
      currency_symbol: str = '',
  ) -> str:
    summarizer = summarizer_base.BaseSummarizer(geo_metadata=geo_metadata)
    card = analysis_cards.observed_counterfactual_card(
        result,
        data=data,
        geo_metadata=geo_metadata,
        response_is_value=response_is_value,
        currency_symbol=currency_symbol,
    )
    return summarizer._render_html(
        title='GeoX experiment analysis',
        subtitle='',
        chips=[summarizer._experiment_type_chip(result.analysis_config.design)],
        cards=[card],
    )

  def test_single_cell_with_cooldown_and_spend(self):
    result, data = report_test_utils.make_analysis_inputs(
        self.single_design, observed_days=37, lift=3_700.0
    )
    card_spec, blocks = self._card(result, data=data)
    self.assertEqual(card_spec.id, 'counterfactual')
    self.assertLen(blocks, 3)
    self.assertIsInstance(blocks[2], formatter.ChartSpec)
    assert isinstance(blocks[2], formatter.ChartSpec)
    self.assertEqual(blocks[2].css_class, 'geox-half-chart')
    html = self._render_card(result, data=data)
    self.assertIn('class="geox-chart-frame geox-half-chart"', html)
    specs = _extract_chart_specs(html)
    self.assertCountEqual(
        specs.keys(),
        [
            'counterfactual-fit-cell_1',
            'counterfactual-gap-cell_1',
            'counterfactual-spend-cell_1',
        ],
    )
    for snippet in (
        'Observed vs. counterfactual',
        'Shaded days after the planned test end (Cooldown)',
        'during the 30-day test',
        '7-day cooldown (Apr 30 – May 6, 2020)',
        'spend pacing charts',
        'Did treatment geos beat the expected trend after launch?',
        'How big was the daily gap?',
        'How did spend behave during the test?',
        (
            '→ Treatment spend rose +50% relative to control while the campaign'
            ' ran.'
        ),
    ):
      self.assertIn(snippet, html)

  def test_single_cell_without_spend_omits_spend_intro_and_chart(self):
    result, data = report_test_utils.make_analysis_inputs(self.single_design)
    # Passing data that has no spend column must not mention spend pacing.
    no_spend_data = data.drop(columns=[api.SPEND])
    html = self._render_card(result, data=no_spend_data)
    specs = _extract_chart_specs(html)
    self.assertCountEqual(
        specs.keys(),
        ['counterfactual-fit-cell_1', 'counterfactual-gap-cell_1'],
    )
    self.assertNotIn('spend pacing charts', html)
    self.assertNotIn('Shaded days after the planned test end (Cooldown)', html)
    self.assertNotIn('delayed conversions', html)

  def test_multicell_layout_groups_spend_charts_in_bottom_row(self):
    result, data = report_test_utils.make_analysis_inputs(
        self.multicell_design, lift=3_000.0, spend_issue_geo=self.geos[0]
    )
    card_spec, blocks = self._card(
        result,
        data=data,
        geo_metadata={self.geos[0]: 'New York, NY'},
    )
    self.assertEqual(card_spec.id, 'counterfactual')
    # Intro callout + cell_1 row + cell_2 row + shared spend pacing row.
    self.assertLen(blocks, 4)
    self.assertIsInstance(blocks[0], formatter.CalloutSpec)
    self.assertEqual(
        _row_chart_ids(blocks[1:]),
        [
            ['counterfactual-fit-cell_1', 'counterfactual-gap-cell_1'],
            ['counterfactual-fit-cell_2', 'counterfactual-gap-cell_2'],
            ['counterfactual-spend-cell_1', 'counterfactual-spend-cell_2'],
        ],
    )

    html = self._render_card(
        result, data=data, geo_metadata={self.geos[0]: 'New York, NY'}
    )
    specs = _extract_chart_specs(html)
    self.assertEqual(
        specs['counterfactual-fit-cell_1']['title']['text'],
        'Did treatment geos fall below the expected trend once ads paused?'
        ' — Treatment 1',
    )
    self.assertEqual(
        specs['counterfactual-fit-cell_2']['title']['text'],
        'Did treatment geos beat the expected trend after launch?'
        ' — Treatment 2',
    )
    for snippet in (
        (
            '⚠ Treatment spend fell 17% relative to control, but 1 treatment'
            ' geo kept spending: New York, NY.'
        ),
        '✓ Treatment spend rose +100% relative to control (planned +100%).',
    ):
      self.assertIn(snippet, html)

  def test_value_mode(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=600.0
    )
    html = self._render_card(
        result, response_is_value=True, currency_symbol='$'
    )
    self.assertIn('+$20 during the analysis window', html)
    self.assertIn('+$600 conversion value.', html)

  def test_empty_results_raises(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30
    )
    empty_result = dataclasses.replace(result, results={})
    with self.assertRaisesRegex(ValueError, 'non-empty results'):
      analysis_cards.observed_counterfactual_card(empty_result)

  def test_unknown_cell_raises(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30
    )
    unknown_cell_result = dataclasses.replace(
        result, results={'cell_9': result.results['cell_1']}
    )
    with self.assertRaisesRegex(ValueError, 'Unknown cell'):
      analysis_cards.observed_counterfactual_card(unknown_cell_result)

  def test_excluded_test_date_syncs_fit_and_gap_day_counts(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0
    )
    metrics = result.results['cell_1']
    dropped = pd.Timestamp('2020-04-10')
    trimmed_metrics = dataclasses.replace(
        metrics,
        counterfactual_conversions=metrics.counterfactual_conversions.drop(
            index=[dropped]
        ),
        pointwise_difference=metrics.pointwise_difference.drop(index=[dropped]),
    )
    trimmed_result = dataclasses.replace(
        result,
        results={'cell_1': trimmed_metrics},
        excluded_dates={dropped},
    )
    html = self._render_card(trimmed_result)
    self.assertIn('Over the 29 analysed days', html)
    self.assertIn('on 29 of 29 days the band stayed above zero', html)

  def test_zero_pretest_holdback_emits_warning_callout_for_issue_geos(self):
    result, data = report_test_utils.make_analysis_inputs(self.single_design)
    start = result.analysis_config.analysis_start_date
    data.loc[data[api.DATE] < start, api.SPEND] = 0.0
    data.loc[
        (data[api.LOCATION] == self.geos[0]) & (data[api.DATE] >= start),
        api.SPEND,
    ] = 0.0
    card_spec, blocks = self._card(
        result,
        data=data,
        geo_metadata={self.geos[0]: 'New York, NY'},
        report_view='full_only',
    )
    self.assertEqual(card_spec.report_view, 'full_only')
    self.assertLen(blocks, 3)
    assert isinstance(blocks[0], formatter.CalloutSpec)
    self.assertNotIn('spend pacing charts', blocks[0].text)
    warning = blocks[-1]
    self.assertIsInstance(warning, formatter.CalloutSpec)
    assert isinstance(warning, formatter.CalloutSpec)
    self.assertEqual(warning.tone, 'warning')
    self.assertEqual(
        warning.text,
        '⚠ 1 treatment geo had no campaign spend: New York, NY.',
    )
    self.assertEqual(warning.report_view, 'full_only')

  def test_multicell_cooldown_notes(self):
    mc_cd_result = report_test_utils.make_analysis_result(
        self.multicell_design, observed_days=37, lift=3_700.0
    )
    mc_html = self._render_card(mc_cd_result)
    self.assertIn('Treatment 1: Includes ~3.0k extra conversions', mc_html)
    self.assertIn('Treatment 2: Includes ~3.0k extra conversions', mc_html)

  def test_weekly_granularity(self):
    weekly_design = report_test_utils.make_design(
        self.geos,
        {'cell_1': self.geos[:2]},
        time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=3),
    )
    weekly_result, weekly_data = report_test_utils.make_analysis_inputs(
        weekly_design, observed_days=28, lift=400.0
    )
    weekly_html = self._render_card(weekly_result, data=weekly_data)
    specs = _extract_chart_specs(weekly_html)
    self.assertEqual(
        specs['counterfactual-gap-cell_1']['title']['text'],
        'How big was the weekly gap?',
    )
    self.assertIn('Weekly gap', json.dumps(specs['counterfactual-gap-cell_1']))
    self.assertNotIn(
        'Daily gap', json.dumps(specs['counterfactual-gap-cell_1'])
    )
    self.assertIn('Over the 4 analysed weeks', weekly_html)
    self.assertIn('Weekly incremental conversions averaged +100', weekly_html)
    self.assertIn('3-week test', weekly_html)
    self.assertIn('1-week cooldown (Apr 20 – Apr 26, 2020)', weekly_html)
    self.assertIn('Weekly spend of treatment and control geos', weekly_html)

  def test_control_spend_outage_uses_vs_pretest_wording(self):
    result, data = report_test_utils.make_analysis_inputs(self.single_design)
    start = result.analysis_config.analysis_start_date
    data.loc[
        (data[api.DATE] >= start)
        & (data[api.LOCATION].isin(self.single_design.control_geos)),
        api.SPEND,
    ] = 0.0
    outage_html = self._render_card(result, data=data)
    self.assertIn('Treatment spend rose +50% vs. pretest', outage_html)
    self.assertNotIn('relative to control', outage_html)

  def test_zero_pretest_control_spend_uses_vs_pretest_wording(self):
    result, data = report_test_utils.make_analysis_inputs(self.single_design)
    start = result.analysis_config.analysis_start_date
    data.loc[
        (data[api.DATE] < start)
        & (data[api.LOCATION].isin(self.single_design.control_geos)),
        api.SPEND,
    ] = 0.0
    html = self._render_card(result, data=data)
    self.assertIn('Treatment spend rose +50% vs. pretest', html)
    self.assertNotIn('relative to control', html)

  def test_clean_zero_pretest_holdback_omits_spend_chart_and_warning(self):
    result, data = report_test_utils.make_analysis_inputs(self.single_design)
    start = result.analysis_config.analysis_start_date
    data.loc[data[api.DATE] < start, api.SPEND] = 0.0
    _, blocks = self._card(result, data=data)
    self.assertLen(blocks, 2)
    assert isinstance(blocks[0], formatter.CalloutSpec)
    self.assertNotIn('spend pacing charts', blocks[0].text)
    self.assertFalse(any(isinstance(b, formatter.ChartSpec) for b in blocks))
    self.assertFalse(
        any(
            isinstance(b, formatter.CalloutSpec) and b.tone == 'warning'
            for b in blocks
        )
    )

  def test_report_view_propagation(self):
    result, data = report_test_utils.make_analysis_inputs(self.single_design)
    card_spec, blocks = self._card(
        result, data=data, report_view='full_only'
    )
    self.assertEqual(card_spec.report_view, 'full_only')
    for block in blocks:
      self.assertEqual(block.report_view, 'full_only')
      if isinstance(block, formatter.RowSpec):
        for child in block.specs:
          assert child is not None
          self.assertEqual(child.report_view, 'full_only')

  def test_multicell_zero_pretest_warning_prefixes_cell_label(self):
    mc_res, mc_data = report_test_utils.make_analysis_inputs(
        self.multicell_design
    )
    mc_start = mc_res.analysis_config.analysis_start_date
    mc_data.loc[mc_data[api.DATE] < mc_start, 'spend_cell_1'] = 0.0
    mc_data.loc[
        (mc_data[api.DATE] >= mc_start)
        & (mc_data[api.LOCATION] == self.geos[0]),
        'spend_cell_1',
    ] = 50.0
    _, mc_blocks = self._card(
        mc_res, data=mc_data, geo_metadata={self.geos[0]: 'New York, NY'}
    )
    warning = mc_blocks[-1]
    self.assertIsInstance(warning, formatter.CalloutSpec)
    assert isinstance(warning, formatter.CalloutSpec)
    self.assertEqual(warning.tone, 'warning')
    self.assertEqual(
        warning.text,
        'Treatment 1: ⚠ 1 treatment geo kept spending: New York, NY.',
    )

  def test_partial_and_empty_charts(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0
    )
    metrics = result.results['cell_1']
    empty_fit = metrics.counterfactual_conversions.iloc[0:0]
    empty_gap = metrics.pointwise_difference.iloc[0:0]

    # Case A: fit missing, gap present.
    no_fit_result = dataclasses.replace(
        result,
        results={
            'cell_1': dataclasses.replace(
                metrics, counterfactual_conversions=empty_fit
            )
        },
    )
    _, no_fit_blocks = self._card(no_fit_result)
    self.assertEqual(
        _row_chart_ids(no_fit_blocks[1:]), [['counterfactual-gap-cell_1']]
    )
    no_fit_html = self._render_card(no_fit_result)
    self.assertNotIn('versus the counterfactual', no_fit_html)

    # Case B: gap missing, fit present.
    no_gap_result = dataclasses.replace(
        result,
        results={
            'cell_1': dataclasses.replace(
                metrics, pointwise_difference=empty_gap
            )
        },
    )
    _, no_gap_blocks = self._card(no_gap_result)
    self.assertEqual(
        _row_chart_ids(no_gap_blocks[1:]), [['counterfactual-fit-cell_1']]
    )
    no_gap_html = self._render_card(no_gap_result)
    self.assertNotIn('averaged', no_gap_html)

    # Case C: both fit and gap missing with no spend -> card is omitted.
    empty_result = dataclasses.replace(
        result,
        results={
            'cell_1': dataclasses.replace(
                metrics,
                counterfactual_conversions=empty_fit,
                pointwise_difference=empty_gap,
            )
        },
    )
    self.assertIsNone(analysis_cards.observed_counterfactual_card(empty_result))
    empty_html = self._render_card(empty_result)
    self.assertNotIn('Observed vs. counterfactual', empty_html)


if __name__ == '__main__':
  absltest.main()
