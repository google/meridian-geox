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

  def _cumulative_card(
      self, result: api.AnalysisResult, **kwargs: Any
  ) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
    card = analysis_cards.cumulative_effect_card(result, **kwargs)
    self.assertIsNotNone(card)
    assert card is not None
    return card

  def _render_cumulative_card(
      self, result: api.AnalysisResult, **kwargs: Any
  ) -> str:
    summarizer = summarizer_base.BaseSummarizer()
    return summarizer._render_html(
        title='GeoX experiment analysis',
        subtitle='',
        chips=[summarizer._experiment_type_chip(result.analysis_config.design)],
        cards=[analysis_cards.cumulative_effect_card(result, **kwargs)],
    )

  def _half_chart_id(self, block: formatter.Spec | None) -> str:
    self.assertIsInstance(block, formatter.ChartSpec)
    assert isinstance(block, formatter.ChartSpec)
    self.assertEqual(block.css_class, 'geox-half-chart')
    return block.id

  def _icpd_titles(
      self, result: api.AnalysisResult, **kwargs: Any
  ) -> list[str]:
    specs = _extract_chart_specs(self._render_cumulative_card(result, **kwargs))
    return [
        specs[f'cumulative-icpd-{cell}']['title']['text']
        for cell in sorted(result.results)
    ]

  def test_cumulative_single_cell_with_cooldown_and_target(self):
    result = report_test_utils.make_analysis_result(
        self.single_design,
        observed_days=37,
        lift=3_700.0,
        icpd=2.773,
        test_start=pd.Timestamp('2020-04-01'),
    )
    card_spec, blocks = self._cumulative_card(result, currency_symbol='$')
    self.assertEqual(card_spec.id, 'cumulative')
    self.assertEqual(card_spec.title, 'Cumulative effect')
    self.assertEqual(
        _row_chart_ids(blocks),
        [['cumulative-lift-cell_1', 'cumulative-icpd-cell_1']],
    )

    html = self._render_cumulative_card(result, currency_symbol='$')
    specs = _extract_chart_specs(html)
    self.assertEqual(
        specs['cumulative-lift-cell_1']['title']['text'],
        'Is the result conclusive?',
    )
    self.assertEqual(
        specs['cumulative-icpd-cell_1']['title']['text'],
        'Is efficiency on target?',
    )
    self.assertIn(
        'Target iCPA $1.00 = 1.000 per $1',
        json.dumps(specs['cumulative-icpd-cell_1']),
    )
    for snippet in (
        'Cumulative effect',
        (
            '→ The band has stayed above zero since Apr 1: the cumulative'
            ' effect is conclusive.'
        ),
        (
            '→ Cumulative iCPD is 2.773 per $1, at or above the 1.000 that your'
            ' target iCPA implies.'
        ),
        'Shaded days after the test are the cooldown',
    ):
      self.assertIn(snippet, html)

  def test_cumulative_report_view_propagation(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0, icpd=2.0
    )
    no_spend = report_test_utils.make_analysis_result(
        self.multicell_design, observed_days=30, lift=3_000.0
    )
    for card_result, view in (
        (result, 'full_only'),
        (result, 'all_views'),
        (no_spend, 'all_views'),
    ):
      kwargs = {} if view == 'full_only' else {'report_view': view}
      card_spec, blocks = self._cumulative_card(card_result, **kwargs)
      self.assertEqual(card_spec.report_view, view)
      self.assertLen(blocks, 1)
      self.assertIsInstance(blocks[0], formatter.RowSpec)
      assert isinstance(blocks[0], formatter.RowSpec)
      self.assertEqual(blocks[0].report_view, view)
      for child in blocks[0].specs:
        assert child is not None
        self.assertEqual(child.report_view, view)
    self.assertIn(
        'data-report-view="full_only"', self._render_cumulative_card(result)
    )

  def test_cumulative_interim_inconclusive_says_not_yet(self):
    interim = report_test_utils.make_analysis_result(
        self.single_design, observed_days=14, lift=200.0, half_width=400.0
    )
    html = self._render_cumulative_card(interim)
    self.assertEqual(
        _extract_chart_specs(html)['cumulative-lift-cell_1']['title']['text'],
        'Is the result conclusive yet?',
    )
    self.assertIn(
        'The band still includes zero on Apr 13: the cumulative effect is not'
        ' yet conclusive.',
        html,
    )

  def test_cumulative_completed_inconclusive(self):
    completed = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=200.0, half_width=400.0
    )
    html = self._render_cumulative_card(completed)
    self.assertEqual(
        _extract_chart_specs(html)['cumulative-lift-cell_1']['title']['text'],
        'Is the result conclusive?',
    )
    self.assertIn(
        'The band includes zero on Apr 29: the cumulative effect is'
        ' inconclusive.',
        html,
    )

  def test_cumulative_negative(self):
    negative = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=-3_000.0, half_width=400.0
    )
    self.assertIn(
        'The band has stayed below zero since Mar 31: the cumulative effect is'
        ' conclusively negative.',
        self._render_cumulative_card(negative),
    )

  def test_cumulative_missing_ci_reports_running_total(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0
    )
    cell = result.results['cell_1']
    no_ci = cell.cumulative_lift.copy()
    no_ci[['lower_bound', 'upper_bound']] = float('nan')
    no_ci_result = dataclasses.replace(
        result,
        results={'cell_1': dataclasses.replace(cell, cumulative_lift=no_ci)},
    )
    self.assertIn(
        '→ By Apr 29, cumulative incremental conversions reached +3,000.',
        self._render_cumulative_card(no_ci_result),
    )

  def test_cumulative_weekly_cooldown(self):
    weekly_design = report_test_utils.make_design(
        self.geos,
        {'cell_1': self.geos[:2]},
        time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=3),
    )
    weekly_result = report_test_utils.make_analysis_result(
        weekly_design, observed_days=28, lift=400.0, icpd=2.0
    )
    self.assertIn(
        'Shaded weeks after the test are the cooldown',
        self._render_cumulative_card(weekly_result),
    )

  def test_cumulative_single_cell_without_spend_uses_half_chart(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0
    )
    _, blocks = self._cumulative_card(result)
    self.assertLen(blocks, 1)
    self.assertEqual(self._half_chart_id(blocks[0]), 'cumulative-lift-cell_1')
    html = self._render_cumulative_card(result)
    self.assertIn('class="geox-chart-frame geox-half-chart"', html)
    self.assertNotIn('cooldown', html.lower())

  def test_cumulative_trailing_nan_icpd_drops_efficiency_chart(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0, icpd=2.0
    )
    cell = result.results['cell_1']
    assert cell.cumulative_icpd is not None
    reversed_spend = cell.cumulative_icpd.copy()
    reversed_spend.iloc[-1] = float('nan')
    _, blocks = self._cumulative_card(
        dataclasses.replace(
            result,
            results={
                'cell_1': dataclasses.replace(
                    cell, cumulative_icpd=reversed_spend
                )
            },
        )
    )
    self.assertLen(blocks, 1)
    self.assertEqual(self._half_chart_id(blocks[0]), 'cumulative-lift-cell_1')

  def test_cumulative_target_without_icpd_omits_efficiency_chart(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0
    )
    _, blocks = self._cumulative_card(result, target_cpic=0.5)
    self.assertLen(blocks, 1)
    self.assertEqual(self._half_chart_id(blocks[0]), 'cumulative-lift-cell_1')

  def test_cumulative_without_lift_falls_back_to_efficiency_or_none(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0, icpd=2.0
    )
    cell = result.results['cell_1']
    no_lift = dataclasses.replace(
        result,
        results={
            'cell_1': dataclasses.replace(cell, cumulative_lift=pd.DataFrame())
        },
    )
    _, blocks = self._cumulative_card(no_lift)
    self.assertLen(blocks, 1)
    self.assertEqual(self._half_chart_id(blocks[0]), 'cumulative-icpd-cell_1')

    nothing = dataclasses.replace(
        no_lift,
        results={
            'cell_1': dataclasses.replace(
                no_lift.results['cell_1'], cumulative_icpd=None
            )
        },
    )
    self.assertIsNone(analysis_cards.cumulative_effect_card(nothing))
    self.assertNotIn('Cumulative effect', self._render_cumulative_card(nothing))

  def test_cumulative_multicell_without_target(self):
    result = report_test_utils.make_analysis_result(
        self.multicell_design, observed_days=30, lift=3_000.0, icpd=2.0
    )
    _, blocks = self._cumulative_card(result, currency_symbol='$')
    self.assertEqual(
        _row_chart_ids(blocks),
        [
            ['cumulative-lift-cell_1', 'cumulative-icpd-cell_1'],
            ['cumulative-lift-cell_2', 'cumulative-icpd-cell_2'],
        ],
    )
    html = self._render_cumulative_card(result, currency_symbol='$')
    self.assertEqual(
        _extract_chart_specs(html)['cumulative-lift-cell_1']['title']['text'],
        'Is the result conclusive? — Treatment 1',
    )
    self.assertEqual(
        self._icpd_titles(result, currency_symbol='$'),
        [
            'How has efficiency evolved? — Treatment 1',
            'How has efficiency evolved? — Treatment 2',
        ],
    )
    self.assertIn(
        '→ Cumulative iCPD is 2.000 per $1 (implied iCPA: $0.50).', html
    )

  def test_cumulative_multicell_partial_target_override(self):
    result = report_test_utils.make_analysis_result(
        self.multicell_design, observed_days=30, lift=3_000.0, icpd=2.0
    )
    html = self._render_cumulative_card(
        result, target_cpic={'cell_1': 0.4}, currency_symbol='$'
    )
    self.assertEqual(
        self._icpd_titles(
            result, target_cpic={'cell_1': 0.4}, currency_symbol='$'
        ),
        [
            'Is efficiency on target? — Treatment 1',
            'How has efficiency evolved? — Treatment 2',
        ],
    )
    self.assertIn(
        '→ Cumulative iCPD is 2.000 per $1, below the 2.500 that your target'
        ' iCPA implies.',
        html,
    )
    self.assertIn(
        '→ Cumulative iCPD is 2.000 per $1 (implied iCPA: $0.50).', html
    )

  def test_cumulative_holdback_target_overrides(self):
    two_holdback = report_test_utils.make_design(
        self.geos, {'cell_1': self.geos[:2], 'cell_2': self.geos[2:4]}
    )
    result = report_test_utils.make_analysis_result(
        two_holdback, observed_days=30, lift=3_000.0, icpd=2.0
    )
    # A mapping clears the design default of cells it does not list.
    self.assertEqual(
        self._icpd_titles(result, target_cpic={'cell_1': 0.4}),
        [
            'Is efficiency on target? — Treatment 1',
            'How has efficiency evolved? — Treatment 2',
        ],
    )
    # A scalar applies to every cell.
    self.assertEqual(
        self._icpd_titles(result, target_cpic=0.4),
        [
            'Is efficiency on target? — Treatment 1',
            'Is efficiency on target? — Treatment 2',
        ],
    )

  def test_cumulative_multicell_without_spend_groups_side_by_side(self):
    result = report_test_utils.make_analysis_result(
        self.multicell_design, observed_days=30, lift=3_000.0
    )
    _, blocks = self._cumulative_card(result)
    self.assertEqual(
        _row_chart_ids(blocks),
        [['cumulative-lift-cell_1', 'cumulative-lift-cell_2']],
    )

    three_geos = report_test_utils.locations(8)
    three_design = report_test_utils.make_design(
        three_geos,
        {
            'cell_1': three_geos[:2],
            'cell_2': three_geos[2:4],
            'cell_3': three_geos[4:6],
        },
    )
    three_result = report_test_utils.make_analysis_result(
        three_design, observed_days=30, lift=3_000.0
    )
    _, three_blocks = self._cumulative_card(three_result)
    self.assertLen(three_blocks, 2)
    self.assertEqual(
        _row_chart_ids(three_blocks[:1]),
        [['cumulative-lift-cell_1', 'cumulative-lift-cell_2']],
    )
    self.assertEqual(
        self._half_chart_id(three_blocks[1]), 'cumulative-lift-cell_3'
    )

  def test_cumulative_multicell_mixed_spend_uses_half_chart_for_lift_only_cell(
      self,
  ):
    result = report_test_utils.make_analysis_result(
        self.multicell_design, observed_days=30, lift=3_000.0, icpd=2.0
    )
    mixed = dataclasses.replace(
        result,
        results={
            'cell_1': result.results['cell_1'],
            'cell_2': dataclasses.replace(
                result.results['cell_2'], cumulative_icpd=None
            ),
        },
    )
    _, blocks = self._cumulative_card(mixed)
    self.assertLen(blocks, 2)
    self.assertEqual(
        _row_chart_ids(blocks[:1]),
        [['cumulative-lift-cell_1', 'cumulative-icpd-cell_1']],
    )
    self.assertEqual(self._half_chart_id(blocks[1]), 'cumulative-lift-cell_2')

  def test_cumulative_one_sided_inf_and_tiny_no_target_icpd(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0, icpd=0.0004
    )
    cell = result.results['cell_1']
    one_sided_lift = cell.cumulative_lift.copy()
    one_sided_lift['upper_bound'] = float('inf')
    updated = dataclasses.replace(
        result,
        results={
            'cell_1': dataclasses.replace(cell, cumulative_lift=one_sided_lift)
        },
    )
    html = self._render_cumulative_card(
        updated, target_cpic={}, currency_symbol='$'
    )
    self.assertIn(
        '→ The band has stayed above zero since Mar 31: the cumulative effect'
        ' is conclusive.',
        html,
    )
    self.assertIn(
        '→ Cumulative iCPD is 0.0004 per $1 (implied iCPA: $2,500.00).',
        html,
    )
    self.assertIn(
        '"upper_label": "\\u221e"',
        json.dumps(_extract_chart_specs(html)['cumulative-lift-cell_1']),
    )

  def test_cumulative_value_mode_and_multiyear_dates(self):
    result = report_test_utils.make_analysis_result(
        self.single_design,
        observed_days=30,
        lift=3_000.0,
        icpd=4.5,
        test_start=pd.Timestamp('2020-12-15'),
    )
    html = self._render_cumulative_card(
        result,
        target_cpic=0.25,
        response_is_value=True,
        currency_symbol='$',
    )
    specs = _extract_chart_specs(html)
    self.assertIn(
        'Cumulative incremental conversion value',
        json.dumps(specs['cumulative-lift-cell_1']),
    )
    icpd_json = json.dumps(specs['cumulative-icpd-cell_1'])
    self.assertIn('Target iROAS = 4.000', icpd_json)
    self.assertIn('Incremental conversion value per $1', icpd_json)
    self.assertIn(
        '→ The band has stayed above zero since Dec 15, 2020: the cumulative'
        ' effect is conclusive.',
        html,
    )
    self.assertIn(
        '→ Cumulative iROAS is 4.500, at or above your 4.000 target iROAS.',
        html,
    )

  def test_cumulative_value_mode_below_and_without_target(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0, icpd=3.2
    )
    self.assertIn(
        '→ Cumulative iROAS is 3.200, below your 4.000 target iROAS.',
        self._render_cumulative_card(
            result, target_cpic=0.25, response_is_value=True
        ),
    )
    self.assertIn(
        '→ Cumulative iROAS is 3.200.',
        self._render_cumulative_card(
            result, target_cpic={}, response_is_value=True
        ),
    )

  def test_cumulative_invalid_inputs_raise(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0, icpd=2.0
    )
    with self.assertRaisesRegex(ValueError, 'non-empty results'):
      analysis_cards.cumulative_effect_card(
          dataclasses.replace(result, results={})
      )
    with self.assertRaisesRegex(ValueError, 'target_cpic'):
      analysis_cards.cumulative_effect_card(result, target_cpic=-1.0)
    with self.assertRaisesRegex(ValueError, 'Unknown cell'):
      analysis_cards.cumulative_effect_card(result, target_cpic={'cell1': 1.0})
    with self.assertRaisesRegex(ValueError, 'Unknown cell'):
      analysis_cards.cumulative_effect_card(
          dataclasses.replace(
              result, results={'cell_9': result.results['cell_1']}
          )
      )


if __name__ == '__main__':
  absltest.main()
