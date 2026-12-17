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

from collections.abc import Sequence
import csv
import dataclasses
import datetime
import itertools
import json
import math
import re
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from meridian_geox import api
from meridian_geox.visualizations import analysis_cards
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter
import pandas as pd


def _extract_chart_specs(html: str) -> dict[str, Any]:
  marker = '<script type="application/json" id="geox-specs">'
  return json.loads(html.split(marker)[1].split('</script>')[0])


def _week_labels(spec: dict[str, Any]) -> set[str]:
  """Hover labels of the chart layers with a weekly 'Week' tooltip."""
  labels = set()
  for layer in spec['layer']:
    tooltips = layer.get('encoding', {}).get('tooltip', [])
    if {'field': 'week_label', 'title': 'Week', 'type': 'nominal'} in tooltips:
      data = layer['data']
      rows = data.get('values') or spec['datasets'][data['name']]
      labels.update(row['week_label'] for row in rows)
  return labels


def _make_map_config(
    geos: list[str],
    *,
    region_name: str = 'United States',
    names: dict[str, str] | None = None,
    highlight_id: int | None = None,
) -> tuple[maps.MapConfig, dict[str, str]]:
  if region_name == 'Germany':
    coords = (
        (13.1, 52.3), (11.3, 48.0), (9.8, 53.4), (6.7, 50.8), (8.5, 50.0)
    )
  else:
    coords = (
        (-74.5, 40.5), (-118.5, 33.8), (-88.0, 41.5), (-122.5, 37.5),
        (-97.0, 32.5), (-85.8, 38.0),
    )
  polygons = [
      json.dumps({
          'type': 'Polygon',
          'coordinates': [
              [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1], [x, y]]
          ],
      })
      for x, y in (coords[i % len(coords)] for i in range(len(geos)))
  ]
  labels = {geo: f'{region_name} Geo {i + 1}' for i, geo in enumerate(geos)}
  if names:
    labels.update(names)
  table = pd.DataFrame({
      'location': geos,
      'geo_name': [labels[g] for g in geos],
      'geometry_geojson': polygons,
  })
  cfg, meta = maps.map_config_from_table(
      table, region_name=region_name, highlight_id=highlight_id
  )
  return cfg, dict(meta)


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
    # The card forwards the currency to both charts.
    specs = _extract_chart_specs(html)
    for chart_id, y_title in (
        ('counterfactual-fit-cell_1', 'Conversion value in treatment geos ($)'),
        ('counterfactual-gap-cell_1', 'Observed − counterfactual ($)'),
    ):
      self.assertIn(
          f'"title": "{y_title}"',
          json.dumps(specs[chart_id], ensure_ascii=False),
      )

  def test_count_mode_ignores_currency(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=600.0
    )
    specs = _extract_chart_specs(self._render_card(result, currency_symbol='$'))
    for chart_id, y_title in (
        ('counterfactual-fit-cell_1', 'Conversions in treatment geos'),
        ('counterfactual-gap-cell_1', 'Observed − counterfactual'),
    ):
      spec_json = json.dumps(specs[chart_id], ensure_ascii=False)
      self.assertIn(f'"title": "{y_title}"', spec_json)
      self.assertNotRegex(spec_json, r'\$\d')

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
        'Target CpIC $1.00 = 1.000 per $1',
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
            ' target CpIC implies.'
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

  def test_cumulative_interim_positive_stays_preliminary(self):
    interim = report_test_utils.make_analysis_result(
        self.single_design, observed_days=14, lift=3_000.0, half_width=400.0
    )
    html = self._render_cumulative_card(interim)
    self.assertEqual(
        _extract_chart_specs(html)['cumulative-lift-cell_1']['title']['text'],
        'Is the result conclusive yet?',
    )
    self.assertIn(
        'The band has stayed above zero since Mar 31: positive so far, though'
        ' preliminary until the planned test window completes.',
        html,
    )
    self.assertNotIn('effect is conclusive', html)

  def test_cumulative_interim_negative_stays_preliminary(self):
    interim = report_test_utils.make_analysis_result(
        self.single_design, observed_days=14, lift=-3_000.0, half_width=400.0
    )
    html = self._render_cumulative_card(interim)
    self.assertEqual(
        _extract_chart_specs(html)['cumulative-lift-cell_1']['title']['text'],
        'Is the result conclusive yet?',
    )
    self.assertIn(
        'The band has stayed below zero since Mar 31: negative so far, though'
        ' preliminary until the planned test window completes.',
        html,
    )
    self.assertNotIn('conclusively negative', html)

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

  def test_cumulative_inconclusive_efficiency_skips_target_verdict(self):
    # 200 ± 400 incremental conversions on 4,000 spend: the final iCPD band
    # runs from -0.05 to 0.15, so the 1.000 target gets no verdict.
    result = report_test_utils.make_analysis_result(
        self.single_design,
        observed_days=30,
        lift=200.0,
        half_width=400.0,
        icpd=0.05,
    )
    html = self._render_cumulative_card(result, currency_symbol='$')
    self.assertIn(
        '→ Cumulative iCPD is 0.050 per $1, but its band includes zero: the'
        ' efficiency is inconclusive.',
        html,
    )
    self.assertNotIn('that your target CpIC implies', html)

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

  def test_cumulative_weekly_takeaway_names_last_day_of_final_week(self):
    weekly_design = report_test_utils.make_design(
        self.geos,
        {'cell_1': self.geos[:2]},
        time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=4),
    )
    result = report_test_utils.make_analysis_result(
        weekly_design, observed_days=28, lift=200.0
    )
    # The final week starts on Apr 20 and runs through Apr 26.
    html = self._render_cumulative_card(result)
    self.assertIn(
        'The band includes zero on Apr 26: the cumulative effect is'
        ' inconclusive.',
        html,
    )
    # The hover on that point names the same week.
    self.assertIn(
        'Apr 20 – Apr 26, 2020',
        _week_labels(_extract_chart_specs(html)['cumulative-lift-cell_1']),
    )

  def test_cumulative_weekly_takeaway_shows_year_when_final_week_crosses_it(
      self,
  ):
    weekly_design = report_test_utils.make_design(
        self.geos,
        {'cell_1': self.geos[:2]},
        time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=4),
    )
    result = report_test_utils.make_analysis_result(
        weekly_design,
        observed_days=28,
        lift=200.0,
        test_start=pd.Timestamp('2020-12-08'),
    )
    # The final week starts on Dec 29, 2020 and runs through Jan 4, 2021.
    html = self._render_cumulative_card(result)
    self.assertIn(
        'The band includes zero on Jan 4, 2021: the cumulative effect is'
        ' inconclusive.',
        html,
    )
    self.assertIn(
        'Dec 29, 2020 – Jan 4, 2021',
        _week_labels(_extract_chart_specs(html)['cumulative-lift-cell_1']),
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

  def test_cumulative_unusable_icpd_omits_efficiency_chart(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0, icpd=2.0
    )
    zero = api.Estimate(0.0, -1.0, 1.0, 0.5, 0.5)
    zero_icpd = dataclasses.replace(
        result,
        results={
            'cell_1': dataclasses.replace(result.results['cell_1'], icpd=zero)
        },
    )
    # As in Card 1's "not estimable" iCPD row: an interval flipped across zero
    # (spend barely changed) or a zero iCPD has no efficiency to track.
    for name, unusable in (
        ('degenerate', report_test_utils.with_degenerate_icpd(result)),
        ('zero', zero_icpd),
    ):
      with self.subTest(name):
        _, blocks = self._cumulative_card(unusable, target_cpic=1.0)
        self.assertLen(blocks, 1)
        self.assertEqual(
            self._half_chart_id(blocks[0]), 'cumulative-lift-cell_1'
        )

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
        '→ Cumulative iCPD is 2.000 per $1.', html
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
        ' CpIC implies.',
        html,
    )
    self.assertIn(
        '→ Cumulative iCPD is 2.000 per $1.', html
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
        '→ Cumulative iCPD is 0.0004 per $1.',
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
    self.assertIn('Target CpIC 0.25 = 4.00 per $1', icpd_json)
    self.assertIn('Incremental conversion value per $1', icpd_json)
    self.assertIn(
        '→ The band has stayed above zero since Dec 15, 2020: the cumulative'
        ' effect is conclusive.',
        html,
    )
    self.assertIn(
        '→ Cumulative iCPD is 4.50 per $1, at or above the 4.00 that your'
        ' target CpIC implies.',
        html,
    )

  def test_cumulative_value_mode_below_and_without_target(self):
    result = report_test_utils.make_analysis_result(
        self.single_design, observed_days=30, lift=3_000.0, icpd=3.2
    )
    self.assertIn(
        '→ Cumulative iCPD is 3.20 per unit spend, below the 4.00 that your'
        ' target CpIC implies.',
        self._render_cumulative_card(
            result, target_cpic=0.25, response_is_value=True
        ),
    )
    self.assertIn(
        '→ Cumulative iCPD is 3.20 per unit spend.',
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


class RegionsSplitCardTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geos = report_test_utils.locations(6)
    self.single_design = report_test_utils.make_design(
        self.geos, {'cell_1': self.geos[:2]}
    )

  def _render_regions_card(
      self, result: api.AnalysisResult, **kwargs: Any
  ) -> str:
    summarizer = summarizer_base.BaseSummarizer(
        geo_metadata=kwargs.get('geo_metadata'),
        map_config=kwargs.get('map_config'),
    )
    return summarizer._render_html(
        title='GeoX experiment analysis',
        subtitle='',
        chips=[summarizer._experiment_type_chip(result.analysis_config.design)],
        cards=[analysis_cards.regions_split_card(result, **kwargs)],
    )

  def _map_and_legend(
      self, blocks: tuple[formatter.Spec, ...]
  ) -> tuple[formatter.ChartSpec, formatter.LegendSpec]:
    row = blocks[1]
    assert isinstance(row, formatter.RowSpec)
    map_spec, legend = row.specs
    assert isinstance(map_spec, formatter.ChartSpec)
    assert isinstance(legend, formatter.LegendSpec)
    return map_spec, legend

  def test_single_cell_us_map_with_exclusions_and_outliers(self):
    design = dataclasses.replace(
        report_test_utils.make_design(self.geos[:5], {'cell_1': self.geos[:2]}),
        excluded_geos={self.geos[5]},
    )
    us_names = dict(zip(self.geos, (
        'New York, NY', 'Los Angeles, CA', 'Chicago, IL',
        'San Francisco, CA', 'Dallas, TX', 'Louisville, KY',
    )))
    map_config, metadata = _make_map_config(self.geos, names=us_names)
    data = report_test_utils.make_data(
        self.geos, n_days=120, include_metrics=True
    )
    result = report_test_utils.make_analysis_result(
        design, observed_days=30,
        outlier_dates=[pd.Timestamp('2020-02-10')], exclude_outlier_dates=True,
    )
    card_spec, _ = analysis_cards.regions_split_card(
        result, data=data, geo_metadata=metadata, map_config=map_config
    )
    self.assertEqual(
        card_spec, formatter.CardSpec(id='geos', title='Regions split')
    )

    html = self._render_regions_card(
        result, data=data, geo_metadata=metadata, map_config=map_config
    )
    specs = _extract_chart_specs(html)
    self.assertCountEqual(specs.keys(), ['geos-map'])
    self.assertEqual(specs['geos-map']['projection']['type'], 'albersUsa')
    self.assertEqual(html.count('id="geox-resource-'), 1)
    self.assertLess(
        html.index('Excluded geos: Louisville, KY'),
        html.index('Excluded dates: 2020-02-10'),
    )
    for snippet in (
        'Regions split',
        'Hover a region for its group and pretest conversions.',
        (
            'Outlier dates flagged by analysis data quality checks (excluded'
            ' automatically): 2020-02-10'
        ),
        (
            '→ Treatment: 2 geos with 28% of pretest conversions (largest,'
            ' Los Angeles, CA, is 52% of the group); 3 control geos.'
        ),
    ):
      self.assertIn(snippet, html)

  def test_multicell_mercator_clean_run(self):
    design = dataclasses.replace(
        report_test_utils.make_design(
            self.geos[:5],
            {'cell_1': self.geos[:2], 'cell_2': self.geos[2:4]},
            experiment_types={
                'cell_1': api.ExperimentType.GO_DARK,
                'cell_2': api.ExperimentType.HEAVY_UP,
            },
        ),
        excluded_geos={self.geos[5]},
    )
    de_names = dict(zip(self.geos, (
        'Berlin', 'Munich', 'Hamburg', 'Cologne', 'Frankfurt', 'Stuttgart',
    )))
    map_config, metadata = _make_map_config(
        self.geos, region_name='Germany', names=de_names, highlight_id=276
    )
    data = report_test_utils.make_data(
        self.geos, n_days=120, cells=2, include_metrics=True
    )
    result = report_test_utils.make_analysis_result(design, observed_days=30)
    html = self._render_regions_card(
        result, data=data, geo_metadata=metadata, map_config=map_config
    )
    self.assertNotIn('class="warning-text"', html)
    map_json = _extract_chart_specs(html)['geos-map']
    self.assertEqual(map_json['projection']['type'], 'mercator')
    self.assertEqual(
        map_json['layer'][1]['transform'][0]['filter'], 'datum.id == "276"'
    )
    for snippet in (
        'per treatment group',
        'Treatment 1 · ads paused',
        'Treatment 2 · spend increased',
        '→ Treatment 1: 2 geos with 28%',
    ):
      self.assertIn(snippet, html)

  def test_filters_out_test_and_excluded_dates(self):
    geos = self.geos[:4]
    design = report_test_utils.make_design(geos, {'cell_1': geos[:1]})
    map_config, metadata = _make_map_config(geos)
    data = report_test_utils.make_data(geos, n_days=127, include_metrics=True)
    data[api.CONVERSIONS] = 100.0
    excluded_pretest = pd.Timestamp('2020-02-01')
    spike_mask = (data[api.LOCATION] == geos[0]) & (
        (data[api.DATE] == excluded_pretest)
        | (data[api.DATE] >= pd.Timestamp('2020-03-25'))
    )
    data.loc[spike_mask, api.CONVERSIONS] = 10_000.0

    base_result = report_test_utils.make_analysis_result(
        design, observed_days=37, excluded_dates=[excluded_pretest]
    )
    result = dataclasses.replace(
        base_result,
        analysis_config=dataclasses.replace(
            base_result.analysis_config,
            pretest_end_date=pd.Timestamp('2020-03-20'),
        ),
    )
    _, blocks = analysis_cards.regions_split_card(
        result, data=data, geo_metadata=metadata, map_config=map_config
    )
    map_spec, legend = self._map_and_legend(blocks)
    chart_dict = json.loads(map_spec.chart_json)
    dataset = chart_dict['datasets'][next(iter(chart_dict['datasets']))]
    self.assertEqual(
        {r['location']: r['total_conversions'] for r in dataset},
        {geo: 7_900.0 for geo in geos},
    )
    self.assertEqual(legend.items[0].share, '25%')

    # Spend-only `data` override falls back to `design.data`.
    pretest_only = data[data[api.DATE] <= pd.Timestamp('2020-03-20')].copy()
    fb_result = dataclasses.replace(
        result,
        analysis_config=dataclasses.replace(
            result.analysis_config,
            design=dataclasses.replace(design, data=pretest_only),
        ),
    )
    _, fb_blocks = analysis_cards.regions_split_card(
        fb_result,
        data=data[[api.DATE, api.LOCATION, api.SPEND]].copy(),
        geo_metadata=metadata,
        map_config=map_config,
    )
    fb_map, fb_legend = self._map_and_legend(fb_blocks)
    self.assertEqual(fb_legend.items[0].share, '25%')
    self.assertIn('with 25% of pretest conversions', fb_map.description or '')

  def test_caller_data_keeps_design_only_excluded_dates(self):
    geos = self.geos[:4]
    design_only_excluded = pd.Timestamp('2020-02-02')
    data = report_test_utils.make_data(geos, n_days=120, include_metrics=True)
    data[api.CONVERSIONS] = 100.0
    data.loc[
        (data[api.LOCATION] == geos[0])
        & (data[api.DATE] == design_only_excluded),
        api.CONVERSIONS,
    ] = 27_100.0
    pretest_only = data[data[api.DATE] < pd.Timestamp('2020-03-31')].copy()
    design = dataclasses.replace(
        report_test_utils.make_design(
            geos, {'cell_1': geos[:1]}, data=pretest_only
        ),
        excluded_dates={design_only_excluded},
    )
    map_config, metadata = _make_map_config(geos)
    result = report_test_utils.make_analysis_result(design, observed_days=30)

    _, blocks = analysis_cards.regions_split_card(
        result, data=data, geo_metadata=metadata, map_config=map_config
    )
    map_spec, legend = self._map_and_legend(blocks)
    self.assertEqual(legend.items[0].share, '57%')
    self.assertIn('with 57% of pretest conversions', map_spec.description or '')

    # Without caller data, fallback to design.data honors design.excluded_dates.
    _, fallback_blocks = analysis_cards.regions_split_card(
        result, geo_metadata=metadata, map_config=map_config
    )
    fb_map, fb_legend = self._map_and_legend(fallback_blocks)
    self.assertEqual(fb_legend.items[0].share, '25%')
    self.assertIn('with 25% of pretest conversions', fb_map.description or '')

  @parameterized.named_parameters(
      (
          'auto_excluded_outlier',
          (),
          (5,),
          True,
          True,
          ('Excluded geos: Louisville, KY', 'Excluded dates: 2020-02-14'),
          (
              'Outlier dates flagged by analysis data quality checks (excluded'
              ' automatically): 2020-02-14'
          ),
          ['Louisville, KY'],
      ),
      ('assigned_geo_collision', (), (0, 2), False, True, (), None, []),
      (
          'flagged_only_outlier',
          (),
          (),
          True,
          False,
          (),
          (
              'Outlier dates flagged by analysis data quality checks (not'
              ' excluded from analysis): 2020-02-14'
          ),
          [],
      ),
      (
          'merged_design_and_result_excluded',
          (4,),
          (5,),
          False,
          True,
          ('Excluded geos: Louisville, KY, Nashville, TN',),
          None,
          ['Louisville, KY', 'Nashville, TN'],
      ),
  )
  def test_outlier_and_excluded_dates_banners(
      self,
      design_excluded_idx: tuple[int, ...],
      result_excluded_idx: tuple[int, ...],
      with_outlier: bool,
      exclude_outlier_dates: bool,
      expected_infos: tuple[str, ...],
      expected_warning: str | None,
      expected_excluded_names: list[str],
  ):
    active_end = 4 if design_excluded_idx else 5
    design = dataclasses.replace(
        report_test_utils.make_design(
            self.geos[:active_end], {'cell_1': self.geos[:2]}
        ),
        excluded_geos={self.geos[i] for i in design_excluded_idx},
    )
    map_config, metadata = _make_map_config(
        self.geos,
        names={self.geos[4]: 'Nashville, TN', self.geos[5]: 'Louisville, KY'},
    )
    result = report_test_utils.make_analysis_result(
        design,
        observed_days=30,
        outlier_dates=[pd.Timestamp('2020-02-14')] if with_outlier else None,
        exclude_outlier_dates=exclude_outlier_dates,
        excluded_geos=[self.geos[i] for i in result_excluded_idx],
    )
    _, blocks = analysis_cards.regions_split_card(
        result, geo_metadata=metadata, map_config=map_config
    )
    map_spec, legend = self._map_and_legend(blocks)
    self.assertEqual(tuple(map_spec.infos or ()), expected_infos)
    if expected_warning:
      self.assertEqual(list(map_spec.warnings or ()), [expected_warning])
    else:
      self.assertIsNone(map_spec.warnings)
    excluded = [item for item in legend.items if item.title == 'Excluded']
    if expected_excluded_names:
      self.assertLen(excluded, 1)
      self.assertEqual(excluded[0].names, ', '.join(expected_excluded_names))
    else:
      self.assertEmpty(excluded)

  def test_no_map_fallback(self):
    design = dataclasses.replace(
        report_test_utils.make_design(self.geos[:5], {'cell_1': self.geos[:2]}),
        excluded_geos={self.geos[5]},
    )
    data = report_test_utils.make_data(
        self.geos, n_days=120, include_metrics=True
    )
    result = report_test_utils.make_analysis_result(
        design, observed_days=30,
        outlier_dates=[pd.Timestamp('2020-02-10')], exclude_outlier_dates=True,
    )
    _, blocks = analysis_cards.regions_split_card(
        result, data=data, geo_metadata={self.geos[5]: 'Louisville, KY'}
    )
    assert isinstance(blocks[0], formatter.CalloutSpec)
    self.assertNotIn('Hover a region', blocks[0].text)
    self.assertIsInstance(blocks[1], formatter.CalloutSpec)
    self.assertEqual(
        blocks[2:5],
        (
            formatter.CalloutSpec(
                (
                    'Outlier dates flagged by analysis data quality checks'
                    ' (excluded automatically): 2020-02-10'
                ),
                tone='warning',
            ),
            formatter.TextSpec('Excluded geos: Louisville, KY', detail=True),
            formatter.TextSpec('Excluded dates: 2020-02-10', detail=True),
        ),
    )
    self.assertIsInstance(blocks[5], formatter.LegendSpec)
    self.assertIsInstance(blocks[6], formatter.TextSpec)
    assert isinstance(blocks[6], formatter.TextSpec)
    self.assertTrue(blocks[6].takeaway)
    html = self._render_regions_card(
        result, data=data, geo_metadata={self.geos[5]: 'Louisville, KY'}
    )
    self.assertEqual(_extract_chart_specs(html), {})
    self.assertIn('Map boundaries not configured', html)
    self.assertIn(
        '<p class="geox-takeaway" data-report-view="all_views">→ ', html
    )

  def test_partial_boundary_coverage_stacks_warnings(self):
    geos = self.geos[:4]
    design = report_test_utils.make_design(geos, {'cell_1': geos[:2]})
    map_config, metadata = _make_map_config(geos[:3])
    metadata[geos[3]] = 'San Francisco, CA'
    result = report_test_utils.make_analysis_result(
        design,
        observed_days=30,
        outlier_dates=[pd.Timestamp('2020-02-10')],
        exclude_outlier_dates=True,
    )
    html = self._render_regions_card(
        result, geo_metadata=metadata, map_config=map_config
    )
    self.assertEqual(html.count('<warnings>'), 2)
    self.assertLess(
        html.index(f'San Francisco, CA ({geos[3]}).'),
        html.index('2020-02-10'),
    )

  def test_value_mode(self):
    geos = self.geos[:4]
    design = report_test_utils.make_design(geos, {'cell_1': geos[:2]})
    map_config, metadata = _make_map_config(geos)
    data = report_test_utils.make_data(geos, n_days=120, include_metrics=True)
    result = report_test_utils.make_analysis_result(design, observed_days=30)
    html = self._render_regions_card(
        result,
        data=data,
        geo_metadata=metadata,
        map_config=map_config,
        response_is_value=True,
        currency_symbol='$',
    )
    card_html = html.split('<card id="geos"')[1].split('</card>')[0]
    self.assertNotIn('conversions', card_html.lower())
    for snippet in (
        'Hover a region for its group and pretest conversion value.',
        '% of conversion value',
        'of pretest conversion value',
    ):
      self.assertIn(snippet, card_html)
    self.assertIn(
        'Pretest conversion value',
        json.dumps(_extract_chart_specs(html)['geos-map']),
    )
    # The card forwards the currency to the map tooltips.
    self.assertIn(
        '"total_label": "$', json.dumps(_extract_chart_specs(html)['geos-map'])
    )

  @parameterized.named_parameters(
      ('sdid_no_data', api.Methodology.SDID, 'none', 'SDID estimates'),
      ('test_only_data', api.Methodology.SDID, 'test_only', 'SDID estimates'),
      (
          'mismatched_location_data',
          api.Methodology.SDID,
          'mismatched',
          'SDID estimates',
      ),
      (
          'missing_design_config',
          None,
          'none',
          'The experiment estimates one pooled effect',
      ),
  )
  def test_sdid_and_missing_design_config(
      self,
      methodology: api.Methodology | None,
      data_mode: str,
      expected_subject: str,
  ):
    geos = self.geos[:4]
    base_cfg = self.single_design.design_config
    assert base_cfg is not None
    design = dataclasses.replace(
        report_test_utils.make_design(geos, {'cell_1': geos[:2]}),
        design_config=(
            dataclasses.replace(base_cfg, methodology=methodology)
            if methodology is not None
            else None
        ),
        data=(
            report_test_utils.make_data(geos, n_days=90, include_metrics=True)
            if data_mode != 'none'
            else None
        ),
    )
    map_config, metadata = _make_map_config(geos)
    base_result = report_test_utils.make_analysis_result(
        dataclasses.replace(design, design_config=base_cfg), observed_days=30
    )
    result = dataclasses.replace(
        base_result,
        analysis_config=dataclasses.replace(
            base_result.analysis_config, design=design
        ),
    )
    start = result.analysis_config.analysis_start_date
    override = None
    if data_mode == 'test_only':
      full = report_test_utils.make_analysis_data(design, observed_days=30)
      override = full[full[api.DATE] >= start].copy()
    elif data_mode == 'mismatched':
      override = pd.DataFrame([{
          api.DATE: start - pd.Timedelta(days=1),
          api.LOCATION: '999999',
          api.CONVERSIONS: 100.0,
      }])
    _, blocks = analysis_cards.regions_split_card(
        result, data=override, geo_metadata=metadata, map_config=map_config
    )
    intro = blocks[0]
    assert isinstance(intro, formatter.CalloutSpec)
    self.assertIn(expected_subject, intro.text)
    self.assertIn('Hover a region for its group.', intro.text)
    map_spec, legend = self._map_and_legend(blocks)
    self.assertTrue(all(item.share == 'n/a' for item in legend.items))
    self.assertNotIn('of pretest conversions', map_spec.description or '')

  def test_report_view_and_validation(self):
    geos = self.geos[:4]
    design = dataclasses.replace(
        report_test_utils.make_design(geos, {'cell_1': geos[:2]}),
        excluded_geos={self.geos[4]},
    )
    map_config, metadata = _make_map_config(self.geos[:5])
    result = report_test_utils.make_analysis_result(
        design,
        observed_days=30,
        outlier_dates=[pd.Timestamp('2020-02-10')],
        exclude_outlier_dates=True,
    )
    for view in ('all_views', 'full_only', 'executive_only'):
      for cfg in (map_config, None):
        card_spec, blocks = analysis_cards.regions_split_card(
            result, geo_metadata=metadata, map_config=cfg, report_view=view
        )
        self.assertEqual(card_spec.report_view, view)
        for block in blocks:
          self.assertEqual(block.report_view, view)
          if isinstance(block, formatter.RowSpec):
            for child in block.specs:
              assert child is not None
              self.assertEqual(child.report_view, view)

    with self.assertRaisesRegex(ValueError, 'non-empty results'):
      analysis_cards.regions_split_card(dataclasses.replace(result, results={}))
    with self.assertRaisesRegex(ValueError, 'Unknown cell'):
      analysis_cards.regions_split_card(
          dataclasses.replace(
              result, results={'cell_9': result.results['cell_1']}
          )
      )


_ICPD = report_text.AnalysisText().icpd_metric
_GO_DARK_HEAVY_UP = {
    'cell_1': api.ExperimentType.GO_DARK,
    'cell_2': api.ExperimentType.HEAVY_UP,
}


def _stats(blocks: Sequence[formatter.Spec]) -> list[formatter.StatsSpec]:
  """Tiles of all stats sections in `blocks`, in order."""
  sections = [b for b in blocks if isinstance(b, formatter.StatsSectionSpec)]
  return list(itertools.chain.from_iterable(b.stats for b in sections))


def _analysis_result(design: api.Design, **kwargs: Any) -> api.AnalysisResult:
  """A result whose iCPD is 0.5 per unit of spend, signed like the lift."""
  lift = kwargs.get('lift', 1_000.0)
  kwargs.setdefault('icpd', math.copysign(0.5, lift) if lift else None)
  return report_test_utils.make_analysis_result(design, **kwargs)


class ExecutiveSummaryCardTest(absltest.TestCase):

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
        response_is_value, '$', target_cpic=goals.target_cpic,
        period_unit=(
            'week' if report_data.analysis_window(result).is_weekly else 'day'
        ),
    )
    card = analysis_cards.executive_summary_card(
        result,
        report_data.cell_readouts(result, data),
        text=text,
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
        _analysis_result(self.design),
        data=report_test_utils.make_analysis_data(self.design),
    )
    for expected in (
        ('Test objective: Measure incremental conversions from a 30-day'
         ' holdback test (Mar 31 – Apr 29, 2020 + 7-day cooldown) across 3'
         ' treatment and 7 control regions.'),
        ('Your Holdback campaign drove ~1.0k incremental conversions, at 0.500'
         ' conversions per $1'),
        ('Suggested next step: iCPD (0.500 per $1) is below your target CpIC'
         ' $1.00 (1.000 per $1). Use these findings and confidence intervals to'
         ' inform future budget decisions and MMM calibration. Learn more'),
        ('Did it drive extra conversions? YES A statistically significant lift'
         ' in conversions.'),
        'Extra conversions 1.0k 90% CI: 600 – 1.4k over 37 analysed days',
        'Lift 3.3% 90% CI: 2.0% – 4.7% vs. expected without the change',
        ('Extra conversions per $1 0.500 90% CI: 0.300 – 0.700 below your'
         ' 1.000 target'),
        'Campaign spend (implied) $2.0k implied by the estimates, no interval',
        'iCPD = incremental conversions ÷ campaign spend.',
        ('ℹ Observed spend during the test ℹ Treatment daily spend rose +50%'
         ' vs. pretest while control stayed flat. Observed from input spend'
         ' data; verify against your original test plan.'),
        ('Estimates (90% CI in brackets) Show confidence intervals and'
         ' p-values'),
        'Key metrics first. Download CSV',
        'Metric Estimate p-value',
        'Lift 3.33% [2.00%, 4.67%] 0.010',
        f'{_ICPD} 0.500 [0.300, 0.700] 0.010',
        ('Includes ~811 extra conversions during the 30-day test (90% CI: 451'
         ' – 1.2k) and ~189 delayed conversions captured in the 7-day'
         ' cooldown'),
    ):
      self.assertIn(expected, text)
    self.assertIn('How many extra conversions did the campaign drive?', html)
    self.assertEqual(html.count('<stats-section'), 2)  # v3: 3 + 2 tiles.
    # style.css colours card 1 by these tones (YES: banner and verdict tile;
    # the iCPD below the target: its detail line).
    self.assertIn('geox-callout geox-tone-success', html)
    self.assertIn('<stats class="geox-tone-success">', html)
    self.assertIn('<stats-detail class="geox-detail-tone-error">', html)
    # Bold 'iCPD' (the callout title) and the unverified note as a detail.
    self.assertIn('<div class="geox-callout-title">iCPD</div>', html)
    self.assertNotIn('iCPA', text)
    self.assertIn('<p class="geox-detail">Observed from input spend data', html)

  def test_executive_icpd_edge_cases(self):
    result = _analysis_result(self.design)
    text, _ = self._executive(report_test_utils.with_degenerate_icpd(result))
    self.assertIn(f'{_ICPD} — not estimable 0.500', text)
    self.assertNotIn('iCPA', text)
    icpd = api.Estimate(0.5, 0.3, math.inf, 0.1, 0.01)  # One-sided test.
    text, _ = self._executive(dataclasses.replace(result, results={
        c: dataclasses.replace(m, icpd=icpd) for c, m in result.results.items()
    }))
    self.assertIn(f'{_ICPD} 0.500 [0.300, ∞] 0.010', text)
    self.assertIn('Extra conversions per $1 0.500 90% CI: at least 0.300', text)

  def test_executive_needs_review(self):
    text, _ = self._executive(_analysis_result(
        self.design, lift=-1_000, half_width=100
    ))
    self.assertIn(
        'Needs review · your Holdback campaign showed a statistically'
        ' significant decrease of ~1.0k conversions', text
    )
    self.assertIn('NEEDS REVIEW A statistically significant decrease', text)
    # A significant decrease has a negative usable iCPD: the table shows it,
    # the tile waits for a significant lift.
    self.assertIn('Extra conversions per $1 — needs a significant lift', text)
    self.assertIn('iCPD = incremental conversions ÷ campaign spend.', text)
    self.assertIn(f'{_ICPD} −0.500 [', text)

  def test_executive_too_early(self):
    text, _ = self._executive(
        _analysis_result(self.design, observed_days=14)
    )
    for expected in (
        '(Mar 31 – Apr 29, 2020; interim readout, day 14 of 30)',
        ('Too early to call · ~1.0k estimated incremental conversions so far,'
         ' at 0.500 conversions per $1'),
        ('Suggested next step: Wait until the planned test end (2020-04-29)'
         ' and re-run analyze() before making budget decisions or calibrating'
         ' your MMM. Results cover 14 of 30 planned test days and may change.'),
        'TOO EARLY Day 14 of 30: a significant lift so far.',
        ('The analysis window covers 14 of the 30 planned test days. Re-run'
         ' analyze() with analysis_end_date on or after 2020-04-29 for the'
         ' full result.'),
    ):
      self.assertIn(expected, text)

  def test_executive_no_lift(self):
    text, _ = self._executive(_analysis_result(
        self.design, lift=100, half_width=400
    ))
    for expected in (
        ('No statistically significant incremental conversions detected for'
         ' your Holdback campaign'),
        ('The estimated effect is not statistically significant, so the data'
         ' are consistent with no effect. Lifts larger than about 1.7% are'
         ' unlikely (the top of the 90% CI); smaller effects cannot be ruled'
         ' out. Suggested next step: Use this bound to inform future budget'
         ' decisions, or plan a larger spend change, longer test, or more'
         ' treatment regions to detect smaller effects.'),
        'NO No statistically significant effect.',
        '90% CI: −300 – 500 not statistically significant',
        'Extra conversions per $1 — needs a significant lift',
        'No spend data was passed',
    ):
      self.assertIn(expected, text)

  def test_executive_no_lift_negative_icpd(self):
    neg_result = _analysis_result(
        self.design, lift=-100, half_width=400, icpd=-1.14
    )
    readouts = report_data.cell_readouts(neg_result)
    self.assertIsNotNone(readouts[0].efficiency)
    text_helper = report_text.AnalysisText(currency_symbol='$')
    _, blocks = analysis_cards.executive_summary_card(
        neg_result, readouts, text=text_helper
    )
    stats = _stats(blocks)
    self.assertLen(stats, 5)
    self.assertEqual(
        (stats[3].title, stats[3].stat, stats[3].detail),
        ('Extra conversions per $1', '—', 'needs a significant lift'),
    )
    rendered, html = self._executive(neg_result)
    self.assertIn('Extra conversions per $1 — needs a significant lift',
                  rendered)
    self.assertIn('iCPD = incremental conversions ÷ campaign spend.', rendered)
    self.assertEqual(html.count('<stats-section'), 2)
    (table,) = [b for b in blocks if isinstance(b, formatter.TableSpec)]
    self.assertEqual(
        list(table.row_values[0][:2]), [_ICPD, '−1.140 [−5.700, 3.420]']
    )
    (buttons,) = [b for b in blocks if isinstance(b, formatter.ButtonsSpec)]
    csv_metrics = [
        row['metric']
        for row in csv.DictReader(buttons.buttons[0].payload.splitlines())
    ]
    self.assertEqual(csv_metrics[:3], ['icpd', 'incremental', 'lift'])

  def test_executive_significant_lift_negative_icpd(self):
    # A lift while spend fell: the tile shows the negative iCPD.
    result = _analysis_result(self.design, icpd=-0.5)
    (readout,) = readouts = report_data.cell_readouts(result)
    self.assertTrue(readout.significant)
    _, blocks = analysis_cards.executive_summary_card(
        result, readouts, text=report_text.AnalysisText(currency_symbol='$')
    )
    stats = _stats(blocks)
    self.assertEqual(stats[0].stat, 'YES')
    self.assertEqual(
        (stats[3].title, stats[3].stat, stats[3].note, stats[3].detail),
        ('Extra conversions per $1', '−0.500', '90% CI: −0.900 – −0.100',
         'iCPD'),
    )
    rendered, _ = self._executive(result)
    self.assertIn('iCPD = incremental conversions ÷ campaign spend.', rendered)
    self.assertNotIn('needs a significant lift', rendered)
    (table,) = [b for b in blocks if isinstance(b, formatter.TableSpec)]
    self.assertEqual(
        list(table.row_values[0][:2]), [_ICPD, '−0.500 [−0.900, −0.100]']
    )

  def test_one_icpd_row_first_and_no_icpa(self):
    for result in (
        _analysis_result(self.design),
        _analysis_result(self.design, lift=100, half_width=400),
        _analysis_result(self.design, lift=-100, half_width=400, icpd=-1.14),
        _analysis_result(self.design, icpd=-0.5),
    ):
      _, blocks = analysis_cards.executive_summary_card(
          result,
          report_data.cell_readouts(result),
          text=report_text.AnalysisText(currency_symbol='$', target_cpic=1.0),
      )
      (table,) = [b for b in blocks if isinstance(b, formatter.TableSpec)]
      names = [str(row[0]) for row in table.row_values]
      self.assertEqual(names[0], _ICPD)
      self.assertEqual(sum(n.startswith('iCPD (') for n in names), 1)
      self.assertFalse([n for n in names if 'iCPA' in n])

  def test_executive_no_icpd_tile_without_usable_icpd(self):
    for omitted in (
        _analysis_result(self.design, lift=-100, half_width=400, icpd=None),
        report_test_utils.with_degenerate_icpd(
            _analysis_result(self.design, lift=-100, half_width=400)
        ),
    ):
      omitted_text, _ = self._executive(omitted)
      self.assertNotIn('Extra conversions per $1', omitted_text)
      self.assertNotIn('iCPD = incremental', omitted_text)

  def test_non_significant_and_negative_icpd_in_both_modes(self):
    not_significant = _analysis_result(self.design, lift=100, half_width=400)
    negative = _analysis_result(self.design, icpd=-0.5)
    for is_value, kpi, expected in (
        (False, 'conversions',
         ['0.500 [−1.500, 2.500]', '−0.500', '−0.500 [−0.900, −0.100]']),
        (True, 'conversion value',
         ['0.50 [−1.50, 2.50]', '−0.50', '−0.50 [−0.90, −0.10]']),
    ):
      text = report_text.AnalysisText(is_value, '$', target_cpic=1.0)
      tile = f'Extra {kpi} per $1'
      shown = []
      for result in (not_significant, negative):
        _, blocks = analysis_cards.executive_summary_card(
            result, report_data.cell_readouts(result), text=text
        )
        (table,) = [b for b in blocks if isinstance(b, formatter.TableSpec)]
        self.assertEqual(table.row_values[0][0], text.icpd_metric)
        (stats,) = [s for s in _stats(blocks) if s.title == tile]
        shown += [table.row_values[0][1], stats.stat, stats.detail]
      with self.subTest(is_value=is_value):
        # Not significant: the table keeps the iCPD, the tile waits for a
        # significant lift. Negative: both show it, below the target.
        self.assertEqual(shown, [
            expected[0], '—', 'needs a significant lift',
            expected[2], expected[1],
            f'below your {"1.00" if is_value else "1.000"} target',
        ])

  def test_executive_multicell(self):
    geos = report_test_utils.locations(10)
    design = report_test_utils.make_design(
        geos, {'cell_1': geos[:2], 'cell_2': geos[2:4]}, _GO_DARK_HEAVY_UP,
        target_budget=None,
    )
    result = _analysis_result(design)
    text, html = self._executive(
        result, data=report_test_utils.make_analysis_data(design)
    )
    for expected in (
        'from a 30-day 2-cell geo test',
        ('Treatment 1 ads drove ~1.0k incremental conversions, 0.500 iCPD;'
         ' Treatment 2 drove ~1.0k incremental conversions, 0.500 iCPD'),
        ('Suggested next step: Compare each cell’s incremental efficiency'
         ' against your targets'),
        'Treatment 1: extra conversions? YES',
        ('Treatment 1: Lift 3.3% 90% CI: 2.0% – 4.7% share of treatment-geo'
         ' conversions driven by ads'),
        ('Treatment 2: Lift 3.3% 90% CI: 2.0% – 4.7% vs. expected without the'
         ' change'),
        ('✓ Treatment 1: Treatment daily spend fell 100% vs. pretest while'
         ' control stayed flat (planned 100% reduction).'),
        ('✓ Treatment 2: Treatment daily spend changed +100% vs. pretest'
         ' while control stayed flat (planned +100%).'),
        'Cell Metric Estimate p-value',
    ):
      self.assertIn(expected, text)
    self.assertRegex(html, r'campaign drive\? (—|\\u2014) Treatment 2')
    # One row of five tiles per cell.
    sections = re.findall(r'<stats-section.*?</stats-section>', html, re.S)
    self.assertEqual([s.count('<stats ') for s in sections], [5, 5])
    issue_geo = sorted(design.designs['cell_1'].treatment_geos)[0]
    text, html = self._executive(result, report_test_utils.make_analysis_data(
        design, spend_issue_geo=issue_geo
    ))
    # A YES with a spend anomaly gets the amber (warning) banner.
    self.assertIn('geox-callout geox-tone-warning', html)
    for expected in (
        ('MMM calibration. ⚠ Observed spend anomaly in Treatment 1; review'
         ' &#34;Observed spend during the test&#34; below before acting on'
         ' this.'),
        ('YES A statistically significant lift in conversions. ⚠ Observed'
         ' spend anomaly (see below).'),
        '⚠ Observed spend during the test',
        '⚠ Treatment 1: Treatment daily spend fell',
        f'overall, but some treatment geos kept spending. ⚠ 1 treatment geo'
        f' kept spending: {issue_geo}.',
    ):
      self.assertIn(expected, text)

  def test_executive_value(self):
    result = _analysis_result(self.design)
    text, _ = self._executive(result, response_is_value=True)
    for expected in (
        'Measure incremental conversion value',
        ('Your Holdback campaign drove ~$1.0k incremental conversion value, at'
         ' 0.50 conversion value per $1'),
        ('Extra conversion value per $1 0.50 90% CI: 0.30 – 0.70 below your'
         ' 1.00 target'),
        'iCPD = incremental conversion value ÷ campaign spend.',
        ('iCPD (incremental conversion value per unit of spend) 0.50 [0.30,'
         ' 0.70] 0.010'),
    ):
      self.assertIn(expected, text)

    self.assertIn('Incremental conversion value $1,000 [$600, $1,400]', text)
    self.assertEqual(text.count('iCPD (incremental'), 1)
    self.assertNotIn('iROAS', text)
    self.assertNotIn('iCPA', text)
    self.assertIn('Conversion value in treatment geos', _)

  def test_estimates_table_csv_and_target(self):
    result = _analysis_result(self.design)
    bau = api.DescriptiveMetrics(estimated_bau_spend=5_000.0)
    result = dataclasses.replace(result, results={
        cell: dataclasses.replace(metrics, descriptive_metrics=bau)
        for cell, metrics in result.results.items()
    })
    (r,) = readouts = report_data.cell_readouts(result)
    text = report_text.AnalysisText(currency_symbol='$', target_cpic=1.5)
    _, blocks = analysis_cards.executive_summary_card(
        result, readouts, text=text
    )
    (table,) = [b for b in blocks if isinstance(b, formatter.TableSpec)]
    (buttons,) = [b for b in blocks if isinstance(b, formatter.ButtonsSpec)]
    self.assertEqual((table.report_view, buttons.report_view),
                     ('full_only', 'full_only'))
    fmt = report_text.format_number
    self.assertEqual([list(row) for row in table.row_values], [
        [_ICPD, '0.500 [0.300, 0.700]', '0.010'],
        ['Incremental conversions', '1,000 [600, 1,400]', '0.010'],
        ['Lift', '3.33% [2.00%, 4.67%]', '0.010'],
        ['Campaign spend', '$2.0k', '—'],
        ['Observed conversions (treatment geos)', fmt(r.observed_total), '—'],
        ['Counterfactual conversions', fmt(r.counterfactual_total), '—'],
        ['Estimated BAU spend (treatment + control geos)', '$5.0k', '—'],
    ])
    rows = list(csv.DictReader(buttons.buttons[0].payload.splitlines()))
    self.assertEqual(
        list(rows[0]), ['cell', 'metric', 'estimate', 'lower', 'upper',
                        'p_value'],
    )
    by_metric = {row['metric']: row for row in rows}
    self.assertEqual(
        [float(by_metric['incremental'][k])
         for k in ('estimate', 'lower', 'upper', 'p_value')],
        [1_000.0, 600.0, 1_400.0, 0.01],
    )
    self.assertEqual(float(by_metric['estimated_bau_spend']['estimate']), 5e3)
    self.assertEqual(
        [row['metric'] for row in rows][:3],
        ['icpd', 'incremental', 'lift'],
    )
    self.assertEqual(
        [float(by_metric['icpd'][k]) for k in ('estimate', 'lower', 'upper')],
        [0.5, 0.3, 0.7],
    )
    # The explicit target: the iCPD is below its 1 / 1.5 target (error tone
    # colours the line).
    stats = _stats(blocks)
    efficiency = stats[3]
    self.assertEqual(
        (efficiency.detail, efficiency.tone, efficiency.detail_tone),
        ('below your 0.667 target', 'neutral', 'error'),
    )
    self.assertEqual(
        (stats[0].stat, stats[0].tone, stats[0].detail_tone),
        ('YES', 'success', 'neutral'),
    )

  def test_value_mode_degenerate_icpd_and_csv(self):
    result = report_test_utils.with_degenerate_icpd(
        _analysis_result(self.design)
    )
    lift = api.Estimate(1_000, -math.inf, 1_400, 1.0, 0.01)
    result = dataclasses.replace(result, results={
        cell: dataclasses.replace(metrics, lift=lift)
        for cell, metrics in result.results.items()
    })
    readouts = report_data.cell_readouts(result)
    _, blocks = analysis_cards.executive_summary_card(
        result, readouts, text=report_text.AnalysisText(True, '$')
    )
    (table,) = [b for b in blocks if isinstance(b, formatter.TableSpec)]
    # The iCPD row stays first, even when it is not estimable.
    self.assertEqual(
        list(table.row_values[0][:2]),
        [report_text.AnalysisText(True).icpd_metric, '— not estimable'],
    )
    self.assertEqual(
        sum('iCPD' in str(row[0]) for row in table.row_values), 1
    )
    (buttons,) = [b for b in blocks if isinstance(b, formatter.ButtonsSpec)]
    rows = list(csv.DictReader(buttons.buttons[0].payload.splitlines()))
    metrics = [row['metric'] for row in rows]
    for metric in ('icpd', 'icpa', 'iroas'):
      self.assertNotIn(metric, metrics)
    incremental = rows[metrics.index('incremental')]
    # An unbounded side is blank, not a quoted "'-inf".
    self.assertEqual((incremental['lower'], incremental['upper']),
                     ('', '1400'))

  def test_weekly_tile_detail_and_default_args(self):
    geos = report_test_utils.locations(10)
    design = report_test_utils.make_design(
        geos, {'cell_1': geos[:3]}, time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=4),
    )
    result = _analysis_result(design)
    window = report_data.analysis_window(result)
    _, blocks = analysis_cards.executive_summary_card(result)
    stats = _stats(blocks)
    self.assertEqual(
        stats[1].detail, f'over {window.observed_periods} analysed weeks'
    )

  def test_value_amounts_edge_cases(self):
    result = _analysis_result(self.design)
    lift = api.Estimate(-0.004, -100, math.inf, 1.0, 0.4)
    result = dataclasses.replace(result, results={
        cell: dataclasses.replace(metrics, lift=lift)
        for cell, metrics in result.results.items()
    })
    (r,) = report_data.cell_readouts(result)
    readouts = [dataclasses.replace(r, observed_total=math.nan)]
    text = report_text.AnalysisText(True, '$')
    _, blocks = analysis_cards.executive_summary_card(
        result, readouts, text=text
    )
    (table,) = [b for b in blocks if isinstance(b, formatter.TableSpec)]
    rows = {row[0]: row[1] for row in table.row_values}
    # A negative that rounds to zero has no sign; inf and NaN are spelled out.
    self.assertEqual(rows['Incremental conversion value'], '$0 [−$100, ∞]')
    self.assertEqual(rows['Observed conversion value (treatment geos)'], 'n/a')

  def test_weekly_calendar_ends_and_missing_totals(self):
    geos = report_test_utils.locations(10)
    design = report_test_utils.make_design(
        geos, {'cell_1': geos[:3]}, time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=4),
    )
    result = _analysis_result(design)
    window = report_data.analysis_window(result)
    last_day = window.start + datetime.timedelta(days=window.planned_days - 1)
    self.assertNotEqual(last_day, window.planned_end)
    text, _ = self._executive(result)
    self.assertIn(f'({report_text.date_range(window.start, last_day)}', text)
    # Weekly counts get week units, even from a text left at days.
    day_card = analysis_cards.executive_summary_card(
        result, text=report_text.AnalysisText()
    )
    day_text = summarizer_base.BaseSummarizer()._render_html(
        title='', subtitle='', chips=[], cards=[day_card]
    )
    for rendered in (text, day_text):
      self.assertIn('-week holdback test', rendered)
      self.assertIn('analysed weeks', rendered)
      self.assertNotIn('analysed days', rendered)
    empty = dataclasses.replace(result, results={
        cell: dataclasses.replace(
            metrics, counterfactual_conversions=(
                metrics.counterfactual_conversions.iloc[:0]
            ),
        )
        for cell, metrics in result.results.items()
    })
    _, html = self._executive(empty)
    self.assertNotIn('effect-cell_1', html)
    with self.assertRaises(ValueError):
      analysis_cards.executive_summary_card(
          result, [], text=report_text.AnalysisText()
      )

  def _details(
      self, result, *, target_cpic=1.0, response_is_value=False, readouts=None
  ):
    """(text, html) of the rendered Detailed results card."""
    text = report_text.AnalysisText(
        response_is_value, '$', target_cpic=target_cpic
    )
    if readouts is None:
      readouts = report_data.cell_readouts(result)
    card = analysis_cards.detailed_results_card(result, readouts, text=text)
    assert card is not None
    self.assertEqual(card[0].report_view, 'full_only')
    self._blocks = card[1]
    html = summarizer_base.BaseSummarizer()._render_html(
        title='t', subtitle='', chips=[], cards=[card]
    )
    # Visible text only: drop the Vega-Lite specs and tags.
    visible = re.sub(r'<script.*?</script>', ' ', html, flags=re.S)
    return ' '.join(re.sub(r'<[^>]+>', ' ', visible).split()), html

  def _chart_titles(self, html):
    """Titles of the Card 2 charts, from their Vega-Lite specs."""
    del html  # The specs come from the last card's blocks.
    titles = []
    for block in self._blocks:
      if isinstance(block, formatter.RowSpec):
        specs = block.specs
      elif isinstance(block, formatter.ChartSpec):
        specs = [block]  # A single chart, at half width.
      else:
        continue
      for chart in specs:
        assert isinstance(chart, formatter.ChartSpec)
        title = json.loads(chart.chart_json).get('title')
        titles.append(title.get('text') if isinstance(title, dict) else title)
    return titles

  def _target_rules(self, html: str) -> dict[str, float]:
    """Green target-rule x values keyed by chart ID."""
    rules: dict[str, float] = {}
    for chart_id, spec in _extract_chart_specs(html).items():
      for layer in spec.get('layer', ()):
        mark = layer.get('mark', {})
        if (
            isinstance(mark, dict)
            and mark.get('type') == 'rule'
            and mark.get('color') == '#188038'
        ):
          data = layer['data']
          rows = data.get('values') or spec['datasets'][data['name']]
          rules[chart_id] = rows[0]['x']
    return rules

  def test_detailed_results(self):
    text, html = self._details(_analysis_result(self.design))
    for expected in (
        'Detailed results',
        'How the observed and counterfactual totals give the effect',
        'shaded on the illustrative charts',
        'Illustrative curve',
        'Observed in treatment geos − ',
        'Counterfactual (expected) = 1.0k Incremental · 90% CI [600, 1.4k]',
        ('Point estimate: 0.500 (90% CI 0.300 to 0.700), below your 1.000'
         ' target.'),
        'green dashed: your target iCPD (1 ÷ target CpIC).',
    ):
      self.assertIn(expected, text)
    self.assertNotIn('likely values', text.lower())
    self.assertNotIn('Most likely', text)
    self.assertIn('class="geox-equation"', html)
    # A significant lift: the iCPD chart only, spanning the card.
    self.assertEqual(
        self._chart_titles(html),
        ['How many conversions did each unit of spend buy?'],
    )
    (single,) = [
        b for b in self._blocks if isinstance(b, formatter.ChartSpec)
    ]
    self.assertEqual(single.css_class, '')
    self.assertNotIn('iCPA', text)

  def test_detailed_results_without_lift(self):
    result = _analysis_result(self.design, lift=100, half_width=400)
    text, html = self._details(result)
    self.assertIn('so no effect can be confirmed.', text)
    # As on Card 1, no target verdict or line without a significant lift; the
    # iCPD takeaway adds the same zero-interval caveat as the lift chart.
    self.assertIn(
        'Point estimate: 0.500 (90% CI −1.500 to 2.500); the interval includes'
        ' zero, so no effect can be confirmed.',
        text,
    )
    self.assertEqual(self._target_rules(html), {})
    titles = self._chart_titles(html)
    # As in v3: the lift and the iCPD.
    self.assertEqual(
        titles,
        ['How large is the lift, and how sure are we?',
         'How many conversions did each unit of spend buy?'],
    )
    value_text, value_html = self._details(
        result, response_is_value=True, target_cpic=0.5
    )
    self.assertIn(
        'Point estimate: 0.50 (90% CI −1.50 to 2.50); the interval includes'
        ' zero, so no effect can be confirmed.',
        value_text,
    )
    self.assertEqual(self._target_rules(value_html), {})

  def test_detailed_results_variants(self):
    result = _analysis_result(self.design)
    # No target: no target sentence.
    text, _ = self._details(result, target_cpic=None)
    self.assertNotIn('target', text.split('Point estimate: 0.500')[1][:80])
    # Count mode with target_cpic=2.0: the target iCPD is 0.5.
    _, html = self._details(result, target_cpic=2.0)
    self.assertEqual(self._target_rules(html), {'icpd-cell_1': 0.5})
    # Value mode: the same iCPD chart with its 1 / target_cpic target.
    text, html = self._details(result, response_is_value=True, target_cpic=0.5)
    self.assertEqual(
        self._chart_titles(html), ['What did each unit of spend return?']
    )
    self.assertEqual(self._target_rules(html), {'icpd-cell_1': 2.0})
    self.assertIn(
        'Point estimate: 0.50 (90% CI 0.30 to 0.70), below your 2.00 target.',
        text,
    )
    # A significant lift without a usable iCPD falls back to the lift chart,
    # which spans the card as a single chart.
    _, html = self._details(report_test_utils.with_degenerate_icpd(result))
    self.assertEqual(
        self._chart_titles(html),
        ['How large is the lift, and how sure are we?'],
    )
    (single,) = [
        b for b in self._blocks if isinstance(b, formatter.ChartSpec)
    ]
    self.assertEqual(single.css_class, '')
    # A usable iCPD whose CI reaches zero: only the iCPD.
    icpd = api.Estimate(0.5, -0.1, 1.1, 0.2, 0.01)
    _, html = self._details(dataclasses.replace(result, results={
        c: dataclasses.replace(m, icpd=icpd) for c, m in result.results.items()
    }))
    self.assertEqual(
        self._chart_titles(html),
        ['How many conversions did each unit of spend buy?'],
    )
    # Missing window totals: no equation strip.
    (r,) = report_data.cell_readouts(result)
    _, html = self._details(
        result, readouts=[dataclasses.replace(r, observed_total=math.nan)]
    )
    self.assertNotIn('class="geox-equation"', html)
    # One-sided test: the iCPD CI has no upper bound.
    icpd = api.Estimate(0.5, 0.3, math.inf, 0.12, 0.01)
    text, _ = self._details(dataclasses.replace(result, results={
        c: dataclasses.replace(m, icpd=icpd) for c, m in result.results.items()
    }))
    self.assertIn(
        'Point estimate: 0.500 (90% CI 0.300 to ∞), below your 1.000 target.',
        text,
    )

  def test_detailed_results_defaults(self):
    result = _analysis_result(self.design)
    built = analysis_cards.detailed_results_card(result)
    assert built is not None
    card, blocks = built
    self.assertEqual(card.id, 'results')
    self.assertTrue(
        any(isinstance(b, formatter.ChartSpec) for b in blocks)
    )
    with self.assertRaises(ValueError):
      analysis_cards.detailed_results_card(result, [])
    # Returns None when no cell has an equation or plottable chart.
    nan_est = api.Estimate(math.nan, math.nan, math.nan, math.nan, math.nan)
    (r,) = report_data.cell_readouts(result)
    empty_metrics = dataclasses.replace(
        r.metrics, percent_lift=nan_est, icpd=None
    )
    empty_readout = dataclasses.replace(
        r, metrics=empty_metrics, observed_total=math.nan
    )
    self.assertIsNone(
        analysis_cards.detailed_results_card(result, [empty_readout])
    )

  def test_small_icpd_axis_format(self):
    result = _analysis_result(self.design)
    icpd = api.Estimate(0.00042, 0.0003, 0.0006, 0.0001, 0.01)
    self._details(dataclasses.replace(result, results={
        c: dataclasses.replace(m, icpd=icpd) for c, m in result.results.items()
    }))
    formats = [
        json.loads(chart.chart_json)['layer'][0]['encoding']['x']['axis']
        ['format']
        for chart in self._blocks if isinstance(chart, formatter.ChartSpec)
    ]
    # The iCPD axis follows icpd_digits(), like its takeaway.
    self.assertIn(',.4f', formats)

  def test_detailed_results_decrease_and_outside_ci(self):
    # A significant decrease: the lift chart and a negative iCPD chart.
    text, html = self._details(_analysis_result(
        self.design, lift=-1_000, half_width=100
    ))
    self.assertEqual(
        self._chart_titles(html),
        ['How large is the lift, and how sure are we?',
         'How many conversions did each unit of spend buy?'],
    )
    self.assertIn('Point estimate: −0.500 (90% CI −0.550 to −0.450).', text)
    # An estimate outside its interval: flagged on its chart too.
    result = _analysis_result(self.design)
    lift = api.Estimate(3_000, 100, 1_700, 1.0, 0.01)
    pct = api.Estimate(0.1, 0.003, 0.057, 1.0, 0.01)
    outside = dataclasses.replace(result, results={
        c: dataclasses.replace(m, lift=lift, percent_lift=pct)
        for c, m in result.results.items()
    })
    text, html = self._details(outside)
    self.assertIn(
        'Point estimate: +10.0%, outside its 90% CI (+0.3% to +5.7%), so'
        ' review it first.',
        text,
    )
    # The totals no longer add up to the estimate: no equation strip.
    self.assertNotIn('class="geox-equation"', html)

  def test_detailed_results_multicell_go_dark(self):
    geos = report_test_utils.locations(10)
    design = report_test_utils.make_design(
        geos, {'cell_1': geos[:2], 'cell_2': geos[2:4]},
        {'cell_1': api.ExperimentType.GO_DARK,
         'cell_2': api.ExperimentType.HEAVY_UP},
    )
    text, _ = self._details(_analysis_result(design))
    sections = [b for b in self._blocks if isinstance(b, formatter.SectionSpec)]
    labels = [p.label for p in itertools.chain.from_iterable(
        b.paragraphs for b in sections)]
    self.assertEqual(labels, ['Treatment 1', 'Treatment 2'])
    self.assertIn('Counterfactual (expected had ads kept running)', text)
    # The cell label is a subtitle, so the title fits the 400 px chart.
    titles = [
        json.loads(block.chart_json)['title']
        for block in self._blocks
        if isinstance(block, formatter.ChartSpec)
    ]
    self.assertIn(
        ('How many conversions did each unit of spend buy?', 'Treatment 2'),
        [(title['text'], title['subtitle']) for title in titles],
    )


if __name__ == '__main__':
  absltest.main()
