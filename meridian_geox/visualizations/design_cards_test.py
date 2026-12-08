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

"""Tests for GeoX design HTML card builders."""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import json
from typing import Any, cast

from absl.testing import absltest
from meridian_geox import api
from meridian_geox.visualizations import design_cards
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter


def _extract_chart_specs(html: str) -> dict[str, Any]:
  marker = '<script type="application/json" id="geox-specs">'
  return json.loads(html.split(marker)[1].split('</script>')[0])


class DesignCardsTest(absltest.TestCase):

  def _stats_section(
      self, blocks: Sequence[formatter.Spec]
  ) -> formatter.StatsSectionSpec:
    for block in blocks:
      specs = block.specs if isinstance(block, formatter.RowSpec) else (block,)
      for spec in specs:
        if isinstance(spec, formatter.StatsSectionSpec):
          return spec
    raise AssertionError('No StatsSectionSpec found.')

  def _stats_tiles(
      self, blocks: Sequence[formatter.Spec]
  ) -> Mapping[str, formatter.StatsSpec]:
    return {tile.title: tile for tile in self._stats_section(blocks).stats}

  def _render_card(
      self,
      card: tuple[formatter.CardSpec, tuple[formatter.Spec, ...]],
      default_candidate: str,
  ) -> str:
    summarizer = summarizer_base.BaseSummarizer()
    return summarizer._render_html(
        title='GeoX experiment design',
        subtitle='',
        chips=[],
        cards=[card],
        default_candidate=default_candidate,
    )

  def test_holdback_card_with_schedule_goals_and_diagnostics(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    design_set = report_test_utils.with_metric(design_set, 'cell_1', 'r2', 0.87)
    # Give geos conversion data so national budget scope callout renders.
    for design_id, design in design_set.designs.items():
      data = cast(Any, design.data).copy()
      data['conversions'] = [
          100.0 if loc in design.designs['cell_1'].treatment_geos else 25.0
          for loc in data['location']
      ]
      design_set.designs[design_id] = dataclasses.replace(design, data=data)

    goals = report_data.DesignGoals(
        target_mde=0.025, target_budget=12_000.0, target_cpic=1.0
    )
    summaries = report_data.design_summaries(design_set, goals)
    schedule = report_data.design_schedule(
        '2020-04-01',
        datetime.timedelta(days=30),
        ramp_days=5,
        cooldown_days=7,
    )
    card_spec, blocks = design_cards.recommended_design_card(
        design_set,
        goals=goals,
        summaries=summaries,
        schedule=schedule,
        currency_symbol='$',
    )
    self.assertEqual(card_spec.id, 'scenario')
    stats_spec = self._stats_section(blocks)
    self.assertEqual((stats_spec.columns, stats_spec.executive_columns), (3, 2))
    tiles = self._stats_tiles(blocks)
    self.assertEqual(tiles['Feasibility'].tone, 'success')
    self.assertEqual(tiles['Feasibility'].report_view, 'all_views')
    self.assertEqual(tiles['Campaign spend'].detail_tone, 'success')
    self.assertEqual(tiles['Minimum detectable effect'].detail_tone, 'success')
    self.assertEqual(tiles['Pretest fit'].tone, 'success')
    self.assertEqual(tiles['Pretest fit'].report_view, 'full_only')
    self.assertEqual(tiles['Pre-test AA check'].tone, 'success')
    self.assertEqual(tiles['Pre-test AA check'].report_view, 'full_only')
    banners = [
        block.params['narrative']
        for block in blocks[:2]
        if isinstance(block, formatter.CustomBlockSpec)
    ]
    self.assertLen(banners, 2)
    self.assertIn('(alpha 0.1, two-sided).', banners[0])
    self.assertIn('It needs about $8.0k of campaign spend', banners[0])
    self.assertIn('Spending your $12.0k budget goal at an iCPA of', banners[0])
    self.assertNotIn('You selected this option', banners[0])
    self.assertIn(
        'You selected this option in the comparison below', banners[1]
    )
    html = self._render_card((card_spec, blocks), summaries[0].design_id)

    self.assertIn(
        'Option 1 (Recommended): high chance of a conclusive result', html
    )
    self.assertIn('<div class="geox-row">', html)
    self.assertIn('class="geox-chart-frame geox-aside-chart"', html)
    self.assertLess(
        html.index('treatment / control / excluded'),
        html.index('Treatment geos hold'),
    )
    self.assertIn('R² 0.87; minimum 0.8', html)
    self.assertIn('💡 Budget goal = treatment-geo spend.', html)
    self.assertIn('How this geo test isolates true ad impact', html)
    self.assertIn('5-day ramp-up', html)
    self.assertNotIn('Download geo list', html)
    self.assertLess(
        html.index('Pre-test AA check'), html.index('Regions split')
    )

    chart_specs = _extract_chart_specs(html)
    self.assertIn('calendar-chart', chart_specs)
    self.assertEqual(
        chart_specs['calendar-chart']['title']['text'],
        'When does the test run?',
    )

  def test_missed_goals_and_chance_tones(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, target_budget=1.0
    )
    design_set = report_test_utils.with_metric(design_set, 'cell_1', 'r2', 0.5)
    design_id, design = report_test_utils.first_design(design_set)
    design_set.designs[design_id] = dataclasses.replace(
        design,
        designs={
            'cell_1': dataclasses.replace(
                design.designs['cell_1'], p_value=0.01
            )
        },
    )
    low_goals = report_data.DesignGoals(
        target_mde=0.0001, target_budget=1.0, target_cpic=1.0
    )
    card_spec, low_blocks = design_cards.recommended_design_card(
        design_set, goals=low_goals, currency_symbol='$'
    )
    low_tiles = self._stats_tiles(low_blocks)
    self.assertEqual(self._stats_section(low_blocks).executive_columns, 4)
    self.assertEqual(low_tiles['Feasibility'].tone, 'error')
    self.assertEqual(low_tiles['Campaign spend'].detail_tone, 'error')
    self.assertEqual(
        low_tiles['Minimum detectable effect'].detail_tone, 'error'
    )
    self.assertEqual(low_tiles['Pretest fit'].tone, 'warning')
    self.assertEqual(low_tiles['Pre-test AA check'].tone, 'error')
    html = self._render_card((card_spec, low_blocks), design_id)
    self.assertIn('class="geox-banner geox-banner-warn"', html)

    _, medium_blocks = design_cards.recommended_design_card(
        design_set,
        goals=report_data.DesignGoals(target_budget=6_000.0, target_cpic=1.0),
        currency_symbol='$',
    )
    medium_tiles = self._stats_tiles(medium_blocks)
    self.assertEqual(medium_tiles['Feasibility'].tone, 'neutral')
    self.assertIsNone(medium_tiles['Minimum detectable effect'].detail_tone)

  def test_missing_cpic_and_oversized_ramp_fallbacks(self):
    design_set = report_test_utils.make_design_set(n_candidates=2)
    first_id, second_id = list(design_set.designs)
    first_design = design_set.designs[first_id]
    second_design = design_set.designs[second_id]
    design_set.designs[first_id] = dataclasses.replace(
        first_design,
        design_config=None,
        designs={
            'cell_1': dataclasses.replace(
                first_design.designs['cell_1'], design_implied_cpic=float('nan')
            )
        },
    )
    design_set.designs[second_id] = dataclasses.replace(
        second_design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, second_design.design_config),
            experiment_duration=datetime.timedelta(days=14),
        ),
    )
    card = design_cards.recommended_design_card(
        design_set,
        goals=report_data.DesignGoals(),
        schedule=report_data.design_schedule(
            '2020-04-01', datetime.timedelta(days=30), ramp_days=20
        ),
    )
    self.assertIsNone(self._stats_tiles(card[1])['Campaign spend'].note)
    html = self._render_card(card, first_id)
    self.assertIn('Run the 14-day test window. Hold', html)
    self.assertNotIn('14-day test window, including a 20-day ramp-up', html)
    self.assertEqual(list(_extract_chart_specs(html)), ['calendar-chart-1'])
    self.assertIn('Test: 14 days.', html)
    both_dated = design_cards.recommended_design_card(
        design_set,
        goals=report_data.DesignGoals(),
        schedule=report_data.design_schedule(
            '2020-04-01', datetime.timedelta(days=30), ramp_days=5
        ),
    )
    both_html = self._render_card(both_dated, first_id)
    self.assertEqual(
        list(_extract_chart_specs(both_html)),
        ['calendar-chart-1', 'calendar-chart-2'],
    )
    self.assertIn('Tue, Apr 14, 2020 (9 days)', both_html)

  def test_undated_schedule_uses_callout_and_omits_calendar_chart(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, types=[api.ExperimentType.GO_DARK], target_budget=None
    )
    first_id, first_design = report_test_utils.first_design(design_set)
    design_set.designs[first_id] = dataclasses.replace(
        first_design, data=cast(Any, first_design.data).assign(spend=100.0)
    )
    goals = report_data.DesignGoals()
    summaries = report_data.design_summaries(design_set, goals)
    card = design_cards.recommended_design_card(
        design_set,
        goals=goals,
        summaries=summaries,
        schedule=None,
        ramp_days=0,
        cooldown_days=7,
    )
    self.assertEqual(self._stats_section(card[1]).executive_columns, 3)
    html = self._render_card(card, summaries[0].design_id)

    self.assertEqual(_extract_chart_specs(html), {})
    self.assertIn('Option 1 (Recommended)', html)
    self.assertNotIn('Feasibility', html)
    self.assertIn('Paused spend', html)
    self.assertIn('BAU spend in treatment geos', html)
    self.assertIn('Test: 30 days; cooldown: 7 days.', html)
    self.assertIn('Pass test_start to plot the dated launch calendar.', html)
    self.assertLess(
        html.index('When does the test run?'), html.index('Launch plan')
    )
    oversized = design_cards.recommended_design_card(
        design_set, goals=goals, summaries=summaries, ramp_days=40
    )
    self.assertIn('Test: 30 days.', self._render_card(oversized, first_id))
    for ramp, cooldown in ((-1, 0), (0, -1)):
      with self.assertRaises(ValueError):
        design_cards.recommended_design_card(
            design_set, goals=goals, ramp_days=ramp, cooldown_days=cooldown
        )

  def test_multicell_weekly_one_sided_and_non_finite_diagnostics(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[api.ExperimentType.GO_DARK, api.ExperimentType.HEAVY_UP],
        target_budget=None,
    )
    design_set = report_test_utils.with_metric(design_set, 'cell_1', 'r2', 0.9)
    design_set = report_test_utils.with_metric(
        design_set, 'cell_2', 'r2', float('nan')
    )
    design_id, design = report_test_utils.first_design(design_set)
    cells = design.designs
    design_set.designs[design_id] = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, design.design_config),
            test_type=api.TestType.ONE_SIDED,
            time_granularity=api.TimeGranularity.WEEKLY,
            experiment_duration=datetime.timedelta(days=28),
        ),
        designs={
            'cell_1': dataclasses.replace(cells['cell_1'], p_value=0.01),
            'cell_2': dataclasses.replace(
                cells['cell_2'], p_value=float('nan')
            ),
        },
    )
    card_spec, blocks = design_cards.recommended_design_card(
        design_set, goals=report_data.DesignGoals(target_budget=50_000.0)
    )
    tiles = self._stats_tiles(blocks)
    self.assertEqual(tiles['Pretest fit'].tone, 'warning')
    self.assertIn('R² n/a', tiles['Pretest fit'].note or '')
    self.assertEqual(tiles['Pre-test AA check'].tone, 'warning')
    self.assertIn('AA p-value n/a', tiles['Pre-test AA check'].note or '')
    self.assertIn('Treatment 2', tiles['Minimum detectable effect'].note or '')
    html = self._render_card((card_spec, blocks), design_id)
    for expected in (
        'one-sided',
        '4-week test window',
        'Incremental spend',
        'Treatment 1:',
        'Treatment 2:',
        'Set goals to rank candidates against them.',
    ):
      self.assertIn(expected, html)

  def test_goals_banner_and_diagnostic_bounds(self):
    hb_set = report_test_utils.make_design_set(
        n_candidates=1, target_budget=None, cpics={'cell_1': 2.0}
    )
    hb_set = report_test_utils.with_metric(
        hb_set, 'cell_1', 'r2', float('-inf')
    )
    hb_id, hb_design = report_test_utils.first_design(hb_set)
    c1 = hb_design.designs['cell_1']
    hb_set.designs[hb_id] = dataclasses.replace(
        hb_design, designs={'cell_1': dataclasses.replace(c1, p_value=1.5)}
    )
    _, med = design_cards.recommended_design_card(
        hb_set,
        goals=report_data.DesignGoals(
            target_budget=8_000.0, target_cpic=2.0, cpic_from_design=True
        ),
    )
    banner = cast(formatter.CustomBlockSpec, med[0])
    self.assertTrue(banner.params['warn'])
    self.assertIn('meets your goals', banner.params['narrative'])
    tiles = self._stats_tiles(med)
    self.assertEqual(tiles['Pretest fit'].tone, 'warning')
    self.assertIn('R² -∞', tiles['Pretest fit'].note or '')
    self.assertEqual(tiles['Pre-test AA check'].tone, 'warning')
    _, cpic = design_cards.recommended_design_card(
        hb_set,
        goals=report_data.default_goals(hb_design, report_data.DesignGoals()),
    )
    cpic_banner = cast(formatter.CustomBlockSpec, cpic[0])
    self.assertTrue(cpic_banner.params['warn'])
    self.assertIn('misses your iCPA goal', cpic_banner.params['narrative'])

  def test_empty_design_set_raises(self):
    empty = report_test_utils.make_design_set(n_candidates=1)
    empty = dataclasses.replace(empty, designs={})
    with self.assertRaisesRegex(ValueError, 'at least one scored candidate'):
      design_cards.recommended_design_card(
          empty, goals=report_data.DesignGoals()
      )


if __name__ == '__main__':
  absltest.main()
