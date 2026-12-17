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

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import datetime
import html as html_lib
import json
import math
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from meridian_geox import api
from meridian_geox.visualizations import design_cards
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter
import pandas as pd


_FLAGGED = report_test_utils.FLAGGED_GEO
_EMPTY = report_test_utils.EMPTY_GEO
_USER_GEO = report_test_utils.USER_EXCLUDED_GEO
_GAP = report_test_utils.GAP_GEO
_SPIKE = report_test_utils.SPIKE_DATE
_USER_DATE = report_test_utils.USER_EXCLUDED_DATE


def _extract_chart_specs(html: str) -> dict[str, Any]:
  marker = '<script type="application/json" id="geox-specs">'
  return json.loads(html.split(marker)[1].split('</script>')[0])


def _render_card(
    card: tuple[formatter.CardSpec, tuple[formatter.Spec, ...]],
    *,
    default_candidate: str | None = None,
    unescape: bool = False,
) -> str:
  """Renders one card into a report HTML page."""
  page = summarizer_base.BaseSummarizer()._render_html(
      title='GeoX experiment design',
      subtitle='',
      chips=[],
      cards=[card],
      default_candidate=default_candidate,
  )
  return html_lib.unescape(page) if unescape else page


class DesignCardsTest(parameterized.TestCase):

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
    self.assertIn('Spending your $12.0k budget goal at a CpIC of', banners[0])
    self.assertNotIn('You selected this option', banners[0])
    self.assertIn(
        'You selected this option in the comparison below', banners[1]
    )
    html = _render_card(
        (card_spec, blocks), default_candidate=summaries[0].design_id
    )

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
    html = _render_card((card_spec, low_blocks), default_candidate=design_id)
    self.assertIn('class="geox-banner geox-banner-warn"', html)

    _, medium_blocks = design_cards.recommended_design_card(
        design_set,
        goals=report_data.DesignGoals(target_budget=6_000.0, target_cpic=1.0),
        currency_symbol='$',
    )
    medium_tiles = self._stats_tiles(medium_blocks)
    self.assertEqual(medium_tiles['Feasibility'].tone, 'neutral')
    self.assertIsNone(medium_tiles['Minimum detectable effect'].detail_tone)

  def test_chance_boundary_tolerance_and_clamping_across_cards(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, target_budget=None, cpics={'cell_1': 1.0}
    )
    summary = report_data.design_summaries(design_set)[0]
    cell = summary.cells['cell_1']
    # Half the design-power iCPA, so the goal stays feasible.
    goals = report_data.DesignGoals(
        target_cpic=abs(cell.budget) / cell.mde_abs / 2
    )

    def cards(chance: float):
      # Pin the chance so the test does not depend on the power model.
      with mock.patch.object(
          report_data, 'conclusive_chance', return_value=chance
      ):
        _, card1_blocks = design_cards.recommended_design_card(
            design_set, goals=goals, currency_symbol='$'
        )
        _, card5_blocks = design_cards.candidate_details_card(
            design_set, goals=goals, currency_symbol='$'
        )
      (cands_table,) = [
          b for b in card5_blocks
          if isinstance(b, formatter.TableSpec) and b.id == 'candidates-table'
      ]
      return card1_blocks, cands_table.row_values[0][1]

    # Within tolerance below the band: 'High · 80%'.
    card1_blocks, badge = cards(0.8 - 2e-16)
    banner = cast(formatter.CustomBlockSpec, card1_blocks[0])
    self.assertFalse(banner.params['warn'])
    self.assertIn('high chance', banner.params['name'])
    tiles = self._stats_tiles(card1_blocks)
    self.assertEqual(tiles['Feasibility'].stat, 'High chance')
    self.assertEqual(tiles['Feasibility'].tone, 'success')
    self.assertIn('80% chance', tiles['Feasibility'].detail or '')
    self.assertEqual(badge, formatter.Badge('High · 80%', tone='success'))

    # Strictly below tolerance but rounding to 80.00% clamps to 79.99%.
    below_blocks, below_badge = cards(0.79996)
    below_banner = cast(formatter.CustomBlockSpec, below_blocks[0])
    self.assertTrue(below_banner.params['warn'])
    self.assertIn('medium chance', below_banner.params['name'])
    below_tiles = self._stats_tiles(below_blocks)
    self.assertEqual(below_tiles['Feasibility'].stat, 'Medium chance')
    self.assertIn('79.99% chance', below_tiles['Feasibility'].detail or '')
    self.assertNotIn('80.00%', below_tiles['Feasibility'].detail or '')
    self.assertEqual(cast(formatter.Badge, below_badge).text, 'Medium · 79.99%')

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
    html = _render_card(card, default_candidate=first_id)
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
    both_html = _render_card(both_dated, default_candidate=first_id)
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
    html = _render_card(card, default_candidate=summaries[0].design_id)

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
    self.assertIn(
        'Test: 30 days.', _render_card(oversized, default_candidate=first_id)
    )
    for ramp, cooldown in ((-1, 0), (0, -1)):
      with self.assertRaises(ValueError):
        design_cards.recommended_design_card(
            design_set, goals=goals, ramp_days=ramp, cooldown_days=cooldown
        )

  @parameterized.named_parameters(
      (
          'go_dark_and_heavy_up',
          [api.ExperimentType.GO_DARK, api.ExperimentType.HEAVY_UP],
          'Spend changed',
      ),
      (
          'all_go_dark',
          [api.ExperimentType.GO_DARK, api.ExperimentType.GO_DARK],
          'Spend changed',
      ),
      (
          'all_heavy_up',
          [api.ExperimentType.HEAVY_UP, api.ExperimentType.HEAVY_UP],
          'Incremental spend',
      ),
      (
          'holdback_and_heavy_up',
          [api.ExperimentType.HOLDBACK, api.ExperimentType.HEAVY_UP],
          'Incremental spend',
      ),
      (
          'holdback_and_go_dark',
          [api.ExperimentType.HOLDBACK, api.ExperimentType.GO_DARK],
          'Spend changed',
      ),
  )
  def test_multicell_spend_tile_title(self, types, title):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, types=types, target_budget=None
    )
    _, blocks = design_cards.recommended_design_card(
        design_set, goals=report_data.DesignGoals()
    )
    self.assertIn(title, self._stats_tiles(blocks))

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
    html = _render_card((card_spec, blocks), default_candidate=design_id)
    for expected in (
        'one-sided',
        '4-week test window',
        'Spend changed',
        'Treatment 1:',
        'Treatment 2:',
        'Set goals to rank candidates against them.',
    ):
      self.assertIn(expected, html)

  @parameterized.named_parameters(
      (
          'daily_go_dark',
          api.TimeGranularity.DAILY,
          30,
          'over the 30-day test.',
          'over 30 days ×',
          'incremental conversions over 30 days',
      ),
      (
          'weekly_go_dark',
          api.TimeGranularity.WEEKLY,
          28,
          'over the 4-week test.',
          'over 4 weeks ×',
          'incremental conversions over 4 weeks',
      ),
  )
  def test_card1_duration_units(
      self,
      time_granularity,
      duration_days,
      expected_sentence,
      expected_bau_formula,
      expected_mde_formula,
  ):
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[api.ExperimentType.GO_DARK],
        target_budget=None,
        include_metrics=True,
        time_granularity=time_granularity,
    )
    design_id, design = report_test_utils.first_design(design_set)
    design_set.designs[design_id] = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, design.design_config),
            experiment_duration=datetime.timedelta(days=duration_days),
        ),
    )
    _, blocks = design_cards.recommended_design_card(
        design_set,
        goals=report_data.DesignGoals(),
        currency_symbol='$',
    )
    banner = cast(formatter.CustomBlockSpec, blocks[0])
    tiles = self._stats_tiles(blocks)
    self.assertIn(expected_sentence, banner.params['narrative'])
    self.assertIn(expected_bau_formula, tiles['Paused spend'].note or '')
    self.assertIn(
        expected_mde_formula, tiles['Minimum detectable effect'].note or ''
    )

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
    self.assertIn('R² −∞', tiles['Pretest fit'].note or '')
    self.assertEqual(tiles['Pre-test AA check'].tone, 'warning')
    _, cpic = design_cards.recommended_design_card(
        hb_set,
        goals=report_data.default_goals(hb_design, report_data.DesignGoals()),
    )
    cpic_banner = cast(formatter.CustomBlockSpec, cpic[0])
    self.assertTrue(cpic_banner.params['warn'])
    self.assertIn('misses your CpIC goal', cpic_banner.params['narrative'])

  def test_empty_design_set_raises(self):
    empty = report_test_utils.make_design_set(n_candidates=1)
    empty = dataclasses.replace(empty, designs={})
    with self.assertRaisesRegex(ValueError, 'at least one scored candidate'):
      design_cards.recommended_design_card(
          empty, goals=report_data.DesignGoals()
      )
    with self.assertRaisesRegex(ValueError, 'at least one scored candidate'):
      design_cards.design_checks_card(empty, goals=report_data.DesignGoals())
    with self.assertRaisesRegex(ValueError, 'at least one scored candidate'):
      design_cards.candidate_details_card(
          empty, goals=report_data.DesignGoals()
      )

  def _checks_for(
      self, blocks: Sequence[formatter.Spec], design_id: str
  ) -> tuple[formatter.CheckSpec, ...]:
    for block in blocks:
      if isinstance(block, formatter.RowSpec) and block.candidate == design_id:
        return tuple(cast(formatter.SectionSpec, block.specs[0]).checks)
    raise AssertionError(f'No Design checks section for {design_id}.')

  def _map_config(
      self, geos: Sequence[str], names: Sequence[str] | None = None
  ) -> tuple[maps.MapConfig, Mapping[str, str]]:
    poly = '{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,0]]]}'
    table = pd.DataFrame({
        'location': list(geos),
        'geo_name': list(names) if names is not None else list(geos),
        'geometry_geojson': [poly] * len(geos),
    })
    return maps.map_config_from_table(table, region_name='Test Region')

  def _qc(
      self,
      *,
      outlier_geos: set[str] | None = None,
      outlier_dates: set[pd.Timestamp] | None = None,
      exclude_geos_no_response: bool = True,
      exclude_outlier_dates: bool = True,
  ) -> api.QualityCheckResult:
    return api.QualityCheckResult(
        quality_check_config=api.QualityCheckConfig(
            exclude_geos_no_response=exclude_geos_no_response,
            exclude_outlier_dates=exclude_outlier_dates,
        ),
        quality_metrics=pd.DataFrame(),
        outlier_geos=set(outlier_geos or ()),
        outlier_dates=set(outlier_dates or ()),
    )

  def test_design_checks_card_holdback_checks_map_and_copy_id(self):
    check = formatter.CheckSpec
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    design_set = report_test_utils.with_metric(design_set, 'cell_1', 'r2', 0.72)
    first_id, first_design = report_test_utils.first_design(design_set)
    # Trigger failing AA, missed goals, outlier geos, excluded dates, and map
    # coverage with >5 missing geos to exercise truncation.
    design_set.designs[first_id] = dataclasses.replace(
        first_design,
        data=cast(pd.DataFrame, first_design.data).assign(conversions=50.0),
        design_config=dataclasses.replace(
            cast(api.DesignConfig, first_design.design_config),
            min_r2=0.85,
            alpha=0.05,
        ),
        designs={
            'cell_1': dataclasses.replace(
                first_design.designs['cell_1'], p_value=0.04, budget=15_000.0
            )
        },
        excluded_geos={'geo010', 'geo011'},
        excluded_dates={pd.Timestamp('2020-01-05'), pd.Timestamp('2020-01-06')},
        constraints=dataclasses.replace(
            cast(api.Constraints, first_design.constraints),
            excluded_geos={'geo010'},
        ),
        quality_check_result=self._qc(
            outlier_geos={'geo010', 'geo011'},
            outlier_dates={pd.Timestamp('2020-01-05')},
        ),
    )

    map_config, metadata = self._map_config(
        report_test_utils.locations(3), ['Alpha', 'Beta', 'Gamma']
    )
    metadata = {
        loc: f'Region {loc}' for loc in report_test_utils.locations(12)[3:]
    } | dict(metadata)
    metadata['geo010'] = 'Excluded City'

    goals = report_data.DesignGoals(
        target_mde=0.01, target_budget=12_000.0, target_cpic=1.0
    )
    summaries = report_data.design_summaries(design_set, goals)
    schedule = report_data.design_schedule(
        '2020-04-01', datetime.timedelta(days=30), ramp_days=5, cooldown_days=7
    )
    card = design_cards.design_checks_card(
        design_set,
        goals=goals,
        summaries=summaries,
        schedule=schedule,
        currency_symbol='$',
        geo_metadata=metadata,
        map_config=map_config,
    )
    card_spec, blocks = card
    self.assertEqual(
        (card_spec.id, card_spec.report_view), ('design-details', 'full_only')
    )

    second_id = next(s.design_id for s in summaries if s.design_id != first_id)
    first_checks = self._checks_for(blocks, first_id)
    self.assertContainsSubset(
        [
            check(
                'warn',
                'Control geos predict treatment geos less closely than'
                ' required.',
                'R² 0.72; minimum 0.85',
            ),
            check('warn', 'MDE 1.5% vs. goal 1.0%'),
            check('warn', 'Campaign spend $15.0k vs. budget goal $12.0k'),
            check('info', 'Excluded by you: Excluded City'),
            # geo010 is excluded by the user, so only geo011 remains flagged.
            check('warn', '1 geo flagged by data quality checks', 'geo011'),
            check('warn', '2 pretest dates excluded'),
        ],
        first_checks,
    )
    aa_check = next(c for c in first_checks if c.status == 'fail')
    self.assertIn('already differed', aa_check.text)
    self.assertEqual(aa_check.detail, 'AA p-value 0.04; passes at ≥ 0.05')
    info_texts = [c.text for c in first_checks if c.status == 'info']
    self.assertTrue(
        any('If $12.0k were a national budget' in t for t in info_texts)
    )
    self.assertTrue(
        any(t.startswith('Treatment geos hold') for t in info_texts)
    )
    map_check = next(
        c for c in first_checks if 'matched a boundary polygon' in c.text
    )
    self.assertEqual(
        (map_check.status, map_check.text),
        ('warn', '3 of 14 geos matched a boundary polygon'),
    )
    self.assertIn('Excluded City (geo010)', map_check.detail or '')
    self.assertIn('and 6 more', map_check.detail or '')
    self.assertFalse(
        any(
            'pretest date' in c.text and 'flagged' in c.text
            for c in first_checks
        )
    )

    second_checks = self._checks_for(blocks, second_id)
    self.assertIn(
        check('pass', 'Campaign spend $10.5k vs. budget goal $12.0k'),
        second_checks,
    )
    self.assertTrue(
        any(
            c.status == 'pass'
            and c.detail == 'AA p-value 0.50; passes at ≥ 0.1'
            for c in second_checks
        )
    )

    html = _render_card(card, default_candidate=summaries[0].design_id)
    self.assertIn(f'data-candidate="{first_id}"', html)
    self.assertIn(f'data-candidate="{second_id}"', html)
    self.assertIn(
        f'<p>1. Save the design ID of {summaries[0].name}:'
        ' <button type="button" class="geox-button geox-button-inline"'
        f' data-copy-text="{first_id}" aria-live="polite">Copy design'
        ' ID</button></p>',
        html,
    )
    self.assertIn(
        'Then run analyze() with an AnalysisConfig using this design,'
        ' analysis_start_date=&#39;2020-04-01&#39;, and'
        ' analysis_end_date=&#39;2020-05-07&#39;.',
        html,
    )

  def test_design_checks_card_multicell_undated_and_clean_pretest(self):
    check = formatter.CheckSpec
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[api.ExperimentType.GO_DARK, api.ExperimentType.HEAVY_UP],
        target_budget=None,
    )
    design_set = report_test_utils.with_metric(design_set, 'cell_1', 'r2', 0.92)
    design_set = report_test_utils.with_metric(design_set, 'cell_2', 'r2', 0.94)
    first_id, first_design = report_test_utils.first_design(design_set)
    # Remove constraints so manual_excluded falls back to design.excluded_geos.
    design_set.designs[first_id] = dataclasses.replace(
        first_design,
        data=cast(pd.DataFrame, first_design.data).assign(
            conversions=50.0, spend_cell_1=100.0, spend_cell_2=100.0
        ),
        constraints=None,
        excluded_geos={'geo011'},
        excluded_dates=set(),
    )
    card = design_cards.design_checks_card(
        design_set,
        goals=report_data.DesignGoals(target_mde=0.05, target_cpic=0.5),
        cooldown_days=7,
        currency_symbol='€',
        geo_metadata={'geo011': 'Kassel'},
    )
    checks = self._checks_for(card[1], first_id)
    self.assertContainsSubset(
        [
            check(
                'pass',
                'Control geos predict treatment-geo conversions closely before'
                ' the test.',
                'R² 0.92; minimum 0.8',
            ),
            check('pass', 'MDE 1.7% vs. goal 5.0%'),
            check('pass', 'Meets target CpIC goal (€0.50)'),
            check('info', 'Excluded by you: Kassel'),
            check('pass', 'No pretest dates excluded'),
        ],
        checks,
    )
    self.assertTrue(
        any(
            c.status == 'info'
            and c.text.startswith(
                'The whole market spends about €36.0k over 30 days'
            )
            for c in checks
        )
    )
    html = _render_card(card, default_candidate=first_id)
    self.assertIn('Spend changed', html)
    self.assertIn(
        'Then run analyze() with an AnalysisConfig using this design,'
        ' analysis_start_date, and analysis_end_date.',
        html,
    )
    self.assertNotIn('matched a boundary polygon', html)

  @parameterized.named_parameters(
      (
          'daily_with_cooldown',
          api.TimeGranularity.DAILY,
          30,
          '2020-04-01',
          7,
          '2020-05-07',
      ),
      (
          'weekly_no_cooldown',
          api.TimeGranularity.WEEKLY,
          28,
          '2020-03-30',
          0,
          '2020-04-20',
      ),
      (
          'weekly_with_cooldown',
          api.TimeGranularity.WEEKLY,
          28,
          '2020-03-30',
          7,
          '2020-04-27',
      ),
      (
          'weekly_partial_cooldown',
          api.TimeGranularity.WEEKLY,
          28,
          '2020-03-30',
          3,
          '2020-04-27',
      ),
  )
  def test_design_checks_next_steps_analysis_end_date(
      self,
      time_granularity,
      duration_days,
      start_date,
      cooldown_days,
      expected_end_date,
  ):
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        target_budget=12_000.0,
        time_granularity=time_granularity,
    )
    first_id, first_design = report_test_utils.first_design(design_set)
    design_set.designs[first_id] = dataclasses.replace(
        first_design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, first_design.design_config),
            experiment_duration=datetime.timedelta(days=duration_days),
        ),
    )
    goals = report_data.DesignGoals(target_budget=12_000.0)
    schedule = report_data.design_schedule(
        start_date,
        datetime.timedelta(days=duration_days),
        cooldown_days=cooldown_days,
    )
    card = design_cards.design_checks_card(
        design_set,
        goals=goals,
        schedule=schedule,
        currency_symbol='$',
    )
    html = _render_card(card, default_candidate=first_id)
    self.assertIn(
        'Then run analyze() with an AnalysisConfig using this design,'
        f' analysis_start_date=&#39;{start_date}&#39;, and'
        f' analysis_end_date=&#39;{expected_end_date}&#39;.',
        html,
    )

  def test_design_checks_card_cell_budget_and_non_finite_fallbacks(self):
    check = formatter.CheckSpec
    holdback_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[api.ExperimentType.HOLDBACK, api.ExperimentType.HOLDBACK],
        target_budget=12_000.0,
    )
    did, cand_design = report_test_utils.first_design(holdback_set)
    holdback_set.designs[did] = dataclasses.replace(
        cand_design,
        designs={
            'cell_1': dataclasses.replace(
                cand_design.designs['cell_1'],
                budget=6_000.0,
                minimum_detectable_effect=float('nan'),
                p_value=float('nan'),
            ),
            'cell_2': dataclasses.replace(
                cand_design.designs['cell_2'], budget=5_000.0
            ),
        },
    )
    goals = report_data.DesignGoals(
        target_mde=0.05,
        target_budget=12_000.0,
        cell_budgets={'cell_1': 5_000.0, 'cell_2': 7_000.0},
    )
    card = design_cards.design_checks_card(
        holdback_set, goals=goals, currency_symbol='$'
    )
    callouts = [b for b in card[1] if isinstance(b, formatter.CalloutSpec)]
    self.assertEqual(callouts[0].title, 'Incremental spend')
    self.assertContainsSubset(
        [
            check(
                'warn',
                'Campaign spend $11.0k exceeds a cell budget (total goal'
                ' $12.0k)',
            ),
            check('warn', 'MDE could not be evaluated.'),
            check(
                'warn',
                'Pre-test AA check could not be evaluated.',
                'AA p-value n/a; passes at ≥ 0.1',
            ),
        ],
        self._checks_for(card[1], did),
    )

    # Non-finite holdback spend emits a budget warning instead of hiding.
    holdback_set.designs[did].designs['cell_1'] = dataclasses.replace(
        holdback_set.designs[did].designs['cell_1'], budget=float('nan')
    )
    nan_checks = self._checks_for(
        design_cards.design_checks_card(
            holdback_set,
            goals=report_data.DesignGoals(target_budget=12_000.0),
            currency_symbol='$',
        )[1],
        did,
    )
    self.assertIn(
        check('warn', 'Campaign spend could not be evaluated.'), nan_checks
    )

  def test_design_checks_card_zero_bau_missed_cpic_and_quality_flags(self):
    check = formatter.CheckSpec
    heavy_set = report_test_utils.make_design_set(
        n_candidates=1, types=[api.ExperimentType.HEAVY_UP], target_budget=None
    )
    heavy_set = report_test_utils.with_metric(
        heavy_set, 'cell_1', 'r2', float('nan')
    )
    hid, heavy_design = report_test_utils.first_design(heavy_set)
    heavy_set.designs[hid] = dataclasses.replace(
        heavy_design,
        data=cast(pd.DataFrame, heavy_design.data).assign(spend=0.0),
        constraints=None,
        excluded_geos={'geo011'},
        quality_check_result=self._qc(
            outlier_geos={'geo011'},
            outlier_dates={pd.Timestamp('2020-01-05')},
            exclude_geos_no_response=False,
            exclude_outlier_dates=False,
        ),
    )
    heavy_checks = self._checks_for(
        design_cards.design_checks_card(
            heavy_set,
            goals=report_data.DesignGoals(target_cpic=99.0),
            currency_symbol='$',
            geo_metadata={'geo011': 'Kassel'},
        )[1],
        hid,
    )
    self.assertContainsSubset(
        [
            check(
                'warn',
                'Pretest fit could not be evaluated.',
                'R² n/a; minimum 0.8',
            ),
            check('warn', 'Misses target CpIC goal ($99.00)'),
            check('info', 'Excluded by you: Kassel'),
            check('warn', '1 pretest date flagged by data quality checks'),
        ],
        heavy_checks,
    )
    for absent in (
        'The whole market spends',
        'geo flagged',
        'No pretest dates excluded',
    ):
      self.assertFalse(any(absent in c.text for c in heavy_checks))

    # Auto-excluded outlier geos (constraints=None) show as flagged, and full
    # map coverage renders a passing check with no missing detail.
    heavy_set.designs[hid] = dataclasses.replace(
        heavy_set.designs[hid],
        quality_check_result=self._qc(outlier_geos={'geo011'}),
    )
    all_geos = sorted(report_data.design_geos(heavy_set.designs[hid]))
    full_map, _ = self._map_config(all_geos)
    auto_checks = self._checks_for(
        design_cards.design_checks_card(
            heavy_set,
            goals=report_data.DesignGoals(),
            geo_metadata={'geo011': 'Kassel'},
            map_config=full_map,
        )[1],
        hid,
    )
    self.assertContainsSubset(
        [
            check(
                'pass',
                f'{len(all_geos)} of {len(all_geos)} geos matched a boundary'
                ' polygon',
            ),
            check('warn', '1 geo flagged by data quality checks', 'Kassel'),
        ],
        auto_checks,
    )
    self.assertFalse(any('Excluded by you' in c.text for c in auto_checks))

  def test_candidate_details_card_roster_table_and_exports(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    first_id, first_design = report_test_utils.first_design(design_set)
    second_id = next(did for did in design_set.designs if did != first_id)
    trt_geos = sorted(first_design.designs['cell_1'].treatment_geos)
    all_locs = trt_geos + sorted(first_design.control_geos)
    first_data = pd.DataFrame({
        api.DATE: [pd.Timestamp('2020-01-01')] * len(all_locs),
        api.LOCATION: all_locs,
        api.CONVERSIONS: [10.0] * len(all_locs),
    })
    # Give option 1 a missed budget, pretest data, and an excluded geo (for
    # partial targeting match); leave option 2 without data for 'n/a' shares.
    design_set.designs[first_id] = dataclasses.replace(
        first_design,
        designs={
            'cell_1': dataclasses.replace(
                first_design.designs['cell_1'], budget=15_000.0
            )
        },
        excluded_geos={'999999'},
        data=first_data,
    )
    design_set.designs[second_id] = dataclasses.replace(
        design_set.designs[second_id], data=None
    )
    last_trt_geo = trt_geos[-1]
    targeting = pd.DataFrame({
        'location': ['999999', '999999'],
        'postal_code': ['10001', '10002'],
    })
    goals = report_data.DesignGoals(
        target_mde=0.05, target_budget=12_000.0, target_cpic=1.0
    )
    summaries = report_data.design_summaries(design_set, goals)
    card = design_cards.candidate_details_card(
        design_set,
        goals=goals,
        summaries=summaries,
        currency_symbol='$',
        geo_metadata=pd.DataFrame({
            'location': [trt_geos[0], last_trt_geo, '999999'],
            'geo_name': ['Zeta Metro', 'Alpha Metro', 'Excluded Metro'],
        }),
        targeting_map=targeting,
    )
    card_spec, blocks = card
    self.assertEqual(
        (card_spec.id, card_spec.report_view), ('candidates', 'full_only')
    )
    notes = {
        b.candidate: b for b in blocks if isinstance(b, formatter.TextSpec)
    }
    self.assertEqual(set(notes), {first_id, second_id})
    self.assertTrue(all(n.detail for n in notes.values()))
    self.assertIn('Pick another option below', notes[second_id].text)
    self.assertIn('recommended design is Option 1', notes[first_id].text)

    tables = [b for b in blocks if isinstance(b, formatter.TableSpec)]
    rosters = {t.candidate: t for t in tables if t.id.startswith('roster-')}
    self.assertEqual(set(rosters), {first_id, second_id})
    self.assertEqual(rosters[first_id].collapsed_summary, 'Show all geos')
    first_rows = rosters[first_id].row_values
    self.assertEqual(
        [r[0] for r in first_rows], ['Treatment', 'Control', 'Excluded']
    )
    self.assertEqual(first_rows[0][1], str(len(trt_geos)))
    self.assertTrue(cast(str, first_rows[0][2]).endswith('%'))
    trt_names = cast(str, first_rows[0][3])
    self.assertLess(
        trt_names.index('Alpha Metro'), trt_names.index('Zeta Metro')
    )
    self.assertEqual(first_rows[2], ('Excluded', '1', '0.0%', 'Excluded Metro'))
    self.assertEqual(rosters[second_id].row_values[0][2], 'n/a')

    cands_table = next(t for t in tables if t.id == 'candidates-table')
    self.assertTrue(cands_table.selectable)
    self.assertEqual(
        cands_table.column_headers,
        (
            'Option',
            'Chance',
            'MDE',
            'Campaign spend',
            'Treatment geos',
            'Goals',
        ),
    )
    self.assertEqual(cands_table.row_ids, (second_id, first_id))
    self.assertEqual(cands_table.row_tones, ('success', 'warning'))
    self.assertIsNone(cands_table.warnings)
    self.assertEqual(
        cands_table.row_values[0],
        (
            'Option 1 (Recommended)',
            formatter.Badge('High · 88%', tone='success'),
            '2.0%',
            '$10.5k',
            '2',
            'Meets goals',
        ),
    )
    self.assertEqual(
        cands_table.row_values[1],
        (
            'Option 2',
            formatter.Badge('High · 98%', tone='success'),
            '1.5%',
            '$15.0k',
            '2',
            'Misses budget',
        ),
    )
    row_buttons = cast(
        tuple[tuple[formatter.Button, ...], ...], cands_table.row_buttons
    )
    # Partial targeting match: option 1 has no match; option 2 gets Targeting.
    self.assertEqual(
        [b.label for b in row_buttons[0]], ['Copy design ID', 'Geos CSV']
    )
    self.assertEqual(
        [b.label for b in row_buttons[1]],
        ['Copy design ID', 'Geos CSV', 'Targeting CSV'],
    )
    self.assertEqual(row_buttons[1][0].payload, first_id)
    self.assertEqual(
        row_buttons[1][1].filename, f'geox_design_{first_id[:8]}.csv'
    )
    self.assertIn('Alpha Metro', row_buttons[1][1].payload)
    self.assertEqual(
        row_buttons[1][2].filename, f'geox_targeting_{first_id[:8]}.csv'
    )
    self.assertIn('10001', row_buttons[1][2].payload)
    self.assertIn('Chance:', cands_table.description or '')
    self.assertIn('Targeting CSV:', cands_table.description or '')

    html = _render_card(card, default_candidate=summaries[0].design_id)
    self.assertIn(
        '<th scope="col" class="geox-table-actions">Export</th>', html
    )
    self.assertIn('<td class="geox-row-status">Meets goals</td>', html)

  def test_candidate_details_card_multicell_prefixes_and_fallbacks(self):
    # Same-type multi-cell uses 'Incremental spend' (matching Cards 1 and 4);
    # colliding 8-char ID prefixes fall back to full tags; mixed chance/goals
    # render 'n/a' and 'neutral' tone.
    hb_set = report_test_utils.make_design_set(
        n_candidates=2,
        types=[api.ExperimentType.HOLDBACK, api.ExperimentType.HOLDBACK],
        target_budget=12_000.0,
    )
    orig_ids = list(hb_set.designs)
    id_map = {orig_ids[0]: 'shared01_a', orig_ids[1]: 'shared01_b'}
    metrics = hb_set.design_metrics.assign(
        design_id=hb_set.design_metrics['design_id'].replace(id_map)
    )
    metrics.loc[metrics['design_id'] == 'shared01_b', 'mde_abs'] = float('nan')
    renamed_set = dataclasses.replace(
        hb_set,
        designs={
            'shared01_a': hb_set.designs[orig_ids[0]],
            'shared01_b': hb_set.designs[orig_ids[1]],
        },
        design_metrics=metrics,
    )
    goals = report_data.DesignGoals(target_budget=12_000.0, target_cpic=1.0)
    summaries = report_data.design_summaries(renamed_set, goals)
    summaries = [
        summaries[0],
        dataclasses.replace(
            summaries[1], meets_mde=None, meets_budget=None, meets_cpic=None
        ),
    ]
    _, blocks = design_cards.candidate_details_card(
        renamed_set, goals=goals, summaries=summaries, currency_symbol='$'
    )
    table = next(
        b
        for b in blocks
        if isinstance(b, formatter.TableSpec) and b.id == 'candidates-table'
    )
    self.assertEqual(
        table.column_headers,
        (
            'Option',
            'Chance',
            'MDE',
            'Incremental spend',
            'Treatment geos',
            'Goals',
        ),
    )
    self.assertIsInstance(table.row_values[0][1], formatter.Badge)
    self.assertEqual(table.row_values[1][1], 'n/a')
    self.assertEqual(table.row_tones, ('warning', 'neutral'))
    self.assertIsNone(table.warnings)
    row_buttons = cast(
        tuple[tuple[formatter.Button, ...], ...], table.row_buttons
    )
    self.assertEqual(
        [b[1].filename for b in row_buttons],
        ['geox_design_shared01_a.csv', 'geox_design_shared01_b.csv'],
    )

    # Sanitization collisions, non-ASCII stripping, short/empty IDs, and mixed
    # spend headers fall back cleanly.
    mixed_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    m_ids = list(mixed_set.designs)
    col_map = {m_ids[0]: 'us/1', m_ids[1]: 'us:1'}
    col_metrics = mixed_set.design_metrics.assign(
        design_id=mixed_set.design_metrics['design_id'].replace(col_map)
    )
    go_dark_design = dataclasses.replace(
        mixed_set.designs[m_ids[1]],
        design_config=dataclasses.replace(
            cast(api.DesignConfig, mixed_set.designs[m_ids[1]].design_config),
            experiment_types=api.ExperimentType.GO_DARK,
        ),
    )
    col_set = dataclasses.replace(
        mixed_set,
        designs={'us/1': mixed_set.designs[m_ids[0]], 'us:1': go_dark_design},
        design_metrics=col_metrics,
    )
    _, col_blocks = design_cards.candidate_details_card(
        col_set, goals=report_data.DesignGoals(), currency_symbol='$'
    )
    col_table = next(
        b
        for b in col_blocks
        if isinstance(b, formatter.TableSpec) and b.id == 'candidates-table'
    )
    self.assertIn('Spend changed', col_table.column_headers)
    col_buttons = cast(
        tuple[tuple[formatter.Button, ...], ...], col_table.row_buttons
    )
    self.assertEqual(
        [b[1].filename for b in col_buttons],
        ['geox_design_us1_1.csv', 'geox_design_us1_2.csv'],
    )

    # Empty sanitized ID falls back to option_1; non-ASCII chars are stripped;
    # single-candidate card disables selection and omits roster note.
    no_goals_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[api.ExperimentType.GO_DARK, api.ExperimentType.HEAVY_UP],
        target_budget=None,
    )
    sole_id = next(iter(no_goals_set.designs))
    for bad_id, expected_tag in (('///', 'option_1'), ('münchen', 'mnchen')):
      single_set = dataclasses.replace(
          no_goals_set,
          designs={bad_id: no_goals_set.designs[sole_id]},
          design_metrics=no_goals_set.design_metrics.assign(design_id=bad_id),
      )
      unmatched = pd.DataFrame({'location': ['no-match'], 'postal_code': ['1']})
      _, minimal_blocks = design_cards.candidate_details_card(
          single_set,
          goals=report_data.DesignGoals(),
          currency_symbol='€',
          targeting_map=report_data.index_targeting_map(unmatched),
      )
      self.assertEmpty(
          [b for b in minimal_blocks if isinstance(b, formatter.TextSpec)]
      )
      minimal = next(
          b
          for b in minimal_blocks
          if isinstance(b, formatter.TableSpec) and b.id == 'candidates-table'
      )
      self.assertFalse(minimal.selectable)
      self.assertIsNone(minimal.row_ids)
      self.assertEqual(
          minimal.warnings,
          (
              'No targeting_map rows matched any geo in these designs, so'
              ' Targeting CSV exports were omitted.',
          ),
      )
      self.assertEqual(
          minimal.column_headers,
          ('Option', 'MDE', 'Spend changed', 'Treatment geos'),
      )
      self.assertIsNone(minimal.row_tones)
      self.assertNotIn('Chance:', minimal.description or '')
      self.assertNotIn('Targeting CSV:', minimal.description or '')
      min_buttons = cast(
          tuple[tuple[formatter.Button, ...], ...], minimal.row_buttons
      )
      self.assertEqual(
          [b.label for b in min_buttons[0]], ['Copy design ID', 'Geos CSV']
      )
      self.assertEqual(
          min_buttons[0][1].filename, f'geox_design_{expected_tag}.csv'
      )

  def test_executive_visuals_card_with_map_and_multicandidate(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    design_ids = list(design_set.designs)
    first_design = design_set.designs[design_ids[0]]
    all_geos = sorted(report_data.design_geos(first_design))
    # Leave out one geo to trigger missing-polygon warning, and mark one
    # excluded geo identically across both candidates.
    excluded_geo = all_geos[-1]
    missing_poly_geo = all_geos[-2]
    for idx, design_id in enumerate(design_ids):
      design = design_set.designs[design_id]
      trt = {all_geos[0], all_geos[1 + idx]}
      ctrl = set(all_geos) - trt - {excluded_geo}
      data = cast(pd.DataFrame, design.data).copy()
      data['conversions'] = [
          500.0 if str(loc) == all_geos[1 + idx] else 100.0
          for loc in data['location']
      ]
      design_set.designs[design_id] = dataclasses.replace(
          design,
          designs={
              'cell_1': dataclasses.replace(
                  design.designs['cell_1'], treatment_geos=trt
              )
          },
          control_geos=ctrl,
          excluded_geos={excluded_geo},
          data=data,
      )

    poly_geos = [g for g in all_geos if g != missing_poly_geo]
    map_config, geo_meta = self._map_config(
        poly_geos, [f'City {g}' for g in poly_geos]
    )
    meta_df = pd.DataFrame({
        'location': all_geos,
        'geo_name': [geo_meta.get(g, f'Missing {g}') for g in all_geos],
    })
    goals = report_data.DesignGoals(target_mde=0.05)
    summaries = report_data.design_summaries(design_set, goals)
    card_spec, blocks = design_cards.executive_visuals_card(
        design_set,
        goals=goals,
        summaries=summaries,
        geo_metadata=meta_df,
        map_config=map_config,
    )
    self.assertEqual(
        (card_spec.id, card_spec.report_view),
        ('executive-visuals', 'executive_only'),
    )
    row = next(b for b in blocks if isinstance(b, formatter.RowSpec))
    self.assertIn(
        f'1 geo has no matching boundary polygon and will be omitted from the'
        f' map: Missing {missing_poly_geo} ({missing_poly_geo}).',
        cast(Sequence[str], row.warnings),
    )
    self.assertEqual(row.infos, (f'Excluded geos: City {excluded_geo}',))
    map_spec = cast(formatter.ChartSpec, row.specs[0])
    self.assertEqual(map_spec.id, 'exec-geo-map')
    self.assertIsNone(map_spec.description)
    cand_descs = cast(Mapping[str, str], map_spec.candidate_descriptions)
    self.assertEqual(
        set(cand_descs), {summaries[0].design_id, summaries[1].design_id}
    )
    n_ctrl = len(all_geos) - 3
    self.assertIn(f'City {all_geos[1]}', cand_descs[design_ids[0]])
    self.assertIn(f'{n_ctrl} control geos.', cand_descs[design_ids[0]])
    sens_specs = [cast(formatter.ChartSpec, s) for s in row.specs[1:]]
    self.assertEqual(
        [s.candidate for s in sens_specs], [s.design_id for s in summaries]
    )
    self.assertEqual(
        [l.candidate for l in map_spec.legends],
        [s.design_id for s in summaries],
    )
    self.assertEmpty([b for b in blocks if isinstance(b, formatter.LegendSpec)])

    html = _render_card(
        (card_spec, blocks), default_candidate=summaries[0].design_id
    )
    chart_specs = _extract_chart_specs(html)
    self.assertEqual(
        list(chart_specs),
        ['exec-geo-map', 'exec-sensitivity-1', 'exec-sensitivity-2'],
    )
    self.assertNotIn('subtitle', chart_specs['exec-sensitivity-1']['title'])
    self.assertIn('meeting your 5.0% sensitivity goal.', html)
    map_embed_idx = html.index('<chart-embed id="exec-geo-map"></chart-embed>')
    map_legend_idx = html.index('<ul class="geox-legend">', map_embed_idx)
    map_guide_idx = html.index('<div class="geox-guide-inline">', map_embed_idx)
    self.assertLess(map_embed_idx, map_legend_idx)
    self.assertLess(map_legend_idx, map_guide_idx)

    # Full polygon coverage emits no warning; >= 6 excluded geos truncate at 5;
    # disjoint pretest data omits "and pretest conversions" from the map guide;
    # narrow miss aligns decimals across takeaway and reading guide.
    full_map, full_meta = self._map_config(
        all_geos, [f'City {g}' for g in all_geos]
    )
    many_excl = set(all_geos[-6:])
    unrelated_data = pd.DataFrame({
        'date': [pd.Timestamp('2024-01-01')],
        'location': ['unrelated_geo'],
        'conversions': [100.0],
    })
    full_set = dataclasses.replace(
        design_set,
        designs={
            design_ids[0]: dataclasses.replace(
                design_set.designs[design_ids[0]],
                control_geos=set(all_geos)
                - {all_geos[0], all_geos[1]}
                - many_excl,
                excluded_geos=many_excl,
                data=unrelated_data,
            )
        },
        design_metrics=design_set.design_metrics[
            design_set.design_metrics['design_id'] == design_ids[0]
        ],
    )
    narrow_goal = report_data.DesignGoals(target_mde=0.025)
    narrow_summary = dataclasses.replace(
        summaries[0], max_mde=0.0254, meets_mde=False
    )
    _, full_blocks = design_cards.executive_visuals_card(
        full_set,
        goals=narrow_goal,
        summaries=[narrow_summary],
        geo_metadata=full_meta,
        map_config=full_map,
    )
    full_row = next(b for b in full_blocks if isinstance(b, formatter.RowSpec))
    self.assertIsNone(full_row.warnings)
    full_info = cast(Sequence[str], full_row.infos)[0]
    self.assertIn('and 1 more', full_info)
    full_map_spec = cast(formatter.ChartSpec, full_row.specs[0])
    self.assertTrue(
        cast(str, full_map_spec.reading_guide).endswith(
            'Hover a geo for its group.'
        )
    )
    full_sens_spec = cast(formatter.ChartSpec, full_row.specs[1])
    self.assertIn('2.54%', cast(str, full_sens_spec.description))
    self.assertIn('2.54%', cast(str, full_sens_spec.reading_guide))

    # Differing excluded_geos emit per-candidate TextSpecs; single takeaway uses
    # shared description; NaN MDE keeps legends inside map_spec with no extra
    # top-level LegendSpecs.
    design_set.designs[design_ids[1]] = dataclasses.replace(
        design_set.designs[design_ids[1]], excluded_geos=set()
    )
    nan_summaries = [
        dataclasses.replace(s, max_mde=float('nan')) for s in summaries
    ]
    _, mixed_blocks = design_cards.executive_visuals_card(
        design_set,
        goals=report_data.DesignGoals(),
        summaries=[nan_summaries[0]],
        geo_metadata=meta_df,
        map_config=map_config,
    )
    mixed_row = next(
        b for b in mixed_blocks if isinstance(b, formatter.RowSpec)
    )
    shared_map = cast(formatter.ChartSpec, mixed_row.specs[0])
    self.assertLen(mixed_row.specs, 2)
    fallback_callout = cast(formatter.CalloutSpec, mixed_row.specs[1])
    self.assertEqual(fallback_callout.tone, 'warning')
    self.assertEqual(fallback_callout.candidate, design_ids[0])
    self.assertIn('MDE could not be evaluated', fallback_callout.text)
    self.assertIsNotNone(shared_map.description)
    self.assertIsNone(shared_map.candidate_descriptions)
    self.assertLen(shared_map.legends, 1)
    self.assertEmpty(
        [b for b in mixed_blocks if isinstance(b, formatter.LegendSpec)]
    )

    _, diff_excl_blocks = design_cards.executive_visuals_card(
        design_set,
        goals=goals,
        summaries=summaries,
        geo_metadata=meta_df,
        map_config=map_config,
    )
    diff_row = next(
        b for b in diff_excl_blocks if isinstance(b, formatter.RowSpec)
    )
    self.assertIsNone(diff_row.infos)
    excl_texts = [
        b for b in diff_excl_blocks if isinstance(b, formatter.TextSpec)
    ]
    self.assertLen(excl_texts, 1)
    self.assertEqual(excl_texts[0].candidate, design_ids[0])

  def test_executive_visuals_card_without_map_and_edge_cases(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2,
        types=[api.ExperimentType.GO_DARK, api.ExperimentType.HEAVY_UP],
        target_budget=None,
    )
    design_ids = list(design_set.designs)
    shared_ctrl = set.intersection(
        *({str(g) for g in d.control_geos} for d in design_set.designs.values())
    )
    excluded = sorted(shared_ctrl)[-1]
    for did in design_ids:
      design_set.designs[did] = dataclasses.replace(
          design_set.designs[did],
          control_geos=set(design_set.designs[did].control_geos) - {excluded},
          excluded_geos={excluded},
      )
    goals = report_data.DesignGoals(target_mde=0.005)
    # summaries=None computes summaries internally; shared excluded_geos emit
    # an unscoped detail TextSpec when map_config is None.
    card = design_cards.executive_visuals_card(design_set, goals=goals)
    shared_notes = [
        b
        for b in card[1]
        if isinstance(b, formatter.TextSpec)
        and b.detail
        and b.candidate is None
    ]
    self.assertLen(shared_notes, 1)
    self.assertIn(f'Excluded geos: {excluded}', shared_notes[0].text)
    html = _render_card(card, default_candidate=design_ids[0])
    self.assertIn('Map boundaries not configured', html)
    self.assertIn(
        'Pass map_config and geo_metadata from map_config_from_table(...)', html
    )
    self.assertIn('<ul class="geox-legend">', html)
    self.assertIn('missing your 0.5% sensitivity goal.', html)
    chart_specs = _extract_chart_specs(html)
    self.assertEqual(
        list(chart_specs),
        ['exec-sensitivity-1', 'exec-sensitivity-2'],
    )
    self.assertIn(
        'Least-sensitive cell',
        chart_specs['exec-sensitivity-1']['title']['subtitle'],
    )

    # Differing excluded_geos without a map emit candidate-scoped TextSpecs.
    design_set.designs[design_ids[1]] = dataclasses.replace(
        design_set.designs[design_ids[1]], excluded_geos=set()
    )
    diff_card = design_cards.executive_visuals_card(design_set, goals=goals)
    cand_notes = [
        b
        for b in diff_card[1]
        if isinstance(b, formatter.TextSpec) and b.detail
    ]
    self.assertLen(cand_notes, 1)
    self.assertEqual(cand_notes[0].candidate, design_ids[0])

    # Non-finite MDE renders a candidate-scoped warning callout beside legends,
    # and tied multi-cell MDEs list all bottleneck cells in the subtitle.
    summaries = report_data.design_summaries(design_set, goals)
    tied_cells = {
        k: dataclasses.replace(v, mde=0.04)
        for k, v in summaries[0].cells.items()
    }
    tied_summary = dataclasses.replace(
        summaries[0], cells=tied_cells, max_mde=0.04
    )
    nan_summary = dataclasses.replace(summaries[1], max_mde=float('nan'))
    mixed_card = design_cards.executive_visuals_card(
        design_set,
        goals=report_data.DesignGoals(),
        summaries=[tied_summary, nan_summary],
    )
    mixed_row = next(
        b for b in mixed_card[1] if isinstance(b, formatter.RowSpec)
    )
    callouts = [
        b for b in mixed_row.specs if isinstance(b, formatter.CalloutSpec)
    ]
    self.assertLen(callouts, 1)
    self.assertEqual(callouts[0].candidate, nan_summary.design_id)
    self.assertIn('MDE could not be evaluated', callouts[0].text)
    mixed_html = _render_card(
        mixed_card, default_candidate=tied_summary.design_id
    )
    mixed_specs = _extract_chart_specs(mixed_html)
    self.assertEqual(list(mixed_specs), ['exec-sensitivity-1'])
    self.assertEqual(
        mixed_specs['exec-sensitivity-1']['title']['subtitle'],
        'Least-sensitive cells: '
        + ', '.join(c.label for c in tied_cells.values()),
    )
    self.assertIn('Map boundaries not configured', mixed_html)
    self.assertIn('<ul class="geox-legend">', mixed_html)

    with self.assertRaisesRegex(ValueError, 'at least one scored candidate'):
      design_cards.executive_visuals_card(
          api.DesignSet(designs={}, design_metrics=pd.DataFrame()),
          goals=report_data.DesignGoals(),
      )


class DataQualityCardTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # No test mutates these, so they are built once.
    cls.design = report_test_utils.make_quality_design()
    cls.geos = report_test_utils.locations(len(report_test_utils.DMA_CODES))
    cls.map_config, cls.names = maps.map_config_from_table(
        report_test_utils.boundary_table(cls.geos),
        region_name='United States',
    )

  def _render_quality(
      self,
      card: tuple[formatter.CardSpec, tuple[formatter.Spec, ...]] | None,
  ) -> str:
    """Renders the data quality card and returns its unescaped HTML page."""
    if card is None:
      self.fail('data_quality_card returned no card.')
    return _render_card(card, unescape=True)

  def test_card_with_map_findings_table_and_suggestions(self):
    page = self._render_quality(
        design_cards.data_quality_card(
            self.design,
            names=self.names,
            map_config=self.map_config,
            currency_symbol='$',
        )
    )

    for expected in (
        '<card id="quality" data-report-view="full_only">',
        report_text.QUALITY_TITLE,
        report_text.FLAGGED_GEOS_NOTE.format(f'Geo {_FLAGGED}'),
        report_text.FLAGGED_DATES_NOTE.format(
            report_text.short_date(_SPIKE.date(), include_year=True)
        ),
        report_text.USER_EXCLUDED_GEOS_NOTE.format(f'Geo {_USER_GEO}'),
        report_text.EXCLUDED_DATES_NOTE.format(
            f'{report_text.short_date(_SPIKE.date(), include_year=True)}, '
            f'{report_text.short_date(_USER_DATE.date(), include_year=True)}'
        ),
        report_text.usable_geos_takeaway(12, 1, 1, 1),
        report_text.unusual_periods_takeaway(
            [_SPIKE, _USER_DATE], is_weekly=False
        ),
        report_text.FLAGGED_TABLE_TITLE,
        # The table shows the flagged date like the banner above it.
        f'<td>{report_text.short_date(_SPIKE.date(), include_year=True)}</td>',
        f'Geo {_FLAGGED} ({_FLAGGED})',
        f'Geo {_EMPTY} ({_EMPTY})',
        report_text.AUTO_EXCLUDED_STATUS,
        report_text.SUGGESTED_STATUS,
        (
            f"geox.Constraints(excluded_geos={{'{_EMPTY}', '{_USER_GEO}'}},"
            f" excluded_dates={{pd.Timestamp('{_USER_DATE:%Y-%m-%d}')}},"
            " budget_constraint={'cell_1': geox.Budget(budget=12000.0)})"
        ),
        report_text.COPY_CONSTRAINTS_LABEL,
        report_text.DOCS_DATA_QUALITY,
        # Of the three geos with tracking gaps, the flagged one is excluded.
        report_text.tracking_gaps_takeaway(
            [f'Geo {_EMPTY}', f'Geo {_FLAGGED}', f'Geo {_GAP}'], n_excluded=1
        ),
        # The spike that every geo shares on the excluded date is not scored.
        # Besides the gap week, the noise of the seeded fixture makes a week
        # of three other geos unusual; the takeaway names the first three.
        (
            '4 geo-weeks deviate strongly (|z| > 3), most often in Geo'
            f' 200501, Geo 200602, Geo {_GAP}.'
        ),
    ):
      self.assertIn(expected, page)
    specs = _extract_chart_specs(page)
    self.assertCountEqual(
        specs,
        ['quality-map', 'quality-totals', 'tracking-gaps', 'unusual-weeks'],
    )
    self.assertEqual(
        specs['quality-totals']['vconcat'][0]['layer'][0]['encoding']['y'][
            'title'
        ],
        'Daily spend ($)',
    )
    # Only the geo without conversions is still in the design.
    self.assertEqual(
        page.count('<tr class="chart-table-row-values geox-row-warning">'), 1
    )
    # Findings span full width above the map-and-totals row, and the
    # constraints come before the table and its note.
    self.assertLess(
        page.index(
            '<p class="warning-text">Geos flagged by data quality checks:'
        ),
        page.index('<div class="geox-row">'),
    )
    self.assertLess(
        page.index(
            f'<p class="info-text">User-excluded geos: Geo {_USER_GEO}'
        ),
        page.index('<div class="geox-row">'),
    )
    self.assertLess(
        page.index('<div class="geox-row">'),
        page.index('<chart-embed id="quality-map">'),
    )
    self.assertIn(
        f'<p class="info-text">{report_text.SUGGESTION_LEAD}'
        ' <code class="geox-code">geox.Constraints(',
        page,
    )
    self.assertIn('class="geox-button geox-button-inline"', page)
    self.assertLess(
        page.index(report_text.COPY_CONSTRAINTS_LABEL),
        page.index(report_text.FLAGGED_TABLE_TITLE),
    )
    self.assertLess(
        page.index(report_text.FLAGGED_TABLE_TITLE),
        page.index(report_text.QUALITY_TABLE_NOTE),
    )

  def test_missing_boundary_polygon_warns_on_map(self):
    missing_geo = self.geos[0]
    map_config, names = maps.map_config_from_table(
        report_test_utils.boundary_table(self.geos[1:]),
        region_name='United States',
    )
    page = self._render_quality(
        design_cards.data_quality_card(
            self.design, names=names, map_config=map_config
        )
    )

    warning = (
        '1 geo has no matching boundary polygon and will be omitted from the'
        f' map: {missing_geo}.'
    )
    self.assertIn(f'<p class="warning-text">{warning}</p>', page)
    self.assertLess(page.index(warning), page.index('<div class="geox-row">'))

  def test_long_date_lists_are_capped_in_findings(self):
    extra_dates = {
        _USER_DATE + datetime.timedelta(days=365 + day) for day in range(10)
    }
    design = dataclasses.replace(
        self.design, excluded_dates={*self.design.excluded_dates, *extra_dates}
    )
    page = self._render_quality(
        design_cards.data_quality_card(design, names=self.names)
    )

    shown = ', '.join(
        report_text.short_date(date, include_year=True)
        for date in sorted(design.excluded_dates)[:8]
    )
    self.assertIn(
        report_text.EXCLUDED_DATES_NOTE.format(f'{shown}, and 4 more'), page
    )

  def test_flags_the_design_kept_are_suggested(self):
    design = report_test_utils.make_quality_design(auto_exclude=False)
    page = self._render_quality(
        design_cards.data_quality_card(design, names={})
    )

    self.assertIn(report_text.NOT_EXCLUDED_STATUS, page)
    self.assertNotIn(report_text.AUTO_EXCLUDED_STATUS, page)
    # The flagged geo and date and the geo without conversions stay in.
    self.assertEqual(
        page.count('<tr class="chart-table-row-values geox-row-warning">'), 3
    )
    self.assertIn(
        f"geox.Constraints(excluded_geos={{'{_EMPTY}', '{_FLAGGED}',"
        f" '{_USER_GEO}'}},"
        f" excluded_dates={{pd.Timestamp('{_SPIKE:%Y-%m-%d}'),"
        f" pd.Timestamp('{_USER_DATE:%Y-%m-%d}')}},"
        " budget_constraint={'cell_1': geox.Budget(budget=12000.0)})",
        page,
    )
    # Without boundaries the card shows the usable-data callout in the row,
    # before the totals chart, with findings spanning full width above it.
    self.assertIn('9 of 12 geos have usable data', page)
    self.assertNotIn('quality-map', _extract_chart_specs(page))
    positions = [
        page.index(marker)
        for marker in (
            '<p class="warning-text">',
            '<div class="geox-row">',
            '<div class="geox-callout geox-tone-info"',
            report_text.USABLE_GEOS_TITLE,
            '<chart-embed id="quality-totals">',
        )
    ]
    self.assertEqual(positions, sorted(positions))

  def test_auto_excluded_flags_without_empty_geos_omit_suggestions(self):
    data = cast(pd.DataFrame, self.design.data)
    design = dataclasses.replace(
        self.design, data=data[data['location'] != _EMPTY]
    )
    page = self._render_quality(
        design_cards.data_quality_card(design, names={})
    )

    self.assertIn(report_text.FLAGGED_TABLE_TITLE, page)
    self.assertIn(report_text.AUTO_EXCLUDED_STATUS, page)
    self.assertNotIn('geox.Constraints(', page)
    self.assertNotIn(report_text.COPY_CONSTRAINTS_LABEL, page)

  def test_weekly_design_uses_weekly_copy_and_tooltips(self):
    data = cast(pd.DataFrame, self.design.data)
    weekly_data = data[data['date'].dt.dayofweek == 0].copy()
    # The Monday weeks of the flagged and user-excluded days.
    flagged_week = _SPIKE.to_period('W-SUN').start_time
    user_week = _USER_DATE.to_period('W-SUN').start_time
    config = dataclasses.replace(
        cast(api.DesignConfig, self.design.design_config),
        time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=4),
    )
    constraints = dataclasses.replace(
        cast(api.Constraints, self.design.constraints),
        excluded_dates={user_week},
    )
    result = dataclasses.replace(
        cast(api.QualityCheckResult, self.design.quality_check_result),
        outlier_dates={flagged_week},
    )
    weekly_design = dataclasses.replace(
        self.design,
        data=weekly_data,
        design_config=config,
        constraints=constraints,
        excluded_dates={flagged_week, user_week},
        quality_check_result=result,
    )
    page = self._render_quality(
        design_cards.data_quality_card(
            weekly_design, names=self.names, map_config=self.map_config
        )
    )

    self.assertIn(report_text.unusual_periods_title(is_weekly=True), page)
    self.assertIn('Weekly totals', page)
    self.assertIn(report_text.flagged_date_finding(is_weekly=True), page)
    self.assertIn(
        report_text.unusual_periods_takeaway(
            [flagged_week, user_week], is_weekly=True
        ),
        page,
    )
    specs = _extract_chart_specs(page)
    self.assertCountEqual(
        specs,
        ['quality-map', 'quality-totals', 'tracking-gaps', 'unusual-weeks'],
    )
    map_tooltips = [
        tooltip['title']
        for tooltip in specs['quality-map']['layer'][1]['encoding']['tooltip']
    ]
    self.assertIn('Avg weekly conversions', map_tooltips)
    self.assertEqual(
        specs['quality-totals']['vconcat'][1]['layer'][0]['encoding']['y'][
            'title'
        ],
        'Weekly conversions',
    )

  def test_clean_data_has_no_findings_table_or_suggestions(self):
    problem_geos = (_FLAGGED, _EMPTY, _GAP)
    data = cast(pd.DataFrame, self.design.data)
    clean = dataclasses.replace(
        self.design,
        data=data[~data['location'].isin(problem_geos)],
        excluded_geos=set(),
        excluded_dates=set(),
        constraints=api.Constraints(),
        quality_check_result=None,
        geo_stratum_labels=None,
    )
    page = self._render_quality(
        design_cards.data_quality_card(clean, names={})
    )

    self.assertIn(report_text.usable_geos_takeaway(9, 0, 0, 0), page)
    self.assertIn(
        report_text.unusual_periods_takeaway([], is_weekly=False), page
    )
    self.assertIn(report_text.tracking_gaps_takeaway([], n_excluded=0), page)
    for unexpected in (
        '<p class="warning-text">',
        '<p class="info-text">',
        report_text.FLAGGED_TABLE_TITLE,
        'Constraints(',
    ):
      self.assertNotIn(unexpected, page)

  @parameterized.named_parameters(
      (
          'dates_after_the_pretest',
          (),
          (pd.Timestamp('2020-06-01'),),
          report_text.unusual_periods_takeaway(
              [_SPIKE, _USER_DATE], is_weekly=False
          ),
          "pd.Timestamp('2020-06-01')",
      ),
      (
          'geos_outside_the_data',
          ('299998',),
          (),
          report_text.usable_geos_takeaway(12, 1, 1, 1),
          "'299998'",
      ),
  )
  def test_exclusions_outside_the_pretest_data(
      self, geos, dates, takeaway, code
  ):
    # As `run_design` does, the design excludes what its constraints exclude.
    constraints = cast(api.Constraints, self.design.constraints)
    design = dataclasses.replace(
        self.design,
        constraints=dataclasses.replace(
            constraints,
            excluded_geos={*constraints.excluded_geos, *geos},
            excluded_dates={*constraints.excluded_dates, *dates},
        ),
        excluded_geos={*self.design.excluded_geos, *geos},
        excluded_dates={*self.design.excluded_dates, *dates},
    )
    page = self._render_quality(
        design_cards.data_quality_card(design, names={})
    )

    # The takeaway counts only the pretest data, while the constraints code
    # keeps every exclusion of the user's.
    self.assertIn(takeaway, page)
    self.assertIn(code, page)

  @parameterized.named_parameters(
      # Jan 1 to 26 hold 3 full calendar weeks, fewer than the 4 needed.
      ('three_weeks', '2020-01-27', ['quality-totals']),
      (
          'four_weeks',
          '2020-02-03',
          ['quality-totals', 'tracking-gaps', 'unusual-weeks'],
      ),
  )
  def test_heatmaps_need_four_pretest_weeks(self, cutoff, expected):
    data = cast(pd.DataFrame, self.design.data)
    short = dataclasses.replace(
        self.design, data=data[data['date'] < pd.Timestamp(cutoff)]
    )
    page = self._render_quality(
        design_cards.data_quality_card(short, names={})
    )
    self.assertCountEqual(_extract_chart_specs(page), expected)

  def test_without_pretest_data(self):
    design = dataclasses.replace(self.design, data=None)
    self.assertIsNone(design_cards.data_quality_card(design, names={}))


def _comparison_set(
    cells: int = 1,
    time_granularity: api.TimeGranularity = api.TimeGranularity.DAILY,
) -> api.DesignSet:
  """Three candidates with pretest conversions, spend and counterfactuals."""
  return report_test_utils.make_design_set(
      n_candidates=3,
      cells=cells,
      include_metrics=True,
      time_granularity=time_granularity,
      drift=10.0,
  )


def _default_goals(
    design_set: api.DesignSet, **goals: Any
) -> report_data.DesignGoals:
  """`goals`, with the budget and iCPA goals defaulted from the design."""
  _, design = report_test_utils.first_design(design_set)
  return report_data.default_goals(design, report_data.DesignGoals(**goals))


def _comparison_card(
    design_set: api.DesignSet,
    goals: report_data.DesignGoals,
    names: Mapping[str, str] | None = None,
    **kwargs: Any,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  return design_cards.candidate_comparison_card(
      design_set,
      goals=goals,
      summaries=report_data.design_summaries(design_set, goals),
      names=names or {},
      currency_symbol='$',
      **kwargs,
  )


def _map_designs(
    design_set: api.DesignSet, fn: Callable[[str, api.Design], api.Design]
) -> api.DesignSet:
  """Copy of `design_set` with `fn(design_id, design)` for each design."""
  return dataclasses.replace(
      design_set,
      designs={
          design_id: fn(design_id, design)
          for design_id, design in design_set.designs.items()
      },
  )


def _with_cell_1(design: api.Design, **changes: Any) -> api.Design:
  """Copy of `design` with `changes` to its `cell_1` design."""
  return dataclasses.replace(
      design,
      designs={
          'cell_1': dataclasses.replace(design.designs['cell_1'], **changes)
      },
  )


def _mixed_single_cell_set() -> api.DesignSet:
  """A holdback candidate and a go-dark candidate in one design set."""
  holdback = report_test_utils.make_design_set(n_candidates=1)
  go_dark = report_test_utils.make_design_set(
      n_candidates=1, types=[api.ExperimentType.GO_DARK]
  )
  _, go_dark_design = report_test_utils.first_design(go_dark)
  go_dark_id = 'cand0001-0000-0000-0000-000000000000'
  return api.DesignSet(
      designs={**holdback.designs, go_dark_id: go_dark_design},
      design_metrics=pd.concat(
          [
              cast(pd.DataFrame, holdback.design_metrics),
              cast(pd.DataFrame, go_dark.design_metrics).assign(
                  design_id=go_dark_id
              ),
          ],
          ignore_index=True,
      ),
  )


def _layout(blocks: Sequence[formatter.Spec | None]) -> list[Any]:
  """IDs (or type names) of the blocks, as nested lists for rows."""
  return [
      _layout(block.specs)
      if isinstance(block, formatter.RowSpec)
      else getattr(block, 'id', '') or type(block).__name__
      for block in blocks
      if block is not None
  ]


def _specs_by_id(blocks: Sequence[formatter.Spec]) -> dict[str, Any]:
  """Charts and tables among the blocks and their rows, by ID."""
  specs = {}
  for block in blocks:
    children = block.specs if isinstance(block, formatter.RowSpec) else [block]
    for spec in children:
      if isinstance(spec, (formatter.ChartSpec, formatter.TableSpec)):
        specs[spec.id] = spec
  return specs


class CandidateComparisonCardTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.design_set = _comparison_set()
    cls.card_spec, cls.blocks = _comparison_card(
        cls.design_set, _default_goals(cls.design_set)
    )
    cls.specs = _specs_by_id(cls.blocks)
    # The fixture's candidates rank in design order.
    cls.design_ids = list(cls.design_set.designs)

  def test_guide_notes_candidates_without_an_icpa(self):
    metrics = cast(pd.DataFrame, self.design_set.design_metrics).copy()
    first = metrics['design_id'] == self.design_ids[0]
    metrics.loc[first, 'mde_abs'] = math.nan
    design_set = dataclasses.replace(self.design_set, design_metrics=metrics)
    _, blocks = _comparison_card(design_set, _default_goals(design_set))
    guide = _specs_by_id(blocks)['tradeoff-chart'].reading_guide
    self.assertIn(
        'Candidates without a max detectable CpIC are left out', guide
    )
    # Every candidate in the unchanged fixture has an iCPA, so no note.
    self.assertNotIn('left out', self.specs['tradeoff-chart'].reading_guide)

  def test_card_lays_out_the_comparison(self):
    self.assertEqual(
        self.card_spec,
        formatter.CardSpec(
            id='comparison',
            title=report_text.COMPARISON_TITLE,
            report_view='full_only',
            cue=report_text.COMPARISON_CUE,
        ),
    )
    self.assertEqual(
        _layout(self.blocks),
        [
            ['candidate-table', 'tradeoff-chart'],
            ['largest-geos'],
            ['pretest-fit', 'aa-drift'],
            'SectionSpec',
            'power-simulator',
            'CalloutSpec',
        ],
    )

  def test_single_candidate_skips_the_comparison_but_keeps_the_simulator(
      self,
  ):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    card_spec, blocks = _comparison_card(
        design_set,
        _default_goals(design_set),
        map_blocks=[formatter.TextSpec('Map'), formatter.TextSpec('Legend')],
    )
    self.assertIsNone(card_spec.cue)
    # The map row and the pretest-series note stay, followed by the power
    # simulator; the ranked table and tradeoff chart go.
    self.assertEqual(
        _layout(blocks),
        [
            [['TextSpec', 'TextSpec']],
            'TextSpec',
            'SectionSpec',
            'power-simulator',
            'CalloutSpec',
        ],
    )

  def test_design_icpa_alone_is_not_named_as_a_goal(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=3, target_budget=None
    )
    # A design iCPA too high for any candidate to detect.
    goals = report_data.DesignGoals(target_cpic=100.0, cpic_from_design=True)
    summaries = report_data.design_summaries(design_set, goals)
    self.assertFalse(any(s.feasible for s in summaries))
    _, blocks = _comparison_card(design_set, goals)
    takeaways = _specs_by_id(blocks)['tradeoff-chart'].candidate_descriptions
    for summary in summaries:
      self.assertEqual(
          takeaways[summary.design_id],
          report_text.tradeoff_takeaway(
              summary.rank,
              mde=summary.max_mde,
              spend=summary.total_spend,
              spend_label='Campaign spend',
              meets_goals=None,
              currency_symbol='$',
          ),
      )

  def test_design_icpa_miss_does_not_fail_the_users_mde_goal(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=3, target_budget=None
    )
    # Every candidate meets the user's MDE goal but misses an iCPA that was
    # filled in from the design.
    goals = report_data.DesignGoals(
        target_mde=0.05, target_cpic=100.0, cpic_from_design=True
    )
    summaries = report_data.design_summaries(design_set, goals)
    self.assertTrue(all(s.meets_mde for s in summaries))
    self.assertFalse(any(s.feasible for s in summaries))
    _, blocks = _comparison_card(design_set, goals)
    takeaways = _specs_by_id(blocks)['tradeoff-chart'].candidate_descriptions
    for summary in summaries:
      self.assertEqual(
          takeaways[summary.design_id],
          report_text.tradeoff_takeaway(
              summary.rank,
              mde=summary.max_mde,
              spend=summary.total_spend,
              spend_label='Campaign spend',
              meets_goals=True,
              currency_symbol='$',
          ),
      )

  def test_map_blocks_stack_beside_the_largest_geos(self):
    _, blocks = _comparison_card(
        self.design_set,
        _default_goals(self.design_set),
        map_blocks=[formatter.TextSpec('Map'), formatter.TextSpec('Legend')],
    )
    self.assertEqual(
        _layout(blocks)[1], [['TextSpec', 'TextSpec'], 'largest-geos']
    )

  def test_ranked_table(self):
    # Reverse design_metrics so ranking (feasible cand1, cand0, then infeasible
    # cand2) differs from design order, and vary p_value + r2 across rows.
    design_set = report_test_utils.with_metric(
        self.design_set, 'cell_1', 'r2', 0.799
    )
    p_values = dict(zip(self.design_ids, (0.01, 0.5, float('nan'))))
    design_set = _map_designs(
        dataclasses.replace(
            design_set,
            design_metrics=cast(
                pd.DataFrame, design_set.design_metrics
            ).iloc[::-1],
        ),
        lambda design_id, design: _with_cell_1(
            design, p_value=p_values[design_id]
        ),
    )
    cand0, cand1, cand2 = self.design_ids
    _, blocks = _comparison_card(design_set, _default_goals(design_set))
    table = _specs_by_id(blocks)['candidate-table']

    self.assertEqual(
        table.column_headers,
        (
            'Option',
            'Chance',
            'MDE',
            'Campaign spend',
            'Max CpIC',
            'Share',
            'Fit R²',
            'AA',
        ),
    )
    self.assertEqual(table.row_ids, (cand1, cand0, cand2))
    self.assertEqual(
        table.row_values,
        (
            (
                '★ Option 1',
                'High · 88%',
                '2.0%',
                '$10.5k',
                '$1.14',
                '12%',
                '0.799',
                '✓',
            ),
            (
                'Option 2',
                'High · 98%',
                '1.5%',
                '$8.0k',
                '$1.50',
                '11%',
                '0.799',
                '✗',
            ),
            (
                'Option 3',
                'Medium · 74%',
                '2.5%',
                '$13.0k',
                '$0.92',
                '13%',
                '0.799',
                'n/a',
            ),
        ),
    )
    self.assertEqual(table.row_tones, ('success', 'error', 'neutral'))
    self.assertTrue(table.selectable)
    self.assertIsNone(table.description)
    self.assertEqual(
        table.reading_guide,
        report_text.ranked_table_guide(
            with_chance=True, has_budget=True, has_target_cpic=False
        ),
    )
    self.assertEqual(list(table.candidate_descriptions), [cand1, cand0, cand2])

  def test_ranked_table_drops_the_chance_without_an_icpa_goal(self):
    _, blocks = _comparison_card(
        self.design_set, report_data.DesignGoals(target_mde=0.05)
    )
    table = _specs_by_id(blocks)['candidate-table']
    self.assertNotIn('Chance', table.column_headers)
    self.assertEqual(
        table.reading_guide, report_text.ranked_table_guide(with_chance=False)
    )

  def test_design_default_icpa_uses_planned_spend_and_no_goal_verdict(self):
    # No budget goal and no explicit user goals: only the design's iCPA.
    design_set = report_test_utils.make_design_set(
        n_candidates=3, target_budget=None
    )
    _, blocks = _comparison_card(design_set, _default_goals(design_set))
    specs = _specs_by_id(blocks)
    first_id = next(iter(design_set.designs))
    self.assertEqual(
        specs['candidate-table'].reading_guide,
        report_text.ranked_table_guide(
            with_chance=True, has_budget=False, has_target_cpic=False
        ),
    )
    self.assertEndsWith(
        specs['candidate-table'].candidate_descriptions[first_id],
        'of a conclusive result at the planned spend.',
    )
    self.assertEqual(
        specs['tradeoff-chart'].candidate_descriptions[first_id],
        report_text.tradeoff_takeaway(
            1,
            mde=0.015,
            spend=8_000.0,
            spend_label='Campaign spend',
            meets_goals=None,
            currency_symbol='$',
        ),
    )

  def test_tradeoff_chart(self):
    chart = self.specs['tradeoff-chart']
    # The view pills stack above the plot.
    self.assertIn('vconcat', json.loads(chart.chart_json))
    self.assertEqual(
        chart.reading_guide,
        report_text.tradeoff_guide(
            *report_text.spend_definition(api.ExperimentType.HOLDBACK),
            cpic_view=True,
            mde_zone=False,
            cpic_zone=False,
        ),
    )
    takeaways = chart.candidate_descriptions
    self.assertEqual(list(takeaways), self.design_ids)
    # Option 3 spends more than the budget goal.
    self.assertEqual(
        takeaways[self.design_ids[0]],
        report_text.tradeoff_takeaway(
            1,
            mde=0.015,
            spend=8_000.0,
            spend_label='Campaign spend',
            meets_goals=True,
            currency_symbol='$',
        ),
    )
    self.assertEqual(
        takeaways[self.design_ids[2]],
        report_text.tradeoff_takeaway(
            3,
            mde=0.025,
            spend=13_000.0,
            spend_label='Campaign spend',
            meets_goals=False,
            currency_symbol='$',
        ),
    )

  def test_omits_tradeoff_chart_when_no_candidate_can_be_plotted(self):
    design_set = _map_designs(
        self.design_set,
        lambda _, design: _with_cell_1(
            design, minimum_detectable_effect=float('nan')
        ),
    )
    _, blocks = _comparison_card(design_set, _default_goals(design_set))
    self.assertEqual(_layout(blocks)[0], ['candidate-table'])

  @parameterized.named_parameters(
      ('mde_goal', dict(target_mde=0.05), ['mde']),
      ('icpa_goal', dict(target_cpic=1.2), ['cpic']),
      # The iCPA defaulted from the design isn't a goal of the user's.
      ('no_goal', {}, []),
      # Goals off the plotted axes shade nothing, and the guide says so.
      ('mde_goal_below_every_mde', dict(target_mde=0.001), []),
      ('icpa_goal_above_every_icpa', dict(target_cpic=5.0), []),
  )
  def test_ideal_zone_shows_the_users_goals(self, goals, views):
    _, blocks = _comparison_card(
        self.design_set, _default_goals(self.design_set, **goals)
    )
    chart = _specs_by_id(blocks)['tradeoff-chart']
    datasets = json.loads(chart.chart_json)['datasets'].values()
    zones = next(
        (rows for rows in datasets if rows and 'y_end' in rows[0]), []
    )
    self.assertEqual([zone['view'] for zone in zones], views)
    self.assertEqual(
        chart.reading_guide,
        report_text.tradeoff_guide(
            *report_text.spend_definition(api.ExperimentType.HOLDBACK),
            cpic_view=True,
            mde_zone='mde' in views,
            cpic_zone='cpic' in views,
        ),
    )

  @parameterized.named_parameters(
      (
          'go_dark',
          lambda: report_test_utils.make_design_set(
              n_candidates=2, types=[api.ExperimentType.GO_DARK]
          ),
          api.ExperimentType.GO_DARK,
          True,
      ),
      (
          'multi_cell',
          lambda: report_test_utils.make_design_set(n_candidates=2, cells=2),
          None,
          False,
      ),
      # Different single-cell types share no spend definition either.
      ('mixed_single_cell_types', _mixed_single_cell_set, None, True),
  )
  def test_spend_follows_the_experiment_type(
      self, make_set, shared_type, has_go_dark
  ):
    design_set = make_set()
    _, blocks = _comparison_card(design_set, _default_goals(design_set))
    specs = _specs_by_id(blocks)
    spend_label, spend_help = report_text.spend_definition(
        shared_type, has_go_dark=has_go_dark
    )
    self.assertIn(spend_label, specs['candidate-table'].column_headers)
    self.assertEqual(
        specs['tradeoff-chart'].reading_guide,
        report_text.tradeoff_guide(
            spend_label,
            spend_help,
            cpic_view=True,
            mde_zone=False,
            cpic_zone=False,
        ),
    )

  @parameterized.named_parameters(('with_spend', True), ('no_spend', False))
  def test_largest_geos_chart(self, has_spend):
    if has_spend:
      chart = self.specs['largest-geos']
    else:
      design_set = _map_designs(
          _comparison_set(),
          lambda _, design: dataclasses.replace(
              design,
              data=cast(pd.DataFrame, design.data).drop(columns=['spend']),
          ),
      )
      _, blocks = _comparison_card(design_set, _default_goals(design_set))
      chart = _specs_by_id(blocks)['largest-geos']

    self.assertEqual(
        json.loads(chart.chart_json)['title']['text'],
        report_text.largest_geos_title(has_spend),
    )
    self.assertEqual(
        chart.reading_guide,
        report_text.largest_geos_guide(
            12, has_spend, report_data.SPEND_GAP_RATIO
        ),
    )
    # Where the fixture has spend, it tracks conversions in every geo.
    gaps = [] if has_spend else None
    self.assertEqual(
        chart.candidate_descriptions[self.design_ids[0]],
        report_text.largest_geos_takeaway(
            1, n_treatment=2, n_geos=12, gaps=gaps
        ),
    )
    self.assertLen(chart.candidate_descriptions, 3)

  def test_largest_geos_takeaway_names_geos_like_the_chart(self):
    geos = report_test_utils.locations(12)

    def without_spend_in_largest_geo(_, design):
      data = cast(pd.DataFrame, design.data).copy()
      # The largest geo has no spend, so its two shares disagree.
      data.loc[data['location'] == geos[-1], 'spend'] = 0.0
      return dataclasses.replace(design, data=data)

    design_set = _map_designs(_comparison_set(), without_spend_in_largest_geo)

    _, blocks = _comparison_card(
        design_set,
        _default_goals(design_set),
        names={geos[-1]: 'Springfield', geos[-2]: 'Springfield'},
    )

    takeaway = _specs_by_id(blocks)['largest-geos'].candidate_descriptions[
        self.design_ids[0]
    ]
    # Told apart by location, as on the chart's y axis.
    self.assertIn(f'Springfield ({geos[-1]}) (no spend)', takeaway)

  def test_largest_geos_takeaway_checks_spend_per_candidate(self):
    second_id = self.design_ids[1]

    def without_spend_in_second(design_id, design):
      if design_id != second_id:
        return design
      data = cast(pd.DataFrame, design.data).drop(columns=['spend'])
      return dataclasses.replace(design, data=data)

    design_set = _map_designs(_comparison_set(), without_spend_in_second)

    _, blocks = _comparison_card(design_set, _default_goals(design_set))
    takeaways = _specs_by_id(blocks)['largest-geos'].candidate_descriptions

    self.assertEqual(
        takeaways[self.design_ids[0]],
        report_text.largest_geos_takeaway(
            1, n_treatment=2, n_geos=12, gaps=[]
        ),
    )
    self.assertEqual(
        takeaways[second_id],
        report_text.largest_geos_takeaway(
            2, n_treatment=2, n_geos=12, gaps=None
        ),
    )

  @parameterized.named_parameters(
      ('single_cell', 1, api.TimeGranularity.DAILY, '30 days'),
      ('multi_cell', 2, api.TimeGranularity.DAILY, '30 days'),
      ('weekly', 1, api.TimeGranularity.WEEKLY, '4 weeks'),
  )
  def test_pretest_checks(self, cells, time_granularity, duration):
    design_set = report_test_utils.with_metric(
        _comparison_set(cells, time_granularity), 'cell_1', 'r2', 0.85
    )
    if cells > 1:
      design_set = report_test_utils.with_metric(
          design_set, 'cell_2', 'r2', 0.85
      )
    _, blocks = _comparison_card(design_set, _default_goals(design_set))
    specs = _specs_by_id(blocks)
    first_id, first = report_test_utils.first_design(design_set)
    fit = specs['pretest-fit']
    self.assertEqual(fit.reading_guide, report_text.fit_chart_guide(cells > 1))
    self.assertEqual(
        'strokeDash' in json.loads(fit.chart_json)['encoding'], cells > 1
    )
    self.assertEqual(
        fit.candidate_descriptions[first_id],
        report_text.fit_takeaway(1, r2=0.85, min_r2=0.8, passed=True),
    )
    self.assertLen(fit.candidate_descriptions, 3)
    aa = specs['aa-drift']
    self.assertEqual(
        aa.reading_guide, report_text.aa_chart_guide(duration, 0.1, cells > 1)
    )
    drifts = report_data.aa_drift(first)
    self.assertLen(drifts, cells)
    dates = drifts[0].frame['date']
    self.assertEqual(
        aa.candidate_descriptions[first_id],
        report_text.aa_drift_takeaway(
            1,
            (dates.iloc[0].date(), dates.iloc[-1].date()),
            [(c.cell, c.drift, c.share_of_mde, c.p_value) for c in drifts],
            True,
            0.1,
        ),
    )
    if time_granularity == api.TimeGranularity.DAILY and cells == 1:
      # The window and drift of the daily fixture, spelled out.
      self.assertEqual(
          aa.candidate_descriptions[first_id],
          report_text.aa_drift_takeaway(
              1,
              (datetime.date(2020, 3, 1), datetime.date(2020, 3, 30)),
              [('Treatment', 300.0, 300.0 / 450.0, 0.5)],
              True,
              0.1,
          ),
      )
    self.assertLen(aa.candidate_descriptions, 3)

  def test_aa_drift_needs_a_design_config(self):
    no_config = _map_designs(
        _comparison_set(),
        lambda _, design: dataclasses.replace(design, design_config=None),
    )
    _, blocks = _comparison_card(no_config, report_data.DesignGoals())
    # The pretest fit stays; the AA drift needs the config's AA window.
    self.assertEqual(_layout(blocks)[-4], ['pretest-fit'])

  def test_candidates_without_series_say_why_their_charts_are_empty(self):
    plain = report_test_utils.make_design_set(
        n_candidates=3, include_metrics=True
    )
    second_id = self.design_ids[1]
    # As when a JSON-loaded candidate joins in-memory ones.
    design_set = _map_designs(
        _comparison_set(),
        lambda design_id, design: (
            plain.designs[design_id] if design_id == second_id else design
        ),
    )
    _, blocks = _comparison_card(design_set, _default_goals(design_set))
    specs = _specs_by_id(blocks)
    for chart_id in ('pretest-fit', 'aa-drift'):
      takeaways = specs[chart_id].candidate_descriptions
      self.assertEqual(
          takeaways[second_id], report_text.NO_PRETEST_SERIES_NOTE, chart_id
      )
      self.assertNotEqual(
          takeaways[self.design_ids[0]],
          report_text.NO_PRETEST_SERIES_NOTE,
          chart_id,
      )

  def test_without_pretest_conversions_or_counterfactuals(self):
    design_set = report_test_utils.make_design_set(n_candidates=2)
    _, blocks = _comparison_card(design_set, _default_goals(design_set))
    self.assertEqual(
        _layout(blocks),
        [
            ['candidate-table', 'tradeoff-chart'],
            'TextSpec',
            'SectionSpec',
            'power-simulator',
            'CalloutSpec',
        ],
    )
    self.assertEqual(
        blocks[1],
        formatter.TextSpec(report_text.NO_PRETEST_SERIES_NOTE, detail=True),
    )

  def test_renders_one_takeaway_per_candidate_and_block(self):
    page = _render_card(
        (self.card_spec, self.blocks), default_candidate=self.design_ids[0]
    )
    self.assertContainsSubset(
        ['tradeoff-chart', 'largest-geos', 'pretest-fit', 'aa-drift'],
        _extract_chart_specs(page),
    )
    self.assertIn('aria-controls="candidate-table-tip"', page)
    # The table and the four charts.
    self.assertEqual(page.count(f'data-candidate="{self.design_ids[1]}"'), 5)

  def test_empty_summaries_raise(self):
    with self.assertRaisesRegex(ValueError, 'at least one candidate'):
      design_cards.candidate_comparison_card(
          self.design_set,
          goals=report_data.DesignGoals(),
          summaries=[],
          names={},
      )


def _simulator_blocks(
    blocks: Sequence[formatter.Spec],
) -> tuple[formatter.SectionSpec, formatter.ChartSpec, formatter.CalloutSpec]:
  """The heading, chart, and tip of the power simulator among `blocks`."""
  (start,) = [
      k
      for k, block in enumerate(blocks)
      if isinstance(block, formatter.SectionSpec)
      and block.title == report_text.SIMULATOR_TITLE
  ]
  heading = blocks[start]
  (chart,) = [
      block
      for block in blocks[start:]
      if isinstance(block, formatter.ChartSpec)
      and block.id == 'power-simulator'
  ]
  (tip,) = [
      block
      for block in blocks[start:]
      if isinstance(block, formatter.CalloutSpec)
      and block.title == report_text.SIMULATOR_TIP_TITLE
  ]
  assert isinstance(heading, formatter.SectionSpec)
  assert isinstance(chart, formatter.ChartSpec)
  return heading, chart, tip


class PowerSimulatorBlocksTest(absltest.TestCase):

  def test_holdback_renders_heading_simulator_and_tip_in_order(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    goals = _default_goals(design_set)
    card = _comparison_card(design_set, goals)
    blocks = _simulator_blocks(card[1])
    heading, chart_spec, tip = blocks
    for block in blocks:
      self.assertEqual(block.report_view, 'full_only')
    self.assertEqual(chart_spec.id, 'power-simulator')
    self.assertEqual(chart_spec.css_class, 'geox-simulator')
    self.assertEqual(chart_spec.reading_guide, report_text.SIMULATOR_GUIDE)
    self.assertEqual(tip.tone, 'warning')
    self.assertEqual(
        tip.text, report_text.simulator_icpa_tip(has_heavy_up=False)
    )
    self.assertEqual(
        [url for _, url in tip.links],
        [
            'https://developers.google.com/meridian/geox/troubleshooting',
            (
                'https://developers.google.com/meridian/geox/glossary'
                '#cost_per_incremental_conversion_cpic'
            ),
        ],
    )

    summaries = report_data.design_summaries(design_set, goals)
    html = _render_card(card, default_candidate=summaries[0].design_id)
    # Heading renders above the simulator so `.vega-bindings` (CSS order: -1)
    # sits below the heading and above the scorecard/charts.
    heading_pos = html.index(
        '<h3>What if the spend or target CpIC changes?</h3>'
    )
    chart_pos = html.index(
        '<chart data-report-view="full_only"'
        ' class="geox-chart-frame geox-simulator">'
    )
    tip_pos = html.index('geox-callout geox-tone-warning')
    self.assertLess(heading_pos, chart_pos)
    self.assertLess(chart_pos, tip_pos)
    self.assertIn(heading.title, html)
    self.assertIn('Setting the target CpIC.', html)
    self.assertIn('How to choose it', html)
    self.assertIn('Glossary: CpIC', html)

    specs = _extract_chart_specs(html)
    self.assertIn('power-simulator', specs)
    param_names = {p['name'] for p in specs['power-simulator']['params']}
    self.assertEqual(
        param_names,
        {
            'sim_spend',
            'sim_cpic',
            'sim_sided',
            'sim_alpha',
            'geox_selected_design',
        },
    )

  def test_multicell_heavy_up_includes_diminishing_returns_and_cell_pills(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2,
        types=[api.ExperimentType.GO_DARK, api.ExperimentType.HEAVY_UP],
        include_metrics=True,
    )
    goals = report_data.DesignGoals(target_cpic=6.5)
    _, blocks = design_cards.candidate_comparison_card(
        design_set,
        goals=goals,
        summaries=report_data.design_summaries(design_set, goals),
        names={},
        currency_symbol='€',
    )
    _, chart_spec, tip = _simulator_blocks(blocks)
    self.assertEqual(
        tip.text, report_text.simulator_icpa_tip(has_heavy_up=True)
    )
    spec = json.loads(chart_spec.chart_json)
    params = {p['name']: p for p in spec['params']}
    self.assertIn('sim_cell', params)
    self.assertEqual(
        params['sim_spend']['bind']['name'],
        'Spend changed (% of treatment-geo BAU): ',
    )

  def test_pure_go_dark_omits_diminishing_returns(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[api.ExperimentType.GO_DARK],
        target_budget=None,
        include_metrics=True,
    )
    goals = report_data.DesignGoals()
    _, blocks = design_cards.candidate_comparison_card(
        design_set,
        goals=goals,
        summaries=report_data.design_summaries(design_set, goals),
        names={},
    )
    _, chart_spec, tip = _simulator_blocks(blocks)
    self.assertEqual(
        tip.text, report_text.simulator_icpa_tip(has_heavy_up=False)
    )
    spec = json.loads(chart_spec.chart_json)
    params = {p['name']: p for p in spec['params']}
    self.assertEqual(
        params['sim_spend']['bind']['name'],
        'Spend paused (% of treatment-geo BAU): ',
    )
    self.assertEqual(params['sim_cpic']['bind']['name'], 'Target CpIC: ')

  def test_skipped_candidate_gets_a_scoped_unavailable_note(self):
    design_set = report_test_utils.make_design_set(n_candidates=2)
    first = list(design_set.designs)[0]
    metrics = cast(pd.DataFrame, design_set.design_metrics).copy()
    metrics.loc[metrics['design_id'] == first, 'mde_abs'] = 0.0
    design_set = dataclasses.replace(design_set, design_metrics=metrics)
    goals = _default_goals(design_set)
    # Keep the skipped candidate first, as if it had ranked best.
    summaries = sorted(
        report_data.design_summaries(design_set, goals),
        key=lambda summary: summary.design_id != first,
    )
    _, blocks = design_cards.candidate_comparison_card(
        design_set, goals=goals, summaries=summaries, names={}
    )
    notes = [
        block
        for block in blocks
        if isinstance(block, formatter.CalloutSpec)
        and block.text == report_text.SIMULATOR_UNAVAILABLE_NOTE
    ]
    # Only the skipped candidate gets the note, shown while it is selected,
    # right under the heading and above the (empty) chart.
    self.assertLen(notes, 1)
    self.assertIn('target CpICs', notes[0].text)
    heading, chart, _ = _simulator_blocks(blocks)
    note_at = blocks.index(notes[0])
    self.assertEqual(blocks.index(heading) + 1, note_at)
    self.assertLess(note_at, blocks.index(chart))
    self.assertEqual(notes[0].candidate, first)
    self.assertEqual(notes[0].report_view, 'full_only')
    # The chart and tip hide while the skipped candidate is selected, so it
    # never shows controls over an empty chart.
    _, chart, tip = _simulator_blocks(blocks)
    self.assertEqual(chart.hidden_for, (first,))
    self.assertEqual(tip.hidden_for, (first,))

  def test_unavailable_simulator_is_left_out(self):
    design_set = report_test_utils.with_metric(
        report_test_utils.make_design_set(n_candidates=1),
        'cell_1',
        'mde_abs',
        0.0,
    )
    _, blocks = _comparison_card(design_set, report_data.DesignGoals())
    self.assertNotIn('power-simulator', _layout(blocks))
    self.assertNotIn('SectionSpec', _layout(blocks))


if __name__ == '__main__':
  absltest.main()
