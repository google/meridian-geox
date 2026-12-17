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

"""Tests for GeoX DesignSummarizer."""

import dataclasses
import datetime
import json
import re
from typing import Any

from absl.testing import absltest
from meridian_geox import api
from meridian_geox.visualizations import design_summarizer
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_test_utils
import pandas as pd


def _us_map_config() -> tuple[maps.MapConfig, dict[str, str]]:
  geos = report_test_utils.locations(4)
  table = pd.DataFrame({
      'location': [code[3:] for code in geos],
      'geo_name': ['New York', 'Los Angeles', 'Chicago', 'San Francisco'],
      'geometry_geojson': [
          json.dumps({
              'type': 'Polygon',
              'coordinates': [[[x, y], [x + 1, y], [x + 1, y + 1], [x, y]]],
          })
          for x, y in (
              (-74.0, 40.7),
              (-118.2, 34.0),
              (-87.6, 41.8),
              (-122.4, 37.7),
          )
      ],
  })
  map_config, metadata = maps.map_config_from_table(
      table, region_name='United States'
  )
  return map_config, dict(metadata)


def _extract_chart_specs(html: str) -> dict[str, Any]:
  marker = '<script type="application/json" id="geox-specs">'
  return json.loads(html.split(marker)[1].split('</script>')[0])


class DesignSummarizerTest(absltest.TestCase):

  def test_summarize_holdback_renders_chips_card1_and_calendar(self):
    map_config, metadata = _us_map_config()
    design_set = report_test_utils.make_design_set(
        n_candidates=3, target_budget=12_000.0
    )
    design_set = report_test_utils.with_metric(design_set, 'cell_1', 'r2', 0.85)
    summarizer = design_summarizer.DesignSummarizer(
        geo_metadata=metadata,
        map_config=map_config,
        currency_symbol='$',
    )

    html = summarizer.summarize(
        design_set,
        target_mde=0.025,
        target_budget=12_000.0,
        target_cpic=1.0,
        test_start='2020-04-01',
        ramp_days=5,
        cooldown_days=7,
    )

    self.assertIn('<h1>GeoX experiment design</h1>', html)
    self.assertIn('<span>Region:</span> United States (12 geos)', html)
    self.assertIn('<span>Pretest:</span> Jan 1 – Mar 30, 2020', html)
    self.assertIn('<span>Duration:</span> 30 days', html)
    self.assertIn('<span>Type:</span> Holdback', html)
    self.assertIn('<span>Method:</span> TBR · Stratified sampling', html)
    self.assertIn(
        '<span>Goals:</span> MDE ≤ 2.5%, budget ≤ $12.0k, target CpIC $1.00',
        html,
    )
    self.assertIn('Option 1 (Recommended)', html)
    self.assertIn('data-report-view="full_only"', html)
    self.assertIn('data-report-view="executive_only"', html)
    # The ramp-up and cooldown reach the launch plan and the analysis dates.
    self.assertIn(
        'including a 5-day ramp-up to Sun, Apr 5, 2020), followed by a 7-day'
        ' cooldown to Thu, May 7, 2020.',
        html,
    )
    self.assertIn('analysis_end_date=&#39;2020-05-07&#39;', html)

    specs = _extract_chart_specs(html)
    self.assertIn('calendar-chart', specs)
    self.assertIn('comparison-map', specs)
    self.assertLess(
        html.index('<card id="scenario"'),
        html.index('<card id="comparison" data-report-view="full_only">'),
    )

  def test_summarize_multicell_weekly_without_test_start(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2,
        types=[api.ExperimentType.GO_DARK, api.ExperimentType.HEAVY_UP],
        target_budget=None,
    )
    for design_id, design in design_set.designs.items():
      config = design.design_config
      assert config is not None
      design_set.designs[design_id] = dataclasses.replace(
          design,
          design_config=dataclasses.replace(
              config,
              experiment_duration=datetime.timedelta(days=28),
              time_granularity=api.TimeGranularity.WEEKLY,
          ),
      )

    summarizer = design_summarizer.DesignSummarizer(currency_symbol='€')
    html = summarizer.summarize(
        design_set, target_mde=0.05, target_cpic=6.5, cooldown_days=7
    )

    self.assertIn('<span>Duration:</span> 4 weeks', html)
    self.assertIn('<span>Cells:</span> 2', html)
    self.assertIn(
        '<span>Types:</span> Treatment 1 go dark, Treatment 2 heavy-up', html
    )
    self.assertIn('Incremental spend', html)
    self.assertIn('<span>Goals:</span> MDE ≤ 5.0%, target CpIC €6.50', html)
    # No calendar without a start date, nor map without a map config.
    self.assertCountEqual(
        _extract_chart_specs(html),
        [
            'exec-sensitivity-1',
            'exec-sensitivity-2',
            'tradeoff-chart',
            'power-simulator',
        ],
    )

  def test_summarize_default_goals_and_unscored_leading_design(self):
    holdback_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    unscored_id, scored_id = list(holdback_set.designs)
    holdback_set.designs[unscored_id] = dataclasses.replace(
        holdback_set.designs[unscored_id],
        constraints=api.Constraints(
            budget_constraint={'cell_1': api.Budget(budget=50_000.0)}
        ),
    )
    assert holdback_set.design_metrics is not None
    holdback_set = dataclasses.replace(
        holdback_set,
        design_metrics=holdback_set.design_metrics[
            holdback_set.design_metrics['design_id'] == scored_id
        ],
    )
    summarizer = design_summarizer.DesignSummarizer(currency_symbol='$')
    holdback_html = summarizer.summarize(holdback_set)
    self.assertIn(
        '<span>Goals:</span> budget ≤ $12.0k\n  </chip>', holdback_html
    )
    self.assertIn(f'var selected = "{scored_id}";', holdback_html)

    go_dark_set = report_test_utils.make_design_set(
        n_candidates=1, types=[api.ExperimentType.GO_DARK], target_budget=None
    )
    go_dark_html = summarizer.summarize(go_dark_set)
    self.assertNotIn('<span>Goals:</span>', go_dark_html)

  def test_summarize_reranked_candidate_drives_selection_and_chips(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    first_id, second_id = list(design_set.designs)
    first = design_set.designs[first_id]
    second = design_set.designs[second_id]
    assert second.design_config is not None
    first = dataclasses.replace(
        first,
        designs={
            'cell_1': dataclasses.replace(
                first.designs['cell_1'], budget=15_000.0
            )
        },
    )
    second = dataclasses.replace(
        second,
        constraints=api.Constraints(
            budget_constraint={'cell_1': api.Budget(budget=50_000.0)}
        ),
        design_config=dataclasses.replace(
            second.design_config,
            experiment_duration=datetime.timedelta(days=45),
        ),
    )
    # Put lower-ranked second_id first in designs while design_metrics keeps
    # first_id first; first_id seeds the $12k goal and fails it, so second_id
    # becomes the recommended candidate.
    design_set = dataclasses.replace(
        design_set, designs={second_id: second, first_id: first}
    )

    html = design_summarizer.DesignSummarizer(currency_symbol='$').summarize(
        design_set
    )
    self.assertIn('<span>Goals:</span> budget ≤ $12.0k', html)
    self.assertIn('<span>Duration:</span> 45 days', html)
    self.assertIn(f'var selected = "{second_id}";', html)

  def test_validation_errors(self):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    summarizer = design_summarizer.DesignSummarizer()
    with self.assertRaisesRegex(ValueError, 'ramp_days'):
      summarizer.summarize(design_set, ramp_days=-1)
    with self.assertRaisesRegex(ValueError, 'cooldown_days'):
      summarizer.summarize(design_set, cooldown_days=-1)
    with self.assertRaisesRegex(ValueError, 'exceed experiment duration'):
      summarizer.summarize(design_set, ramp_days=31)

    no_config_set = report_test_utils.make_design_set(n_candidates=1)
    first_id, first_design = report_test_utils.first_design(no_config_set)
    no_config_set.designs[first_id] = dataclasses.replace(
        first_design, design_config=None
    )
    with self.assertRaisesRegex(ValueError, 'design_config'):
      summarizer.summarize(no_config_set, test_start='2020-04-01')

    assert design_set.design_metrics is not None
    for empty_set in (
        dataclasses.replace(design_set, designs={}),
        dataclasses.replace(
            design_set, design_metrics=design_set.design_metrics[:0]
        ),
    ):
      with self.assertRaisesRegex(ValueError, 'at least one scored candidate'):
        summarizer.summarize(empty_set)

  def test_summarize_adds_the_comparison_diagnostics(self):
    design_set = report_test_utils.make_design_set(n_candidates=2)
    geos = report_test_utils.locations(12)
    data = report_test_utils.make_data(geos, include_metrics=True)
    for design_id, design in design_set.designs.items():
      design_set.designs[design_id] = report_test_utils.with_counterfactuals(
          dataclasses.replace(design, data=data)
      )
    # The geo with the most conversions.
    summarizer = design_summarizer.DesignSummarizer(
        geo_metadata={geos[-1]: 'Springfield'}
    )

    specs = _extract_chart_specs(summarizer.summarize(design_set))

    self.assertContainsSubset(
        ['largest-geos', 'pretest-fit', 'aa-drift'], specs
    )
    rows = next(
        rows
        for rows in specs['largest-geos']['datasets'].values()
        if rows and 'geo_name' in rows[0]
    )
    self.assertIn('Springfield', {row['geo_name'] for row in rows})

  def test_summarize_adds_the_data_quality_card(self):
    design_id = 'cand0000-0000-0000-0000-000000000000'
    design_set = api.DesignSet(
        designs={design_id: report_test_utils.make_quality_design()},
        design_metrics=pd.DataFrame([{
            'design_id': design_id,
            'cell': 'cell_1',
            'mde': 0.02,
            'mde_abs': 8_000.0,
        }]),
    )
    html = design_summarizer.DesignSummarizer().summarize(design_set)

    self.assertIn('<card id="quality" data-report-view="full_only">', html)
    self.assertIn('Pretest data quality', html)
    self.assertIn('quality-totals', _extract_chart_specs(html))
    self.assertLess(
        html.index('<card id="comparison"'), html.index('<card id="quality"')
    )

  def test_summarize_omits_the_data_quality_card_without_conversions(self):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    html = design_summarizer.DesignSummarizer().summarize(design_set)
    self.assertNotIn('id="quality"', html)

  def test_summarize_includes_design_checks_card_with_copy_id(self):
    geos = report_test_utils.locations(4)
    table = pd.DataFrame({
        'location': geos,
        'geo_name': ['New York', 'Los Angeles', 'Chicago', 'San Francisco'],
        'geometry_geojson': [
            json.dumps({
                'type': 'Polygon',
                'coordinates': [[[i, 0], [i + 1, 0], [i + 1, 1], [i, 0]]],
            })
            for i in range(4)
        ],
    })
    map_config, metadata = maps.map_config_from_table(
        table, region_name='United States'
    )
    design_set = report_test_utils.make_design_set(
        n_candidates=2, n_geos=4, target_budget=12_000.0
    )
    design_set = report_test_utils.with_metric(design_set, 'cell_1', 'r2', 0.85)
    first_id, _ = report_test_utils.first_design(design_set)
    summarizer = design_summarizer.DesignSummarizer(
        geo_metadata=metadata,
        map_config=map_config,
        currency_symbol='$',
    )
    html = summarizer.summarize(
        design_set,
        target_mde=0.025,
        target_budget=12_000.0,
        test_start='2020-04-01',
    )
    self.assertIn('id="design-details"', html)
    self.assertIn('Design checks and next steps', html)
    self.assertIn(f'data-copy-text="{first_id}"', html)
    self.assertIn('Copy design ID', html)
    self.assertIn('4 of 4 geos matched a boundary polygon', html)
    self.assertNotIn('missing:', html)

  def test_summarize_includes_candidate_details_card_and_targeting_csv(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    first_id, first_design = report_test_utils.first_design(design_set)
    first_geo = sorted(first_design.designs['cell_1'].treatment_geos)[0]
    targeting = pd.DataFrame({
        'location': [first_geo],
        'postal_code': ['10001'],
    })
    summarizer = design_summarizer.DesignSummarizer(
        currency_symbol='$',
        geo_metadata=pd.DataFrame(
            {'location': [first_geo], 'geo_name': ['Alpha Metro']}
        ),
        targeting_map=targeting,
    )
    html = summarizer.summarize(
        design_set, target_mde=0.05, target_budget=12_000.0
    )
    self.assertIn('id="candidates"', html)
    self.assertLess(
        html.index('id="design-details"'), html.index('id="candidates"')
    )
    self.assertIn('Candidate details and export', html)
    self.assertIn('Show all geos', html)
    self.assertIn(f'data-design-id="{first_id}"', html)
    self.assertIn(f'download="geox_design_{first_id[:8]}.csv"', html)
    self.assertIn(f'download="geox_targeting_{first_id[:8]}.csv"', html)
    self.assertIn('Alpha Metro', html[html.index('id="candidates"') :])

    with self.assertRaisesRegex(ValueError, 'location'):
      design_summarizer.DesignSummarizer(
          targeting_map=pd.DataFrame({'postal_code': ['10001']})
      )

  def test_summarize_includes_executive_visuals_card(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    geos = report_test_utils.locations(12)
    map_config, geo_metadata = maps.map_config_from_table(
        report_test_utils.boundary_table(geos), region_name='United States'
    )
    html_with_map = design_summarizer.DesignSummarizer(
        currency_symbol='$', geo_metadata=geo_metadata, map_config=map_config
    ).summarize(design_set, target_mde=0.05, target_budget=12_000.0)
    self.assertIn('id="executive-visuals"', html_with_map)
    self.assertIn('Where the test runs and what it can detect', html_with_map)
    self.assertIn('exec-geo-map', html_with_map)
    self.assertIn('exec-sensitivity-1', html_with_map)
    self.assertIn(f'Geo {geos[0]}', html_with_map)
    self.assertLess(
        html_with_map.index('id="scenario"'),
        html_with_map.index('id="executive-visuals"'),
    )
    self.assertLess(
        html_with_map.index('id="executive-visuals"'),
        html_with_map.index('id="design-details"'),
    )

    html_no_map = design_summarizer.DesignSummarizer().summarize(
        design_set, target_mde=0.05
    )
    self.assertIn('id="executive-visuals"', html_no_map)
    self.assertIn('Map boundaries not configured', html_no_map)
    self.assertIn('exec-sensitivity-1', html_no_map)

  def test_summarize_says_icpa_only_in_the_cpic_definition(self):
    definition = 'CpIC (= 1 / iROAS for sales; = iCPA for orders)'
    summarizer = design_summarizer.DesignSummarizer(currency_symbol='$')
    # Heavy-up adds the diminishing-returns note.
    for types in (
        [api.ExperimentType.HOLDBACK],
        [api.ExperimentType.GO_DARK, api.ExperimentType.HEAVY_UP],
    ):
      with self.subTest(types=types):
        html = summarizer.summarize(
            report_test_utils.make_design_set(n_candidates=2, types=types),
            target_mde=0.025,
            target_budget=12_000.0,
            target_cpic=1.0,
        )

        self.assertIn(definition, html)
        # The inlined stylesheet's comments are not shown.
        shown = re.sub(r'<style>.*?</style>', '', html, flags=re.DOTALL)
        self.assertNotIn('iCPA', shown.replace(definition, ''))

  def test_summarize_weekly_holdback_copy_and_next_steps(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        target_budget=12_000.0,
        time_granularity=api.TimeGranularity.WEEKLY,
    )
    html = design_summarizer.DesignSummarizer(currency_symbol='$').summarize(
        design_set,
        target_mde=0.025,
        target_budget=12_000.0,
        target_cpic=1.0,
        test_start='2020-03-30',
        cooldown_days=7,
    )
    self.assertIn('<span>Duration:</span> 4 weeks', html)
    self.assertIn('over the 4-week test.', html)
    self.assertIn('incremental conversions over 4 weeks', html)
    self.assertIn(
        'Then run analyze() with an AnalysisConfig using this design,'
        ' analysis_start_date=&#39;2020-03-30&#39;, and'
        ' analysis_end_date=&#39;2020-04-27&#39;.',
        html,
    )
    self.assertNotIn('28-day test', html)
    self.assertNotIn('over 28 days', html)
    self.assertNotIn('2020-05-03', html)

  def test_summarize_non_us_map_uses_mercator_over_world_countries(self):
    design_set = report_test_utils.make_design_set(n_candidates=2)
    geos = report_test_utils.locations(12)
    map_config, geo_metadata = maps.map_config_from_table(
        report_test_utils.boundary_table(geos), region_name='Canada'
    )

    html = design_summarizer.DesignSummarizer(
        geo_metadata=geo_metadata, map_config=map_config
    ).summarize(design_set)

    self.assertIn('<span>Region:</span> Canada (12 geos)', html)
    specs = _extract_chart_specs(html)
    for chart_id in ('exec-geo-map', 'comparison-map'):
      self.assertEqual('mercator', specs[chart_id]['projection']['type'])
      self.assertEqual(
          maps.WORLD_COUNTRIES_URL, specs[chart_id]['layer'][0]['data']['url']
      )

  def test_summarize_without_optional_inputs_names_no_region_or_currency(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )

    html = design_summarizer.DesignSummarizer().summarize(
        design_set, target_budget=12_000.0, target_cpic=1.0
    )

    self.assertNotIn('<span>Region:</span>', html)
    self.assertIn('<span>Goals:</span> budget ≤ 12.0k, target CpIC 1.00', html)
    cards = html[html.index('<card') : html.rindex('</card>')]
    self.assertNotIn('$', cards)


if __name__ == '__main__':
  absltest.main()
