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

import copy
import dataclasses
import datetime
import fractions
import itertools
import math
import statistics
import types
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
from meridian_geox import api
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import report_text
import numpy as np
import pandas as pd

_HOLDBACK, _GO_DARK, _HEAVY_UP = (
    api.ExperimentType.HOLDBACK,
    api.ExperimentType.GO_DARK,
    api.ExperimentType.HEAVY_UP,
)
# Stricter fit and AA thresholds than the defaults (0.8 and 0.1).
_STRICT_CHECKS = types.MappingProxyType({'min_r2': 0.9, 'alpha': 0.6})


class DesignGoalsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('user_goal', False, 2.0),
      ('design_default', True, None),
  )
  def test_explicit_target_cpic(self, cpic_from_design, expected):
    goals = report_data.DesignGoals(
        target_cpic=2.0, cpic_from_design=cpic_from_design
    )
    self.assertEqual(goals.explicit_target_cpic, expected)

  @parameterized.parameters(
      dict(target_mde=0.0),
      dict(target_mde=1.0),
      dict(target_budget=0.0),
      dict(target_budget=float('nan')),
      dict(target_budget=float('inf')),
      dict(target_cpic=-1.0),
      dict(target_cpic=0.0),
      dict(target_cpic=float('nan')),
      dict(target_cpic=float('inf')),
      dict(cell_budgets={'cell_1': 1.0}),
      dict(target_budget=1.0, cell_budgets={'cell_1': math.inf}),
      dict(target_budget=1.0, cell_budgets={'cell_1': 0.0}),
      dict(target_budget=1.0, cell_budgets={'cell_1': math.nan}),
      dict(cpic_from_design=True),
  )
  def test_invalid(self, **kwargs):
    with self.assertRaises(ValueError):
      report_data.DesignGoals(**kwargs)

  def test_any_set(self):
    self.assertFalse(report_data.DesignGoals().any_set)
    self.assertTrue(report_data.DesignGoals(target_mde=0.1).any_set)

  def test_cell_budgets_are_a_read_only_copy(self):
    budgets = {'cell_1': 1.0}
    goals = report_data.DesignGoals(target_budget=1.0, cell_budgets=budgets)
    budgets['cell_1'] = 2.0
    self.assertEqual(goals.cell_budgets, {'cell_1': 1.0})
    with self.assertRaises(TypeError):
      cast(dict[str, float], goals.cell_budgets)['cell_1'] = 3.0


class DesignSummariesTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.design_set = report_test_utils.make_design_set(n_candidates=4)
    _, self.design = report_test_utils.first_design(self.design_set)

  def test_default_goals(self):
    goals = report_data.default_goals(self.design, report_data.DesignGoals())
    self.assertEqual(goals.target_budget, 12_000.0)
    self.assertEqual(goals.target_cpic, 1.0)
    self.assertIsNone(goals.target_mde)
    self.assertEqual(goals.cell_budgets, {'cell_1': 12_000.0})
    # Defaulting again, or with goals already set, keeps them.
    self.assertEqual(report_data.default_goals(self.design, goals), goals)
    explicit = report_data.DesignGoals(target_budget=5.0, target_cpic=5.0)
    self.assertEqual(report_data.default_goals(self.design, explicit), explicit)

  def test_infeasible_goal_moves_candidates_down(self):
    goals = report_data.DesignGoals(target_mde=0.018)
    summaries = report_data.design_summaries(self.design_set, goals)
    self.assertTrue(summaries[0].feasible)
    self.assertFalse(summaries[1].feasible)
    self.assertTrue(all(s.goals_checked for s in summaries))
    self.assertTrue(summaries[0].design_id.startswith('cand0000'))
    # A max MDE equal to the goal meets it.
    at_goal = report_data.DesignGoals(target_mde=0.015)
    summary = report_data.design_summaries(self.design_set, at_goal)[0]
    self.assertIs(summary.meets_mde, True)

  def test_no_goals(self):
    summaries = report_data.design_summaries(self.design_set)
    self.assertTrue(all(s.feasible for s in summaries))
    self.assertFalse(any(s.goals_checked for s in summaries))

  def test_group_labels(self):
    self.assertEqual(
        report_data.group_labels(self.design), {'cell_1': 'Treatment'}
    )
    _, multi = report_test_utils.first_design(
        report_test_utils.make_design_set(n_candidates=1, cells=2)
    )
    labels = report_data.group_labels(multi)
    self.assertEqual(list(labels), ['cell_1', 'cell_2'])
    self.assertTrue(labels['cell_1'].startswith('Treatment 1 · '))
    self.assertTrue(labels['cell_2'].startswith('Treatment 2 · '))


class FixturesTest(absltest.TestCase):

  def test_fixtures(self):
    self.assertEqual(report_test_utils.locations(2), ['200501', '200803'])
    geos = report_test_utils.locations(3)
    data = report_test_utils.make_data(geos)
    self.assertLen(data, 3 * report_test_utils.PRETEST_DAYS)
    self.assertCountEqual(set(data[api.LOCATION]), geos)
    # Control geos are those outside every treatment cell.
    design = report_test_utils.make_design(geos, {'cell_1': geos[:1]})
    self.assertEqual(design.control_geos, set(geos[1:]))


class SummaryFallbacksTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('one_for_all_cells', api.Budget(budget=7_000.0), 14_000.0),
      ('per_cell', {'cell_1': api.Budget(budget=7_000.0)}, 7_000.0),
      ('no_constraints', None, None),
  )
  def test_budget_constraint_forms(self, raw, budget):
    _, design = report_test_utils.first_design(
        report_test_utils.make_design_set(n_candidates=1, cells=2)
    )
    # The iCPA goal comes from the config either way, also from a scalar.
    config = cast(api.DesignConfig, design.design_config)
    config.cost_per_incremental_conversion = 2
    constraints = raw if raw is None else api.Constraints(budget_constraint=raw)
    design = dataclasses.replace(design, constraints=constraints)
    goals = report_data.default_goals(design, report_data.DesignGoals())
    self.assertEqual((goals.target_budget, goals.target_cpic), (budget, 2))

  @parameterized.parameters(
      lambda s: dataclasses.replace(s, designs={}),
      lambda s: dataclasses.replace(s, design_metrics=None),
      lambda s: dataclasses.replace(s, design_metrics=s.design_metrics[:0]),
  )
  def test_empty_design_set(self, change):
    design_set = change(report_test_utils.make_design_set(n_candidates=1))
    self.assertEqual(report_data.design_summaries(design_set), [])

  @parameterized.parameters(0.0, math.inf, math.nan)
  def test_default_goals_use_valid_holdback_values_only(self, bad):
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[_HOLDBACK, _GO_DARK, _HOLDBACK, _HOLDBACK],
        budgets={'cell_1': 12_000.0, 'cell_2': 5_000.0, 'cell_3': bad,
                 'cell_4': 6_000.0},
        cpics={'cell_1': 3.0, 'cell_2': 0.5, 'cell_3': bad, 'cell_4': 2.0},
    )
    _, design = report_test_utils.first_design(design_set)
    goals = report_data.default_goals(design, report_data.DesignGoals())
    self.assertEqual(list(goals.cell_budgets or {}), ['cell_1', 'cell_4'])
    self.assertEqual((goals.target_budget, goals.target_cpic), (18_000.0, 2.0))
    self.assertTrue(goals.cpic_from_design)

  def test_experiment_types(self):
    geos = report_test_utils.locations(4)
    design = report_test_utils.make_design(
        geos, {'cell_10': geos[:1], 'cell_2': geos[1:2]}
    )
    cell_types = report_data.experiment_types
    self.assertEqual(list(cell_types(design)), ['cell_2', 'cell_10'])
    # A single type applies to every cell.
    cast(api.DesignConfig, design.design_config).experiment_types = _GO_DARK
    self.assertEqual(set(cell_types(design).values()), {_GO_DARK})
    # Without a config every cell is a holdback and no goal is defaulted.
    no_config = dataclasses.replace(design, design_config=None)
    self.assertEqual(set(cell_types(no_config).values()), {_HOLDBACK})
    goals = report_data.DesignGoals(target_mde=0.05)
    self.assertEqual(report_data.default_goals(no_config, goals), goals)

  @parameterized.named_parameters(
      # Holdback spend 8,000 is within 12,000.
      ('one_holdback', 1, True),
      # Holdback spend 2 x 8,000 = 16,000 > 12,000.
      ('two_holdbacks', 2, False),
  )
  def test_total_budget_goal_splits_across_holdback_cells_only(
      self, n_holdback, meets_budget
  ):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, types=[_HOLDBACK] * n_holdback + [_GO_DARK]
    )
    summary = report_data.design_summaries(
        design_set, report_data.DesignGoals(target_budget=12_000.0)
    )[0]
    self.assertIs(summary.meets_budget, meets_budget)
    # Go-dark spend is shown but not checked against the budget goal.
    self.assertEqual(summary.holdback_spend, 8_000.0 * n_holdback)
    self.assertEqual(summary.total_spend, 8_000.0 * (n_holdback + 1))


class SummaryEdgeCasesTest(parameterized.TestCase):

  def test_candidates_with_different_experiment_types(self):
    single = report_test_utils.make_design_set(n_candidates=2)
    multi = report_test_utils.make_design_set(
        n_candidates=2, types=[_HOLDBACK, _GO_DARK]
    )
    ids = list(single.designs)
    assert single.design_metrics is not None
    assert multi.design_metrics is not None
    first = single.design_metrics[single.design_metrics['design_id'] == ids[0]]
    second = multi.design_metrics[multi.design_metrics['design_id'] == ids[1]]
    design_set = api.DesignSet(
        designs={ids[0]: single.designs[ids[0]], ids[1]: multi.designs[ids[1]]},
        design_metrics=first.merge(second, how='outer'),
    )
    by_id = {
        s.design_id: s for s in report_data.design_summaries(design_set)
    }
    self.assertEqual(list(by_id[ids[0]].cells), ['cell_1'])
    self.assertEqual(by_id[ids[0]].cells['cell_1'].label, 'Treatment')
    self.assertEqual(list(by_id[ids[1]].cells), ['cell_1', 'cell_2'])
    self.assertEqual(by_id[ids[1]].cells['cell_2'].experiment_type, _GO_DARK)

  def test_categorical_design_id_with_unused_category(self):
    design_set = report_test_utils.make_design_set(n_candidates=2)
    assert design_set.design_metrics is not None
    metrics = design_set.design_metrics.copy()
    metrics['design_id'] = (
        metrics['design_id'].astype('category').cat.add_categories(['unused'])
    )
    summaries = report_data.design_summaries(
        dataclasses.replace(design_set, design_metrics=metrics)
    )
    self.assertCountEqual(
        [s.design_id for s in summaries], list(design_set.designs)
    )

  @parameterized.parameters(math.nan, 0.0, math.inf)
  def test_unusable_mde_abs_makes_max_cpic_nan(self, value):
    goals = report_data.DesignGoals(target_cpic=1.0)
    design_set = report_test_utils.with_metric(
        report_test_utils.make_design_set(n_candidates=1, cells=2),
        'cell_2', 'mde_abs', value,
    )
    summary = report_data.design_summaries(design_set, goals)[0]
    self.assertIs(summary.meets_cpic, False)
    self.assertFalse(summary.feasible)

  @parameterized.parameters(math.nan, math.inf)
  def test_non_finite_cell_budget_fails_cpic_goal(self, budget):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, types=[_HOLDBACK, _GO_DARK]
    )
    design_id, design = report_test_utils.first_design(design_set)
    cells = dict(design.designs)
    cells['cell_2'] = dataclasses.replace(cells['cell_2'], budget=budget)
    design_set = dataclasses.replace(
        design_set,
        designs={design_id: dataclasses.replace(design, designs=cells)},
    )
    summary = report_data.design_summaries(
        design_set, report_data.DesignGoals(target_cpic=1.0)
    )[0]
    # The go-dark spend is unusable, so the max iCPA is unknown.
    self.assertIs(summary.meets_cpic, False)

  @parameterized.parameters('cell_1', 'cell_2')
  def test_unknown_cell_mde_makes_max_mde_nan(self, cell):
    design_set = report_test_utils.make_design_set(n_candidates=1, cells=2)
    design_id, design = report_test_utils.first_design(design_set)
    cells = dict(design.designs)
    cells[cell] = dataclasses.replace(
        cells[cell], minimum_detectable_effect=float('nan')
    )
    design_set = dataclasses.replace(
        design_set,
        designs={design_id: dataclasses.replace(design, designs=cells)},
    )
    summary = report_data.design_summaries(
        design_set, report_data.DesignGoals(target_mde=0.5)
    )[0]
    self.assertTrue(math.isnan(summary.max_mde))
    self.assertIs(summary.meets_mde, False)


class GoalChecksTest(parameterized.TestCase):

  @parameterized.named_parameters(
      # Per-cell goals from the design: cell_2 spends 8,000 > its own 6,000
      # (though 16,000 <= 18,000 in total).
      ('per_cell', {'cell_1': 12_000.0, 'cell_2': 6_000.0}, None, False),
      # An explicit total is pooled: 16,000 <= 18,000.
      ('explicit_total', {'cell_1': 12_000.0, 'cell_2': 6_000.0}, 18_000.0,
       True),
      # Only cell_1 has its own budget: pooled 16,000 > 12,000.
      ('partial', {'cell_1': 12_000.0}, None, False),
  )
  def test_budget_goal(self, budgets, target_budget, meets):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, cells=2, budgets=budgets
    )
    _, design = report_test_utils.first_design(design_set)
    goals = report_data.default_goals(
        design, report_data.DesignGoals(target_budget=target_budget)
    )
    self.assertEqual(goals.cell_budgets is not None, target_budget is None)
    self.assertEqual(report_data.default_goals(design, goals), goals)
    summary = report_data.design_summaries(design_set, goals)[0]
    self.assertIs(summary.meets_budget, meets)

  @parameterized.named_parameters(
      # Per cell against the goals' 12,000 / 6,000 (not the candidate's own
      # split): cell_2 spends 8,000 > 6,000.
      ('same_cells', 2, {'cell_1': 9_000.0, 'cell_2': 9_000.0}, False),
      # Other holdback cells: pooled, 8,000 <= 18,000.
      ('other_cells', 1, None, True),
  )
  def test_cell_budgets_apply_to_every_candidate(self, cells, own, meets):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, cells=cells, budgets=own
    )
    goals = report_data.DesignGoals(
        target_budget=18_000.0,
        cell_budgets={'cell_1': 12_000.0, 'cell_2': 6_000.0},
    )
    summary = report_data.design_summaries(design_set, goals)[0]
    self.assertIs(summary.meets_budget, meets)

  def test_ranks_follow_metrics_order(self):
    design_set = report_test_utils.make_design_set(n_candidates=4)
    assert design_set.design_metrics is not None
    reversed_set = dataclasses.replace(
        design_set, design_metrics=design_set.design_metrics.iloc[::-1]
    )
    summaries = report_data.design_summaries(
        reversed_set, report_data.DesignGoals(target_mde=0.018)
    )
    self.assertEqual(
        [s.design_id[:8] for s in summaries],
        ['cand0000', 'cand0003', 'cand0002', 'cand0001'],
    )
    self.assertEqual([s.rank for s in summaries], [1, 2, 3, 4])
    self.assertEqual(
        [s.name for s in summaries],
        ['Option 1 (Recommended)', 'Option 2', 'Option 3', 'Option 4'],
    )

  @parameterized.named_parameters(('meets', 0.5, True), ('misses', 2.0, False))
  def test_explicit_cpic_goal(self, target_cpic, meets):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    summary = report_data.design_summaries(
        design_set, report_data.DesignGoals(target_cpic=target_cpic)
    )[0]
    # 8,000 spend / 8,000 conversions.
    self.assertIs(summary.meets_cpic, meets)

  @parameterized.named_parameters(
      # With a budget goal a defaulted iCPA repeats it for holdback cells.
      ('holdback_only', [_HOLDBACK], 12_000.0, 1.0, None),
      # Without one the holdback iCPA is checked: 8,000 / 8,000 >= 1.0.
      ('holdback_without_budget', [_HOLDBACK], None, 1.0, True),
      # Go-dark: 8,000 paused spend / 8,000 conversions >= the 1.0 iCPA.
      ('with_go_dark', [_HOLDBACK, _GO_DARK], 12_000.0, 1.0, True),
      # Go-dark: 8,000 / 8,000 = 1.0 < the holdback cell's 2.0 iCPA.
      ('go_dark_misses', [_HOLDBACK, _GO_DARK], 12_000.0, 2.0, False),
  )
  def test_defaulted_cpic(self, cell_types, target_budget, cpic, meets):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, types=cell_types, target_budget=target_budget,
        cpics={'cell_1': cpic},
    )
    _, design = report_test_utils.first_design(design_set)
    goals = report_data.default_goals(design, report_data.DesignGoals())
    self.assertTrue(goals.cpic_from_design)
    summary = report_data.design_summaries(design_set, goals)[0]
    self.assertIs(summary.meets_cpic, meets)
    if meets:
      # An unknown holdback MDE makes the max iCPA unknown: not met.
      unknown = report_test_utils.with_metric(
          design_set, 'cell_1', 'mde_abs', math.nan
      )
      summary = report_data.design_summaries(unknown, goals)[0]
      self.assertIs(summary.meets_cpic, False)

  @parameterized.parameters(_GO_DARK, _HEAVY_UP)
  def test_budget_goal_without_holdback_cells_is_not_checked(self, et):
    design_set = report_test_utils.make_design_set(n_candidates=1, types=[et])
    summary = report_data.design_summaries(
        design_set, report_data.DesignGoals(target_budget=5_000.0)
    )[0]
    self.assertIsNone(summary.meets_budget)
    self.assertFalse(summary.goals_checked)
    self.assertEqual(summary.holdback_spend, 0.0)


class SharedGeoAndSpendHelpersTest(parameterized.TestCase):

  def test_normalize_geo_metadata(self):
    self.assertEmpty(report_data.normalize_geo_metadata(None))
    self.assertEqual(
        report_data.normalize_geo_metadata({
            ' 501 ': ' New York, NY ',
            '803': '',
            '': 'Blank',
            '602': cast(str, float('nan')),
            cast(str, float('nan')): 'IgnoredNanKey',
            '807': cast(str, None),
            cast(str, None): 'Ignored',
        }),
        {'501': 'New York, NY'},
    )
    metadata_df = pd.DataFrame({
        'location': ['501', '803', None, '602'],
        'name': ['New York, NY', '  ', 'Ignore', 'Chicago, IL'],
    })
    self.assertEqual(
        report_data.normalize_geo_metadata(metadata_df),
        {'501': 'New York, NY', '602': 'Chicago, IL'},
    )
    preferred_df = pd.DataFrame(
        {'location': ['501'], 'geo_name': ['Preferred'], 'name': ['Fallback']}
    )
    self.assertEqual(
        report_data.normalize_geo_metadata(preferred_df), {'501': 'Preferred'}
    )
    with self.assertRaisesRegex(TypeError, 'mapping, DataFrame, or None'):
      report_data.normalize_geo_metadata(['501'])  # type: ignore[arg-type]
    for bad_metadata_df in (
        pd.DataFrame({'name': ['NYC']}),
        pd.DataFrame({'location': ['501']}),
    ):
      with self.assertRaisesRegex(ValueError, 'geo_metadata DataFrame'):
        report_data.normalize_geo_metadata(bad_metadata_df)

  def test_geo_split_counts_shares_and_guards(self):
    dates = pd.date_range('2020-01-01', periods=3)
    outlier = dates[-1]
    conversions_by_geo = {'501': 300.0, '803': 500.0, '602': 150.0, '807': 50.0}
    data = pd.DataFrame([
        {
            'date': date,
            'location': geo,
            'conversions': (
                99_999.0 if date == outlier else conversions_by_geo[geo]
            ),
        }
        for date, geo in itertools.product(dates, conversions_by_geo)
    ])
    base_design = report_test_utils.make_design(
        ['501', '803', '602'],
        {'cell_1': ['501'], 'cell_2': ['602']},
        experiment_types={'cell_1': _GO_DARK, 'cell_2': _HEAVY_UP},
        data=data,
    )
    design = dataclasses.replace(
        base_design, excluded_geos={'807'}, excluded_dates={outlier}
    )
    split = report_data.geo_split(design)
    self.assertEqual(
        (split.n_treatment, split.n_control, split.n_excluded), (2, 1, 1)
    )
    self.assertAlmostEqual(cast(float, split.treatment_share), 0.45)
    self.assertEqual(
        split.cell_counts,
        (('Treatment 1 · ads paused', 1), ('Treatment 2 · spend increased', 1)),
    )
    self.assertAlmostEqual(
        cast(float, split.cell_shares['Treatment 1 · ads paused']), 0.3
    )
    self.assertAlmostEqual(
        cast(float, split.cell_shares['Treatment 2 · spend increased']), 0.15
    )

    day0 = data[data['date'] == dates[0]]
    for candidate_design, subset_df, share in (
        (base_design, day0, 450.0 / 950.0),
        (design, day0.drop(columns=['date']), 0.45),
    ):
      self.assertAlmostEqual(
          cast(
              float,
              report_data.geo_split(
                  candidate_design, subset_df
              ).treatment_share,
          ),
          share,
      )
    bad_designs = [
        dataclasses.replace(design, data=bad_data)
        for bad_data in (
            None,
            pd.DataFrame({'location': [], 'conversions': []}),
            pd.DataFrame({'conversions': [10.0]}),
            pd.DataFrame({'location': ['501']}),
        )
    ] + [dataclasses.replace(design, excluded_dates=set(dates))]
    for invalid_design in bad_designs:
      missing = report_data.geo_split(invalid_design)
      self.assertIsNone(missing.treatment_share)
      self.assertIsNone(missing.cell_shares['Treatment 1 · ads paused'])

    uppercase_coerced = pd.DataFrame({
        'Date': [dates[0], dates[0], dates[0], dates[0], outlier],
        'Location': ['501', '803', '602', '807', '501'],
        'Conversions': pd.Series(
            ['100.0', '250.0', 'bad', math.inf, '99999.0'], dtype=object
        ),
    })
    coerced_split = report_data.geo_split(design, uppercase_coerced)
    self.assertAlmostEqual(
        cast(float, coerced_split.treatment_share), 100.0 / 350.0
    )
    self.assertAlmostEqual(
        cast(float, coerced_split.cell_shares['Treatment 1 · ads paused']),
        100.0 / 350.0,
    )
    self.assertAlmostEqual(
        cast(float, coerced_split.cell_shares['Treatment 2 · spend increased']),
        0.0,
    )

    negative_guard = pd.DataFrame({
        'location': ['501', '803', '602', '807'],
        'conversions': [150.0, 0.0, -50.0, 0.0],
    })
    guarded_split = report_data.geo_split(design, negative_guard)
    self.assertAlmostEqual(cast(float, guarded_split.treatment_share), 1.0)
    self.assertIsNone(guarded_split.cell_shares['Treatment 1 · ads paused'])
    self.assertIsNone(
        guarded_split.cell_shares['Treatment 2 · spend increased']
    )

    over_100_treatment = pd.DataFrame({
        'location': ['501', '803', '602', '807'],
        'conversions': [150.0, 0.0, 0.0, -50.0],
    })
    over_split = report_data.geo_split(design, over_100_treatment)
    self.assertIsNone(over_split.treatment_share)
    self.assertIsNone(over_split.cell_shares['Treatment 1 · ads paused'])

  @parameterized.named_parameters(
      ('zero', 0.0, 10.0, 0.0),
      ('full', 10.0, 10.0, 1.0),
      ('half', 5.0, 10.0, 0.5),
      ('zero_total', 0.0, 0.0, None),
      ('negative_total', 5.0, -10.0, None),
      ('inf_total', 1.0, math.inf, None),
      ('nan_total', 1.0, math.nan, None),
      ('negative_part', -1.0, 10.0, None),
      ('part_over_total', 11.0, 10.0, None),
      ('nan_part', math.nan, 10.0, None),
      ('inf_part', math.inf, 10.0, None),
  )
  def test_conversion_share(
      self, part: float, total: float, expected: float | None
  ):
    self.assertEqual(report_data.conversion_share(part, total), expected)

  def test_conversion_totals_by_geo_empty_and_exclusions(self):
    self.assertEmpty(report_data.conversion_totals_by_geo(None))
    self.assertEmpty(
        report_data.conversion_totals_by_geo(
            pd.DataFrame({'location': [], 'conversions': []})
        )
    )
    df = pd.DataFrame({
        'Date': ['2020-01-01', '2020-01-02'],
        'Location': ['501', '501'],
        'Conversions': ['12.5', '999.0'],
    })
    self.assertEqual(
        report_data.conversion_totals_by_geo(
            df, excluded_dates={pd.Timestamp('2020-01-02'), pd.NaT}
        ),
        {'501': 12.5},
    )

  def test_spend_columns_discovery(self):
    single_cell_df = pd.DataFrame({'location': ['501'], 'spend': [10.0]})
    self.assertEqual(
        report_data.spend_columns(single_cell_df), {'cell_1': 'spend'}
    )
    self.assertEqual(
        report_data.spend_columns(single_cell_df, ['cell_1']),
        {'cell_1': 'spend'},
    )
    self.assertEmpty(report_data.spend_columns(single_cell_df, ['cell_2']))
    self.assertEmpty(
        report_data.spend_columns(single_cell_df, ['cell_1', 'cell_2'])
    )
    self.assertEmpty(report_data.spend_columns(single_cell_df, []))

    multicell_df = pd.DataFrame(
        {'location': ['501'], 'spend_cell_10': [1.0], 'spend_cell_2': [2.0]}
    )
    self.assertEqual(
        list(report_data.spend_columns(multicell_df)), ['cell_2', 'cell_10']
    )
    self.assertEqual(
        report_data.spend_columns(multicell_df, ['cell_2']),
        {'cell_2': 'spend_cell_2'},
    )
    no_spend_df = pd.DataFrame({'location': ['501']})
    self.assertEmpty(report_data.spend_columns(no_spend_df))
    self.assertEmpty(report_data.spend_columns(no_spend_df, ['cell_1']))

  def test_spend_changes_and_treatment_bau_spend(self):
    geos = ['501', '803', '602']
    dates = pd.date_range('2020-01-01', periods=40)
    outlier = dates[-1]
    data = pd.DataFrame([
        {
            'date': date,
            'location': geo,
            'conversions': 10.0,
            'spend_cell_1': (
                1_000.0 if date == outlier else (20.0 if geo == '501' else 5.0)
            ),
            'spend_cell_2': (
                1_000.0 if date == outlier else (10.0 if geo == '602' else 5.0)
            ),
        }
        for date, geo in itertools.product(dates, geos)
    ])
    base_design = report_test_utils.make_design(
        geos,
        {'cell_1': ['501'], 'cell_2': ['602']},
        experiment_types={'cell_1': _GO_DARK, 'cell_2': _HEAVY_UP},
        budget=600.0,
        data=data,
    )
    design = dataclasses.replace(
        base_design,
        excluded_dates={outlier},
        constraints=api.Constraints(
            budget_constraint={'cell_2': api.Budget(budget_pct=0.5)}
        ),
    )
    self.assertEqual(
        report_data.spend_changes(design),
        [
            ('Treatment 1 · ads paused', _GO_DARK, -600.0, -1.0),
            ('Treatment 2 · spend increased', _HEAVY_UP, 600.0, 0.5),
        ],
    )
    for experiment_type, expected in ((_HEAVY_UP, 1.0), (_HOLDBACK, None)):
      single_cell_design = report_test_utils.make_design(
          geos,
          {'cell_1': ['501']},
          experiment_types={'cell_1': experiment_type},
          budget=600.0,
      )
      self.assertEqual(
          report_data.spend_changes(single_cell_design)[0][3], expected
      )

    for cell, data_override, expected in (
        ('cell_1', None, 600.0),
        ('cell_2', None, 300.0),
        (None, None, 900.0),
        ('cell_1', data[data['date'] < dates[10]], 600.0),
        ('cell_1', data.drop(columns=['spend_cell_2']), 600.0),
    ):
      bau_spend = report_data.treatment_bau_spend(design, cell, data_override)
      self.assertAlmostEqual(cast(float, bau_spend), expected)
    for bad_design, cell, data_override in (
        (dataclasses.replace(design, design_config=None), None, None),
        (dataclasses.replace(design, data=None), None, None),
        (design, None, data.drop(columns=['location'])),
        (design, None, data.drop(columns=['date'])),
        (design, None, data.drop(columns=['spend_cell_2'])),
        (dataclasses.replace(design, excluded_dates=set(dates)), None, None),
        (design, 'cell_1', data[data['location'] == '803']),
    ):
      self.assertIsNone(
          report_data.treatment_bau_spend(bad_design, cell, data_override)
      )
    with self.assertRaisesRegex(ValueError, 'Unknown cell'):
      report_data.treatment_bau_spend(design, 'cell_99')


class CandidateMetricsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.design_set = report_test_utils.make_design_set(n_candidates=2)
    _, design = report_test_utils.first_design(self.design_set)
    self.goals = report_data.default_goals(design, report_data.DesignGoals())
    self.summaries = report_data.design_summaries(self.design_set, self.goals)

  def _first_metrics(
      self, design_set: api.DesignSet
  ) -> report_data.CandidateMetrics:
    return report_data.candidate_metrics(
        design_set, self.summaries[:1], self.goals
    )[0]

  def test_candidate_metrics(self):
    with_conversions = report_test_utils.make_design_set(
        n_candidates=2, include_metrics=True
    )
    metrics = report_data.candidate_metrics(
        with_conversions, self.summaries, self.goals
    )

    self.assertEqual([m.summary for m in metrics], self.summaries)
    first, second = metrics
    self.assertAlmostEqual(cast(float, first.chance), 0.981459, places=5)
    # The 12,000 budget goal buys each candidate's MDE (8,000 and 10,500) at up
    # to 1.5 and 8/7 per incremental conversion.
    self.assertAlmostEqual(first.max_cpic, 1.5)
    self.assertAlmostEqual(second.max_cpic, 12_000.0 / 10_500.0)
    # Geo i has 100 + 10i conversions (total 1,860); candidate 0 treats geos
    # 0–1 (210) and candidate 1 treats geos 1–2 (230).
    self.assertAlmostEqual(cast(float, first.treatment_share), 210.0 / 1_860.0)
    self.assertAlmostEqual(cast(float, second.treatment_share), 230.0 / 1_860.0)
    self.assertEqual((first.r2, first.fit_passed), (None, None))
    self.assertEqual((first.aa_p_value, first.aa_passed), (0.5, True))
    self.assertEqual((first.min_r2, first.alpha), (0.8, 0.1))
    # Without conversion data, treatment_share is None.
    self.assertIsNone(self._first_metrics(self.design_set).treatment_share)

  def test_thresholds_default_without_a_design_config(self):
    design_id, design = report_test_utils.first_design(self.design_set)
    self.design_set.designs[design_id] = dataclasses.replace(
        design, design_config=None
    )
    metrics = self._first_metrics(self.design_set)
    self.assertEqual((metrics.min_r2, metrics.alpha), (0.8, 0.1))

  @parameterized.named_parameters(
      ('pass', 0.85, 0.5, {}, True, True),
      ('at_the_thresholds', 0.8, 0.1, {}, True, True),
      ('fail', 0.79, 0.09, {}, False, False),
      ('stricter_config', 0.85, 0.5, _STRICT_CHECKS, False, False),
      ('unknown', math.nan, math.nan, {}, None, None),
      ('infinite_r2', math.inf, 0.5, {}, None, True),
      ('negative_p_value', 0.85, -0.1, {}, True, None),
      ('p_value_above_one', 0.85, 1.5, {}, True, None),
  )
  def test_fit_and_aa_checks(
      self, r2, p_value, config_changes, fit_passed, aa_passed
  ):
    design_set = report_test_utils.with_metric(
        self.design_set, 'cell_1', 'r2', r2
    )
    design_id, design = report_test_utils.first_design(design_set)
    design_set.designs[design_id] = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, design.design_config), **config_changes
        ),
        designs={
            'cell_1': dataclasses.replace(
                design.designs['cell_1'], p_value=p_value
            )
        },
    )

    metrics = self._first_metrics(design_set)

    self.assertIs(metrics.fit_passed, fit_passed)
    self.assertIs(metrics.aa_passed, aa_passed)


class LargestGeosTest(parameterized.TestCase):

  def test_largest_geos(self):
    dates = pd.date_range('2020-01-01', periods=3)
    # Conversions and spend of each geo per date; design geos total 64 each, so
    # every share and ratio below is exact. '511' is outside the design.
    per_date = {
        '501': (32.0, 30.0),
        '803': (16.0, 24.0),
        '602': (8.0, 4.0),
        '807': (4.0, 6.0),
        '623': (4.0, 0.0),
        '504': (0.0, 0.0),
        '511': (1_000.0, 500.0),
    }
    data = pd.DataFrame([
        {
            'date': date,
            'location': geo,
            # The last date is excluded, so its spike counts nowhere.
            'conversions': 1e6 if date == dates[-1] else conversions,
            'spend': spend,
        }
        for date, (geo, (conversions, spend)) in itertools.product(
            dates, per_date.items()
        )
    ])
    design = dataclasses.replace(
        report_test_utils.make_design(
            ['501', '803', '602', '623', '504'], {'cell_1': ['803']}, data=data
        ),
        excluded_geos={'807'},
        excluded_dates={dates[-1]},
    )

    geos = report_data.largest_geos(design)

    # Ties ('623' and '807') are in location order.
    self.assertEqual(
        geos.to_dict('list'),
        {
            'location': ['501', '803', '602', '623', '807'],
            'group': ['Control', 'Treatment', 'Control', 'Control', 'Excluded'],
            'conversion_share': [0.5, 0.25, 0.125, 0.0625, 0.0625],
            'spend_share': [0.46875, 0.375, 0.0625, 0.0, 0.09375],
            'spend_ratio': [0.9375, 1.5, 0.5, 0.0, 1.5],
            'spend_gap': [False, True, True, True, True],
        },
    )
    # Truncation keeps the shares out of all design geos, not just the top 2.
    self.assertEqual(
        report_data.largest_geos(design, max_geos=2).to_dict('list'),
        geos.head(2).to_dict('list'),
    )
    no_geos = report_data.largest_geos(design, max_geos=0)
    self.assertTrue(no_geos.empty)
    self.assertEqual(list(no_geos.columns), list(geos.columns))
    # Data passed in replaces the design's.
    self.assertEqual(
        report_data.largest_geos(
            dataclasses.replace(design, data=None), data=data
        ).to_dict('list'),
        geos.to_dict('list'),
    )
    no_spend = report_data.largest_geos(
        dataclasses.replace(design, data=data.drop(columns=['spend']))
    )
    self.assertTrue(no_spend['spend_share'].isna().all())
    self.assertFalse(no_spend['spend_gap'].any())

  @parameterized.named_parameters(
      ('no_data', None),
      ('no_conversions', pd.DataFrame({'location': ['501'], 'spend': [1.0]})),
      (
          'zero_conversions',
          pd.DataFrame({'location': ['501'], 'conversions': [0.0]}),
      ),
      (
          'only_negative_conversions',
          pd.DataFrame({'location': ['501'], 'conversions': [-9.0]}),
      ),
  )
  def test_largest_geos_without_conversions(self, data):
    design = report_test_utils.make_design(['501', '803'], {'cell_1': ['501']})
    geos = report_data.largest_geos(dataclasses.replace(design, data=data))
    self.assertTrue(geos.empty)
    self.assertIn('spend_gap', geos.columns)

  def test_largest_geos_counts_negative_conversions_as_zero(self):
    data = pd.DataFrame({
        'date': pd.Timestamp('2020-01-01'),
        'location': ['501', '803', '807'],
        'conversions': [150.0, -50.0, 50.0],
    })
    design = report_test_utils.make_design(
        ['501', '803', '807'], {'cell_1': ['501']}, data=data
    )

    geos = report_data.largest_geos(design)

    # Shares of the net total (100) would be 150% and 50%.
    self.assertEqual(
        geos.set_index('location')['conversion_share'].to_dict(),
        {'501': 0.75, '807': 0.25},
    )

  @parameterized.named_parameters(
      ('inf', math.inf),
      ('nan', math.nan),
  )
  def test_largest_geos_data_override_matches_design_data(self, bad_value):
    # Unlike `design.data`, a `data` override skips the `Design` validator, so
    # its columns may be mixed-case and its conversions non-finite.
    data = pd.DataFrame({
        'Date': pd.Timestamp('2020-01-01'),
        'Location': ['501', '803', '807'],
        'Conversions': [150.0, bad_value, 50.0],
        'Spend': [3.0, 2.0, bad_value],
    })
    design = report_test_utils.make_design(
        ['501', '803', '807'], {'cell_1': ['501']}
    )

    geos = report_data.largest_geos(design, data=data).set_index('location')

    # Non-finite values count as zero, so '803' has no conversions.
    self.assertEqual(
        geos['conversion_share'].to_dict(), {'501': 0.75, '807': 0.25}
    )
    self.assertEqual(geos['spend_share'].to_dict(), {'501': 0.6, '807': 0.0})

  @parameterized.named_parameters(
      ('as_given', 'conversions', 'spend'),
      ('swapped', 'spend', 'conversions'),
  )
  def test_largest_geos_spend_gap_works_both_ways(self, first, second):
    # Shares of 10 are inexact in binary, unlike those of 64 above.
    data = pd.DataFrame({
        'date': pd.Timestamp('2020-01-01'),
        'location': ['501', '803', '807'],
        first: [2.0, 5.0, 3.0],
        second: [3.0, 6.0, 1.0],
    })
    design = report_test_utils.make_design(
        ['501', '803', '807'], {'cell_1': ['501']}, data=data
    )

    geos = report_data.largest_geos(design).set_index('location')

    # One share of '501' is exactly 1.5 times the other (0.3 and 0.2), of '803'
    # only 1.2 times and of '807' 3 times.
    self.assertEqual(
        geos['spend_gap'].to_dict(), {'501': True, '803': False, '807': True}
    )

  def test_largest_geos_ignores_spend_of_cells_outside_the_design(self):
    data = pd.DataFrame({
        'date': pd.Timestamp('2020-01-01'),
        'location': ['501', '803', '807'],
        'conversions': [1.0, 1.0, 2.0],
        'spend_cell_1': [1.0, 1.0, 2.0],
        'spend_cell_2': [1.0, 1.0, 2.0],
        # A campaign that the design doesn't test.
        'spend_cell_3': [0.0, 0.0, 100.0],
    })
    design = report_test_utils.make_design(
        ['501', '803', '807'], {'cell_1': ['501'], 'cell_2': ['803']}, data=data
    )

    geos = report_data.largest_geos(design).set_index('location')

    # The spend of the design's cells follows conversions.
    self.assertEqual(
        geos['spend_share'].to_dict(), {'501': 0.25, '803': 0.25, '807': 0.5}
    )
    self.assertFalse(geos['spend_gap'].any())

  def test_largest_geos_deduplicates_shared_channel_spend(self):
    data = pd.DataFrame({
        'date': pd.Timestamp('2020-01-01'),
        'location': ['501', '803', '807'],
        'conversions': [4.0, 2.0, 2.0],
        # Cells 1 and 2 share channel A; cell 3 tests channel B.
        'spend_cell_1': [4.0, 0.0, 0.0],
        'spend_cell_2': [4.0, 0.0, 0.0],
        'spend_cell_3': [0.0, 2.0, 2.0],
    })
    design = report_test_utils.make_design(
        ['501', '803', '807'],
        {'cell_1': ['501'], 'cell_2': ['803'], 'cell_3': ['807']},
        data=data,
    )

    geos = report_data.largest_geos(design).set_index('location')

    # Deduplicated spend is [4, 2, 2] -> shares [0.5, 0.25, 0.25]; summing both
    # copies of channel A would double-weight '501' and flag '803' and '807'.
    self.assertEqual(
        geos['spend_share'].to_dict(), {'501': 0.5, '803': 0.25, '807': 0.25}
    )
    self.assertFalse(geos['spend_gap'].any())

  def test_largest_geos_rejects_negative_max_geos(self):
    design = report_test_utils.make_design(['501', '803'], {'cell_1': ['501']})
    with self.assertRaisesRegex(ValueError, 'max_geos'):
      report_data.largest_geos(design, max_geos=-1)


class PretestSeriesTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    _, cls.design = report_test_utils.first_design(
        report_test_utils.make_design_set(n_candidates=1)
    )

  def test_pretest_fit(self):
    _, design = report_test_utils.first_design(
        report_test_utils.make_design_set(n_candidates=1, cells=2)
    )

    fit = report_data.pretest_fit(
        report_test_utils.with_counterfactuals(
            design, drift={'cell_1': 5.0, 'cell_2': 7.0}
        )
    )

    self.assertEqual(
        list(fit.columns), ['cell', 'date', 'series', 'conversions']
    )
    self.assertLen(fit, 2 * 2 * report_test_utils.PRETEST_DAYS)
    by_series = fit.groupby(['cell', 'series'])['conversions'].unique()
    self.assertEqual(
        {key: list(values) for key, values in by_series.items()},
        {
            ('Treatment 1', 'Counterfactual'): [995.0],
            ('Treatment 1', 'Observed'): [1_000.0],
            ('Treatment 2', 'Counterfactual'): [993.0],
            ('Treatment 2', 'Observed'): [1_000.0],
        },
    )
    # Designs loaded from JSON have no series.
    self.assertTrue(report_data.pretest_fit(design).empty)

  def test_aa_drift(self):
    (drift,) = report_data.aa_drift(
        report_test_utils.with_counterfactuals(self.design, drift=5.0)
    )

    # The 30-day window ends the 90-day pretest, which starts on Jan 1.
    self.assertEqual(drift.cell, 'Treatment')
    self.assertEqual(
        list(drift.frame['date'].iloc[[0, -1]]),
        [pd.Timestamp('2020-03-01'), pd.Timestamp('2020-03-30')],
    )
    np.testing.assert_allclose(drift.frame['drift'], 5.0 * np.arange(1, 31))
    # The MDE of 1.5% of 1,000 daily conversions adds up to 15 per day.
    np.testing.assert_allclose(
        drift.frame['mde_effect'], 15.0 * np.arange(1, 31)
    )
    self.assertEqual(drift.drift, 150.0)
    self.assertAlmostEqual(drift.share_of_mde, 1 / 3)
    self.assertEqual(drift.p_value, 0.5)

  def test_aa_drift_of_each_cell(self):
    _, design = report_test_utils.first_design(
        report_test_utils.make_design_set(n_candidates=1, cells=2)
    )
    design = dataclasses.replace(
        design,
        designs={
            cell: dataclasses.replace(
                per_cell, p_value=p_value, minimum_detectable_effect=mde
            )
            for (cell, per_cell), p_value, mde in zip(
                design.designs.items(), (0.4, 0.6), (0.01, 0.02)
            )
        },
    )

    drifts = report_data.aa_drift(
        report_test_utils.with_counterfactuals(
            design, drift={'cell_1': 5.0, 'cell_2': -2.0}
        )
    )

    self.assertEqual([d.cell for d in drifts], ['Treatment 1', 'Treatment 2'])
    self.assertEqual([d.p_value for d in drifts], [0.4, 0.6])
    self.assertEqual([d.drift for d in drifts], [150.0, -60.0])
    # Each cell's own MDE of its 30,000 conversions in the 30-day window.
    np.testing.assert_allclose(
        [d.frame['mde_effect'].iloc[-1] for d in drifts], [300.0, 600.0]
    )

  def test_aa_drift_weekly(self):
    geos = report_test_utils.locations(3)
    design = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:1]},
        data=report_test_utils.make_data(
            geos, time_granularity=api.TimeGranularity.WEEKLY
        ),
        time_granularity=api.TimeGranularity.WEEKLY,
    )

    (drift,) = report_data.aa_drift(
        report_test_utils.with_counterfactuals(design, drift=-2.0)
    )

    # The 4-week window ends the 12-week pretest.
    self.assertLen(drift.frame, 4)
    self.assertEqual(drift.frame['date'].iloc[0], pd.Timestamp('2020-03-02'))
    self.assertEqual(drift.drift, -8.0)

  def test_counterfactual_dates_given_as_text_sort_by_date(self):
    design = report_test_utils.with_counterfactuals(self.design, drift=5.0)
    per_cell = design.designs['cell_1']
    series = cast(pd.DataFrame, per_cell.counterfactual_conversions)
    # Day-first dates sort out of date order as text, and bad dates drop out.
    text_series = pd.concat(
        [
            series.assign(index=series['index'].dt.strftime('%d %b %Y')),
            pd.DataFrame([{
                'index': 'not-a-date',
                'observed': 1e6,
                'counterfactual': 0.0,
            }]),
        ],
        ignore_index=True,
    )
    text_dates = dataclasses.replace(
        design,
        designs={
            'cell_1': dataclasses.replace(
                per_cell, counterfactual_conversions=text_series
            )
        },
    )

    (drift,) = report_data.aa_drift(text_dates)
    fit = report_data.pretest_fit(text_dates)

    self.assertEqual(
        list(drift.frame['date'].iloc[[0, -1]]),
        [pd.Timestamp('2020-03-01'), pd.Timestamp('2020-03-30')],
    )
    self.assertEqual(drift.drift, 150.0)
    observed = fit[fit['series'] == report_data.OBSERVED_SERIES]
    self.assertTrue(observed['date'].is_monotonic_increasing)
    self.assertLen(observed, report_test_utils.PRETEST_DAYS)

  @parameterized.named_parameters(
      ('zero_mde', 0.0),
      ('unknown_mde', math.nan),
      ('infinite_mde', math.inf),
  )
  def test_aa_drift_share_without_mde_effect(self, mde):
    design = dataclasses.replace(
        self.design,
        designs={
            'cell_1': dataclasses.replace(
                self.design.designs['cell_1'], minimum_detectable_effect=mde
            )
        },
    )
    (drift,) = report_data.aa_drift(
        report_test_utils.with_counterfactuals(design, drift=5.0)
    )
    self.assertTrue(math.isnan(drift.share_of_mde))

  @parameterized.named_parameters(
      ('no_series', False, {}),
      ('no_config', True, None),
      # Weekly data needs a whole number of weeks.
      (
          'weekly_needs_whole_weeks',
          True,
          {'time_granularity': api.TimeGranularity.WEEKLY},
      ),
      # The pretest is shorter than the test.
      (
          'pretest_shorter_than_test',
          True,
          {'experiment_duration': datetime.timedelta(days=91)},
      ),
  )
  def test_aa_drift_without_a_usable_window(self, with_series, config_changes):
    design = (
        report_test_utils.with_counterfactuals(self.design)
        if with_series
        else self.design
    )
    if config_changes is None:
      design = dataclasses.replace(design, design_config=None)
    elif config_changes:
      design = dataclasses.replace(
          design,
          design_config=dataclasses.replace(
              cast(api.DesignConfig, design.design_config), **config_changes
          ),
      )
    self.assertEmpty(report_data.aa_drift(design))


class AnalysisWindowAndSplitTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geos = report_test_utils.locations(6)
    self.design = report_test_utils.make_design(
        self.geos, {'cell_1': self.geos[:2]}
    )

  def _weekly_design(self) -> api.Design:
    return report_test_utils.make_design(
        self.geos,
        {'cell_1': self.geos[:2]},
        time_granularity=api.TimeGranularity.WEEKLY,
        experiment_duration=datetime.timedelta(weeks=3),
    )

  @parameterized.named_parameters(
      ('with_cooldown', 37, True, '2020-04-29', '2020-05-06'),
      ('exact_test_no_cooldown', 30, False, '2020-04-29', '2020-04-29'),
      ('interim_incomplete', 14, False, '2020-04-13', '2020-04-13'),
  )
  def test_analysis_window(
      self,
      observed_days: int,
      expected_has_cooldown: bool,
      expected_test_end: str,
      expected_cooldown_end: str,
  ):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=observed_days
    )
    window = report_data.analysis_window(result)
    self.assertEqual(window.start, pd.Timestamp('2020-03-31'))
    self.assertEqual(window.planned_days, 30)
    self.assertEqual(window.observed_days, observed_days)
    self.assertEqual(window.planned_end, pd.Timestamp('2020-04-29'))
    self.assertEqual(window.has_cooldown, expected_has_cooldown)
    self.assertEqual(window.test_end, pd.Timestamp(expected_test_end))
    self.assertEqual(window.cooldown_start, pd.Timestamp('2020-04-30'))
    self.assertEqual(window.cooldown_end, pd.Timestamp(expected_cooldown_end))
    self.assertFalse(window.is_weekly)

  def test_analysis_window_requires_design_config(self):
    result = report_test_utils.make_analysis_result(self.design)
    no_config = dataclasses.replace(
        result,
        analysis_config=dataclasses.replace(
            result.analysis_config,
            design=dataclasses.replace(self.design, design_config=None),
        ),
    )
    with self.assertRaisesRegex(ValueError, 'Design config is required'):
      report_data.analysis_window(no_config)

  def test_analysis_window_clamps_end_to_observed_data(self):
    # Config extends 7 days past planned_end, but data stops at planned_end:
    # window must clamp end to observed data so no phantom cooldown appears.
    result = report_test_utils.make_analysis_result(
        self.design,
        observed_days=30,
        analysis_end_date=pd.Timestamp('2020-05-06'),
    )
    window = report_data.analysis_window(result)
    self.assertEqual(window.end, pd.Timestamp('2020-04-29'))
    self.assertEqual(window.observed_days, 30)
    self.assertFalse(window.has_cooldown)
    self.assertIsNone(
        report_data.effect_split(result.results['cell_1'], window)
    )

  @parameterized.named_parameters(
      ('non_positive_planned_days', '2020-04-01', '2020-04-10', 0, 1,
       'planned_days'),
      ('non_positive_interval_days', '2020-04-01', '2020-04-10', 10, 0,
       'interval_days'),
      ('unaligned_planned_days', '2020-04-01', '2020-04-10', 10, 7,
       'multiple of interval_days'),
      ('nat_start', 'NaT', '2020-04-10', 10, 1, 'valid timestamps'),
      ('nat_end', '2020-04-01', 'NaT', 10, 1, 'valid timestamps'),
      ('end_before_start', '2020-04-10', '2020-04-01', 10, 1, 'on or after'),
  )
  def test_analysis_window_validation(
      self,
      start: str,
      end: str,
      planned_days: int,
      interval_days: int,
      error_regex: str,
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      report_data.AnalysisWindow(
          pd.Timestamp(start),
          pd.Timestamp(end),
          planned_days,
          interval_days=interval_days,
      )

  @parameterized.named_parameters(
      ('aligned_3_weeks', 21, None, 3, 21, 0, False, '2020-04-19'),
      ('one_week_cooldown', 28, None, 4, 28, 1, True, '2020-04-26'),
      (
          'unaligned_no_cooldown',
          21,
          '2020-04-19',
          3,
          21,
          0,
          False,
          '2020-04-19',
      ),
      (
          'unaligned_one_week_cooldown',
          28,
          '2020-04-26',
          4,
          28,
          1,
          True,
          '2020-04-26',
      ),
  )
  def test_analysis_window_weekly_periods(
      self,
      observed_days: int,
      analysis_end_date: str | None,
      expected_periods: int,
      expected_days: int,
      expected_cooldown_periods: int,
      expected_has_cooldown: bool,
      expected_cooldown_end: str,
  ):
    end_ts = (
        None
        if analysis_end_date is None
        else pd.Timestamp(analysis_end_date)
    )
    result = report_test_utils.make_analysis_result(
        self._weekly_design(),
        observed_days=observed_days,
        analysis_end_date=end_ts,
    )
    window = report_data.analysis_window(result)
    self.assertEqual(window.interval_days, 7)
    self.assertTrue(window.is_weekly)
    self.assertEqual(window.observed_periods, expected_periods)
    self.assertEqual(window.observed_days, expected_days)
    self.assertEqual(window.planned_periods, 3)
    self.assertEqual(window.cooldown_periods, expected_cooldown_periods)
    self.assertEqual(window.has_cooldown, expected_has_cooldown)
    self.assertEqual(window.planned_end, pd.Timestamp('2020-04-13'))
    self.assertEqual(window.cooldown_start, pd.Timestamp('2020-04-20'))
    self.assertEqual(window.cooldown_end, pd.Timestamp(expected_cooldown_end))

  @parameterized.named_parameters(
      ('no_cooldown', '2020-04-19', 3, 0),
      ('one_week_cooldown', '2020-04-26', 4, 1),
  )
  def test_analysis_window_snaps_unaligned_end_dates(
      self, end: str, expected_periods: int, expected_cooldown_periods: int
  ):
    window = report_data.AnalysisWindow(
        start=pd.Timestamp('2020-03-30'),
        end=pd.Timestamp(end),
        planned_days=21,
        interval_days=7,
    )
    self.assertEqual(window.observed_periods, expected_periods)
    self.assertEqual(window.cooldown_periods, expected_cooldown_periods)

  def test_period_gap_counts_weekly_periods(self):
    result = report_test_utils.make_analysis_result(
        self._weekly_design(), observed_days=21, lift=360.0
    )
    window = report_data.analysis_window(result)
    metrics = result.results['cell_1']
    pw = metrics.pointwise_difference.copy()
    pw.loc[window.end, 'lower_bound'] = -5.0
    gap = report_data.period_gap(
        dataclasses.replace(metrics, pointwise_difference=pw), window
    )
    assert gap is not None
    self.assertAlmostEqual(gap.mean, 120.0)
    self.assertEqual(gap.periods, 3)
    self.assertEqual(gap.periods_above_zero, 2)

  def test_effect_split_weekly_cooldown(self):
    result = report_test_utils.make_analysis_result(
        self._weekly_design(), observed_days=28
    )
    window = report_data.analysis_window(result)
    cd_cum = pd.DataFrame(
        {
            'lift': [100.0, 220.0, 360.0, 410.0],
            'lower_bound': [50.0, 120.0, 200.0, 230.0],
            'upper_bound': [150.0, 320.0, 520.0, 590.0],
        },
        index=pd.date_range('2020-03-30', periods=4, freq='7D'),
    )
    metrics = dataclasses.replace(
        result.results['cell_1'], cumulative_lift=cd_cum
    )
    split = report_data.effect_split(metrics, window)
    self.assertIsNotNone(split)
    assert split is not None
    self.assertAlmostEqual(split.test_effect, 360.0)
    self.assertAlmostEqual(split.cooldown_effect, 50.0)
    self.assertAlmostEqual(cast(float, split.test_lower), 200.0)
    self.assertAlmostEqual(cast(float, split.test_upper), 520.0)

  def test_confidence_level(self):
    assert self.design.design_config is not None
    design = dataclasses.replace(
        self.design,
        design_config=dataclasses.replace(self.design.design_config, alpha=0.2),
    )
    result = report_test_utils.make_analysis_result(design, alpha=0.05)
    self.assertAlmostEqual(report_data.confidence_level(result), 0.95)
    default_result = report_test_utils.make_analysis_result(design)
    fallback_result = dataclasses.replace(
        default_result,
        analysis_config=dataclasses.replace(
            default_result.analysis_config, alpha=None
        ),
    )
    self.assertAlmostEqual(report_data.confidence_level(fallback_result), 0.8)
    missing_alpha = dataclasses.replace(
        fallback_result,
        analysis_config=dataclasses.replace(
            fallback_result.analysis_config,
            design=dataclasses.replace(design, design_config=None),
        ),
    )
    with self.assertRaisesRegex(ValueError, 'requires alpha'):
      report_data.confidence_level(missing_alpha)

  def test_effect_split_with_cooldown(self):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=37, lift=370.0, half_width=100.0
    )
    window = report_data.analysis_window(result)
    metrics = result.results['cell_1']
    split = report_data.effect_split(metrics, window)
    self.assertIsNotNone(split)
    assert split is not None
    # Constant daily lift = 10.0: 300.0 over 30 test days + 70.0 over 7 days.
    self.assertAlmostEqual(split.test_effect, 300.0)
    self.assertAlmostEqual(split.cooldown_effect, 70.0)
    expected_half = 100.0 * math.sqrt(30.0 / 37.0)
    self.assertAlmostEqual(
        cast(float, split.test_lower), 300.0 - expected_half
    )
    self.assertAlmostEqual(
        cast(float, split.test_upper), 300.0 + expected_half
    )

  def test_effect_split_returns_none_without_cooldown(self):
    no_cooldown = report_test_utils.make_analysis_result(
        self.design, observed_days=30
    )
    self.assertIsNone(
        report_data.effect_split(
            no_cooldown.results['cell_1'],
            report_data.analysis_window(no_cooldown),
        )
    )

  def test_window_totals_filters_to_analysis_window(self):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=2
    )
    window = report_data.AnalysisWindow(
        start=pd.Timestamp('2020-03-31'),
        end=pd.Timestamp('2020-04-01'),
        planned_days=2,
    )
    # 1 pretest row, 2 in-window rows, 1 post-window row.
    cf = pd.DataFrame(
        {
            'observed': [90_000.0, 120.0, 180.0, 50_000.0],
            'counterfactual': [10_000.0, 100.0, 150.0, 10_000.0],
            'lower_bound': [float('nan'), 85.0, 135.0, 9_000.0],
            'upper_bound': [float('nan'), 115.0, 165.0, 11_000.0],
        },
        index=pd.to_datetime(
            ['2020-03-30', '2020-03-31', '2020-04-01', '2020-04-02']
        ),
    )
    metrics = dataclasses.replace(
        result.results['cell_1'], counterfactual_conversions=cf
    )
    totals = report_data.window_totals(metrics, window)
    self.assertIsNotNone(totals)
    assert totals is not None
    self.assertAlmostEqual(totals.observed, 300.0)
    self.assertAlmostEqual(totals.counterfactual, 250.0)
    self.assertEqual(totals.periods, 2)

  def test_window_totals_drops_non_finite_pairs_and_returns_none_when_empty(
      self,
  ):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=3
    )
    window = report_data.AnalysisWindow(
        start=pd.Timestamp('2020-03-31'),
        end=pd.Timestamp('2020-04-02'),
        planned_days=3,
    )
    partial_cf = pd.DataFrame(
        {
            'observed': [120.0, float('inf'), 180.0],
            'counterfactual': [100.0, 200.0, float('nan')],
        },
        index=pd.to_datetime(['2020-03-31', '2020-04-01', '2020-04-02']),
    )
    partial = report_data.window_totals(
        dataclasses.replace(
            result.results['cell_1'], counterfactual_conversions=partial_cf
        ),
        window,
    )
    self.assertIsNotNone(partial)
    assert partial is not None
    self.assertAlmostEqual(partial.observed, 120.0)
    self.assertAlmostEqual(partial.counterfactual, 100.0)
    self.assertEqual(partial.periods, 1)

    empty_cf = partial_cf.iloc[1:]
    self.assertIsNone(
        report_data.window_totals(
            dataclasses.replace(
                result.results['cell_1'], counterfactual_conversions=empty_cf
            ),
            window,
        )
    )
    self.assertIsNone(
        report_data.window_totals(
            dataclasses.replace(
                result.results['cell_1'],
                counterfactual_conversions=pd.DataFrame(),
            ),
            window,
        )
    )

  def test_period_gap(self):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=37, lift=740.0
    )
    window = report_data.analysis_window(result)
    metrics = result.results['cell_1']

    # Daily lift = 20.0, band half-width = 15.0 -> lower_bound = 5.0 > 0;
    # setting one in-window lower_bound to 0.0 pins strictly > 0.
    pw = metrics.pointwise_difference.copy()
    pw.loc[window.start, 'lower_bound'] = 0.0
    gap = report_data.period_gap(
        dataclasses.replace(metrics, pointwise_difference=pw), window
    )
    self.assertIsNotNone(gap)
    assert gap is not None
    self.assertAlmostEqual(gap.mean, 20.0)
    self.assertEqual(gap.periods, 37)
    self.assertEqual(gap.periods_above_zero, 36)


class SpendPacingAndExecutionChecksTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geos = report_test_utils.locations(6)
    self.single_design = report_test_utils.make_design(
        self.geos, {'cell_1': self.geos[:2]}
    )
    self.multicell_design = report_test_utils.make_multicell_design(self.geos)

  def test_spend_by_group_single_cell_and_index(self):
    single_result, single_data = report_test_utils.make_analysis_inputs(
        self.single_design, observed_days=report_test_utils.TEST_DAYS + 7
    )
    # Uppercase columns should be accepted without mutating caller DataFrame.
    upper_data = single_data.rename(columns=str.upper)
    frame = report_data.spend_by_group(single_result, upper_data, 'cell_1')
    self.assertEqual(list(frame.columns), ['date', 'group', 'spend', 'index'])
    self.assertEqual(set(frame['group']), {'Treatment', 'Control'})
    self.assertIn('DATE', upper_data.columns)
    # Treatment geos '200501' (idx 0 -> 50) and '200803' (idx 4 -> 70) = 120.
    pretest_treat = frame[
        (frame['group'] == 'Treatment')
        & (frame['date'] == pd.Timestamp('2020-01-01'))
    ].iloc[0]
    self.assertAlmostEqual(pretest_treat['spend'], 120.0)
    self.assertAlmostEqual(pretest_treat['index'], 100.0)
    # During test (factor 1.5), treatment spend is 180.0 (index 150).
    test_treat = frame[
        (frame['group'] == 'Treatment')
        & (frame['date'] == pd.Timestamp('2020-04-01'))
    ].iloc[0]
    self.assertAlmostEqual(test_treat['spend'], 180.0)
    self.assertAlmostEqual(test_treat['index'], 150.0)

    # Missing spend column returns empty frame; unknown cell raises.
    no_spend = report_data.spend_by_group(
        single_result, single_data.drop(columns=[api.SPEND]), 'cell_1'
    )
    self.assertEmpty(no_spend)
    self.assertEqual(
        list(no_spend.columns), ['date', 'group', 'spend', 'index']
    )
    with self.assertRaisesRegex(ValueError, 'Unknown cell'):
      report_data.spend_by_group(single_result, single_data, 'cell_99')

  def test_spend_by_group_multicell_labels_and_columns(self):
    multi_result, multi_data = report_test_utils.make_analysis_inputs(
        self.multicell_design, observed_days=report_test_utils.TEST_DAYS + 7
    )
    window = report_data.analysis_window(multi_result)
    c1 = report_data.spend_by_group(multi_result, multi_data, 'cell_1')
    c2 = report_data.spend_by_group(multi_result, multi_data, 'cell_2')
    self.assertEqual(set(c1['group']), {'Treatment 1', 'Control'})
    self.assertEqual(set(c2['group']), {'Treatment 2', 'Control'})
    t1_test = c1[(c1['group'] == 'Treatment 1') & (c1['date'] == window.start)]
    t2_test = c2[(c2['group'] == 'Treatment 2') & (c2['date'] == window.start)]
    self.assertAlmostEqual(float(t1_test['index'].iloc[0]), 0.0)
    self.assertAlmostEqual(float(t2_test['index'].iloc[0]), 200.0)

  def test_spend_by_group_excludes_washout_and_post_window_dates(self):
    base_result, data = report_test_utils.make_analysis_inputs(
        self.single_design
    )
    cutoff = pd.Timestamp('2020-03-20')
    result = dataclasses.replace(
        base_result,
        analysis_config=dataclasses.replace(
            base_result.analysis_config, pretest_end_date=cutoff
        ),
    )
    window = report_data.analysis_window(result)
    washout = (data[api.DATE] > cutoff) & (data[api.DATE] < window.start)
    data.loc[washout, api.SPEND] = 999_999.0
    post_row = pd.DataFrame([{
        api.DATE: window.end + pd.Timedelta(days=5),
        api.LOCATION: self.geos[0],
        api.CONVERSIONS: 100.0,
        api.SPEND: 500.0,
    }])
    grouped = report_data.spend_by_group(
        result, pd.concat([data, post_row], ignore_index=True), 'cell_1'
    )
    self.assertIn(cutoff, set(grouped['date']))
    self.assertEmpty(
        grouped[(grouped['date'] > cutoff) & (grouped['date'] < window.start)]
    )
    self.assertLessEqual(grouped['date'].max(), window.end)
    test_treat = grouped[
        (grouped['group'] == 'Treatment') & (grouped['date'] >= window.start)
    ]
    self.assertAlmostEqual(float(test_treat['index'].iloc[0]), 150.0, places=3)

  def test_spend_by_group_zero_pretest_yields_nan_index(self):
    result, data = report_test_utils.make_analysis_inputs(self.single_design)
    window = report_data.analysis_window(result)
    data.loc[
        (data[api.DATE] < window.start)
        & (data[api.LOCATION].isin(self.single_design.control_geos)),
        api.SPEND,
    ] = 0.0
    grouped = report_data.spend_by_group(result, data, 'cell_1')
    ctrl = grouped[grouped['group'] == 'Control']
    treat = grouped[grouped['group'] == 'Treatment']
    self.assertTrue(ctrl['index'].isna().all())
    self.assertTrue(treat['index'].notna().all())

  def test_execution_checks_single_cell_holdback(self):
    result, data = report_test_utils.make_analysis_inputs(
        self.single_design, observed_days=report_test_utils.TEST_DAYS + 7
    )
    (check,) = report_data.execution_checks(result, data)
    self.assertEqual(check.cell, 'cell_1')
    self.assertEqual(check.label, 'Treatment')
    self.assertTrue(check.has_spend)
    self.assertAlmostEqual(cast(float, check.observed_change), 0.5)
    self.assertAlmostEqual(cast(float, check.control_change), 0.0)
    self.assertIsNone(check.planned_change)
    self.assertIsNone(check.verified)
    self.assertEmpty(check.issue_geos)
    self.assertIsNone(check.status)

  def test_execution_checks_multicell_clean_and_issue_geo(self):
    result, clean_data = report_test_utils.make_analysis_inputs(
        self.multicell_design, observed_days=report_test_utils.TEST_DAYS + 7
    )
    go_dark, heavy_up = report_data.execution_checks(result, clean_data)
    self.assertEqual(go_dark.label, 'Treatment 1')
    self.assertAlmostEqual(cast(float, go_dark.observed_change), -1.0)
    self.assertIs(go_dark.verified, True)
    self.assertIs(go_dark.status, True)
    self.assertEqual(heavy_up.label, 'Treatment 2')
    self.assertAlmostEqual(cast(float, heavy_up.observed_change), 1.0)
    self.assertIs(heavy_up.verified, True)
    self.assertIs(heavy_up.status, True)

    # One go-dark geo keeps spending -> trips issue_geos with display name.
    issue_geo = self.geos[0]
    issue_data = report_test_utils.make_analysis_data(
        self.multicell_design, spend_issue_geo=issue_geo
    )
    bad_go_dark, ok_heavy_up = report_data.execution_checks(
        result, issue_data, geo_metadata={issue_geo: 'New York, NY'}
    )
    self.assertEqual(bad_go_dark.issue_geos, ('New York, NY',))
    self.assertIs(bad_go_dark.verified, False)
    self.assertIs(bad_go_dark.status, False)
    self.assertIs(ok_heavy_up.verified, True)

  def test_execution_checks_seasonality(self):
    result, data = report_test_utils.make_analysis_inputs(
        self.multicell_design, observed_days=report_test_utils.TEST_DAYS + 7
    )
    # Double all spend during test (seasonality): DiD should still see +100%
    # heavy-up relative to control trend (2x * 2x / 2x - 1 = +1.0).
    window = report_data.analysis_window(result)
    in_test = (data[api.DATE] >= window.start) & (
        data[api.DATE] <= window.test_end
    )
    data.loc[in_test, 'spend_cell_2'] *= 2.0
    _, heavy_up = report_data.execution_checks(result, data)
    self.assertAlmostEqual(cast(float, heavy_up.control_change), 1.0)
    self.assertAlmostEqual(cast(float, heavy_up.observed_change), 1.0)
    # Raw change without the control trend: 2x plan * 2x season - 1.
    self.assertAlmostEqual(cast(float, heavy_up.treatment_change), 3.0)
    self.assertIs(heavy_up.verified, True)

  @parameterized.named_parameters(
      ('no_data', lambda d, w: None),
      ('pretest_only', lambda d, w: d[d[api.DATE] < w.start]),
      ('missing_date_column', lambda d, w: d.drop(columns=[api.DATE])),
  )
  def test_execution_checks_without_test_spend(self, make_bad_data):
    result, data = report_test_utils.make_analysis_inputs(self.multicell_design)
    window = report_data.analysis_window(result)
    checks = report_data.execution_checks(result, make_bad_data(data, window))
    self.assertLen(checks, 2)
    self.assertFalse(any(c.has_spend for c in checks))

  def test_sparse_zero_spend_dates_are_zero_filled(self):
    result, data = report_test_utils.make_analysis_inputs(self.multicell_design)
    window = report_data.analysis_window(result)
    # Drop all zero-spend treatment rows for cell_1 during the test except 1
    # stray day with tiny spend (1.0): spend should average over all 30 active
    # test periods (1/30), not 1 period, and spend_by_group must retain 0.0
    # rows for all 30 test dates.
    cell1_geos = self.multicell_design.designs['cell_1'].treatment_geos
    in_test = (data[api.DATE] >= window.start) & (
        data[api.DATE] <= window.test_end
    )
    sparse = data[
        ~(
            data[api.LOCATION].isin(cell1_geos)
            & in_test
            & (data[api.DATE] != window.start)
        )
    ].copy()
    sparse.loc[
        (sparse[api.LOCATION] == self.geos[0])
        & (sparse[api.DATE] == window.start),
        'spend_cell_1',
    ] = 1.0

    grouped = report_data.spend_by_group(result, sparse, 'cell_1')
    treat_test = grouped[
        (grouped['group'] == 'Treatment 1') & (grouped['date'] >= window.start)
    ]
    self.assertLen(treat_test, 30)
    self.assertAlmostEqual(float(treat_test['spend'].sum()), 1.0)

    go_dark, _ = report_data.execution_checks(result, sparse)
    # 1.0 over 30 test periods vs 120.0 pretest per-period = 1 / 3600 - 1.
    self.assertAlmostEqual(
        cast(float, go_dark.observed_change), 1.0 / 3600.0 - 1.0
    )
    self.assertIs(go_dark.verified, True)
    self.assertEmpty(go_dark.issue_geos)

  def test_excluded_dates_filtered_from_spend_and_checks(self):
    result, data = report_test_utils.make_analysis_inputs(self.single_design)
    outlier_date = pd.Timestamp('2020-03-15')
    data.loc[data[api.DATE] == outlier_date, api.SPEND] = 999_999.0
    result_with_excl = dataclasses.replace(
        result, excluded_dates={outlier_date}
    )

    grouped = report_data.spend_by_group(result_with_excl, data, 'cell_1')
    self.assertNotIn(outlier_date, set(grouped['date']))
    (check,) = report_data.execution_checks(result_with_excl, data)
    self.assertAlmostEqual(cast(float, check.observed_change), 0.5)

  @parameterized.named_parameters(
      ('silent_geo', 0.0, ('New York, NY',), False),
      ('all_geos_spend', 1.0, (), None),
  )
  def test_execution_checks_zero_pretest_holdback(
      self,
      geo0_factor: float,
      expected_issues: tuple[str, ...],
      expected_status: bool | None,
  ):
    result, data = report_test_utils.make_analysis_inputs(self.single_design)
    window = report_data.analysis_window(result)
    data.loc[data[api.DATE] < window.start, api.SPEND] = 0.0
    data.loc[
        (data[api.LOCATION] == self.geos[0]) & (data[api.DATE] >= window.start),
        api.SPEND,
    ] *= geo0_factor
    (check,) = report_data.execution_checks(
        result, data, geo_metadata={self.geos[0]: 'New York, NY'}
    )
    self.assertTrue(check.has_spend)
    self.assertIsNone(check.observed_change)
    self.assertEqual(check.issue_geos, expected_issues)
    self.assertIs(check.status, expected_status)

  def test_execution_checks_ignores_washout_gap(self):
    base_result, data = report_test_utils.make_analysis_inputs(
        self.multicell_design
    )
    cutoff = pd.Timestamp('2020-03-20')
    result = dataclasses.replace(
        base_result,
        analysis_config=dataclasses.replace(
            base_result.analysis_config, pretest_end_date=cutoff
        ),
    )
    window = report_data.analysis_window(result)
    washout = (data[api.DATE] > cutoff) & (data[api.DATE] < window.start)
    data.loc[washout, ['spend_cell_1', 'spend_cell_2']] = 999_999.0
    go_dark, heavy_up = report_data.execution_checks(result, data)
    self.assertAlmostEqual(cast(float, go_dark.observed_change), -1.0)
    self.assertIs(go_dark.verified, True)
    self.assertAlmostEqual(cast(float, heavy_up.observed_change), 1.0)
    self.assertIs(heavy_up.verified, True)

  def test_execution_checks_control_spend_outage(self):
    single_result, single_data = report_test_utils.make_analysis_inputs(
        self.single_design
    )
    single_window = report_data.analysis_window(single_result)
    in_control_test = (single_data[api.DATE] >= single_window.start) & (
        single_data[api.LOCATION].isin(self.single_design.control_geos)
    )
    single_data.loc[in_control_test, api.SPEND] = 0.0
    (outage_check,) = report_data.execution_checks(single_result, single_data)
    self.assertAlmostEqual(cast(float, outage_check.control_change), -1.0)
    self.assertAlmostEqual(cast(float, outage_check.observed_change), 0.5)

  def test_excluded_geos_ignored_by_spend_and_checks(self):
    design = dataclasses.replace(self.single_design, excluded_geos={'EXCL_1'})
    result, data = report_test_utils.make_analysis_inputs(design)
    window = report_data.analysis_window(result)
    excl_rows = pd.DataFrame([
        {
            api.DATE: dt,
            api.LOCATION: 'EXCL_1',
            api.CONVERSIONS: 100.0,
            api.SPEND: 999.0,
        }
        for dt in [pd.Timestamp('2019-10-01'), window.start]
    ])
    pretest_plus_excl = pd.concat(
        [data[data[api.DATE] < window.start], excl_rows], ignore_index=True
    )
    grouped = report_data.spend_by_group(result, pretest_plus_excl, 'cell_1')
    self.assertEqual(grouped['date'].min(), report_test_utils.PRETEST_START)
    self.assertEmpty(grouped[grouped['date'] >= window.start])
    (check,) = report_data.execution_checks(result, pretest_plus_excl)
    self.assertFalse(check.has_spend)
    self.assertIsNone(check.verified)

  @parameterized.named_parameters(
      ('large_drop', -0.64, False),
      ('exact_zero', 0.0, False),
      ('sub_half_percent', 0.004, False),
      ('flat_boundary_0_5pct', 0.005, False),
      ('above_flat_boundary', 0.006, None),
  )
  def test_execution_check_status_for_holdback(
      self, change: float, expected: bool | None
  ):
    check = report_data.ExecutionCheck(
        cell='cell_1',
        label='Treatment',
        experiment_type=_HOLDBACK,
        has_spend=True,
        observed_change=change,
    )
    self.assertIs(check.status, expected)

  @parameterized.named_parameters(
      ('full_drop', -1.0, None),
      ('above_flat_drop', -0.006, None),
      ('flat_boundary_drop', -0.005, False),
      ('exact_zero', 0.0, False),
      ('spend_increase', 0.5, False),
  )
  def test_execution_check_status_for_unverified_go_dark(
      self, change: float, expected: bool | None
  ):
    check = report_data.ExecutionCheck(
        cell='cell_1',
        label='Treatment',
        experiment_type=_GO_DARK,
        has_spend=True,
        observed_change=change,
    )
    self.assertIs(check.status, expected)

  @parameterized.named_parameters(
      ('go_dark_wrong_direction', _GO_DARK, -0.05, 1.049, False, True),
      ('go_dark_flat', _GO_DARK, -0.10, 1.0, False, True),
      ('go_dark_small_on_target', _GO_DARK, -0.10, 0.90, True, False),
      ('go_dark_large_on_target', _GO_DARK, -0.5, 0.5, True, False),
      ('heavy_up_flat_boundary', _HEAVY_UP, 0.10, 1.001, False, False),
      ('heavy_up_wrong_direction', _HEAVY_UP, 0.05, 0.95, False, True),
      ('heavy_up_small_on_target', _HEAVY_UP, 0.10, 1.10, True, False),
      ('heavy_up_plan_miss', _HEAVY_UP, 1.0, 1.20, False, False),
  )
  def test_execution_checks_small_planned_changes(
      self,
      exp_type: api.ExperimentType,
      budget_pct: float,
      test_multiplier: float,
      expect_verified: bool,
      expect_issues: bool,
  ):
    design = dataclasses.replace(
        report_test_utils.make_design(
            self.geos,
            {'cell_1': self.geos[:2]},
            experiment_types={'cell_1': exp_type},
        ),
        constraints=api.Constraints(
            budget_constraint={'cell_1': api.Budget(budget_pct=budget_pct)}
        ),
    )
    result = report_test_utils.make_analysis_result(design, observed_days=30)
    data = report_test_utils.make_data(
        self.geos,
        n_days=report_test_utils.PRETEST_DAYS + 30,
        include_metrics=True,
    )
    window = report_data.analysis_window(result)
    in_treat_test = (
        (data[api.DATE] >= window.start)
        & (data[api.DATE] <= window.test_end)
        & (data[api.LOCATION].isin(self.geos[:2]))
    )
    data.loc[in_treat_test, api.SPEND] *= test_multiplier
    (check,) = report_data.execution_checks(result, data)
    self.assertIs(check.verified, expect_verified)
    self.assertIs(check.status, expect_verified)
    self.assertEqual(bool(check.issue_geos), expect_issues)

  def test_execution_checks_weekly_and_cooldown_exclusion(self):
    weekly_design = dataclasses.replace(
        report_test_utils.make_design(
            self.geos,
            {'cell_1': self.geos[:2]},
            experiment_types={'cell_1': _GO_DARK},
            time_granularity=api.TimeGranularity.WEEKLY,
            experiment_duration=datetime.timedelta(weeks=3),
        ),
        constraints=api.Constraints(
            budget_constraint={'cell_1': api.Budget(budget_pct=-1.0)}
        ),
    )
    weekly_result, weekly_data = report_test_utils.make_analysis_inputs(
        weekly_design, observed_days=28
    )
    window = report_data.analysis_window(weekly_result)
    # Cooldown resume spike in week 4 must be excluded from execution checks.
    weekly_data.loc[
        (weekly_data[api.DATE] >= window.cooldown_start)
        & (weekly_data[api.LOCATION].isin(self.geos[:2])),
        api.SPEND,
    ] = 500.0
    (check,) = report_data.execution_checks(weekly_result, weekly_data)
    self.assertTrue(check.has_spend)
    self.assertAlmostEqual(cast(float, check.observed_change), -1.0)
    self.assertAlmostEqual(cast(float, check.control_change), 0.0)
    self.assertIs(check.verified, True)
    self.assertEmpty(check.issue_geos)

  def test_execution_checks_partial_go_dark_flags_geo_over_share(self):
    # Partial go-dark (-50%) geo exceeding 1 + planned + tolerance (62.5%)
    # is flagged in issue_geos.
    partial_design = report_test_utils.make_multicell_design(
        self.geos, budget_pcts={'cell_1': -0.5, 'cell_2': 1.0}
    )
    partial_res, partial_data = report_test_utils.make_analysis_inputs(
        partial_design
    )
    window = report_data.analysis_window(partial_res)
    in_test = (partial_data[api.DATE] >= window.start) & (
        partial_data[api.DATE] <= window.test_end
    )
    pre_ref = partial_data[
        partial_data[api.DATE] == pd.Timestamp('2020-01-01')
    ].set_index(api.LOCATION)['spend_cell_1']
    # geo 0 cuts to 50% (ok), geo 1 stays at 75% (> 62.5% -> flagged).
    partial_data.loc[
        in_test & (partial_data[api.LOCATION] == self.geos[0]), 'spend_cell_1'
    ] = 0.50 * pre_ref[self.geos[0]]
    partial_data.loc[
        in_test & (partial_data[api.LOCATION] == self.geos[1]), 'spend_cell_1'
    ] = 0.75 * pre_ref[self.geos[1]]
    bad_partial, _ = report_data.execution_checks(
        partial_res, partial_data, geo_metadata={self.geos[1]: 'Los Angeles'}
    )
    self.assertEqual(bad_partial.issue_geos, ('Los Angeles',))
    self.assertIs(bad_partial.verified, False)

  def test_execution_checks_heavy_up_seasonality_adjusted_geo_flag(self):
    # Control doubles (trend=2.0), so a heavy-up geo growing only +50%
    # (1.5x < 2.0x) is flagged despite nominal growth.
    mc_res, mc_data = report_test_utils.make_analysis_inputs(
        self.multicell_design
    )
    window = report_data.analysis_window(mc_res)
    seasonal = mc_data.copy()
    in_mc_test = (seasonal[api.DATE] >= window.start) & (
        seasonal[api.DATE] <= window.test_end
    )
    seasonal.loc[in_mc_test, 'spend_cell_2'] *= 2.0
    # Scale geo 2 from 4x pretest down to 1.5x pretest (< 2x control trend).
    seasonal.loc[
        in_mc_test & (seasonal[api.LOCATION] == self.geos[2]), 'spend_cell_2'
    ] *= (1.5 / 4.0)
    _, seasonal_hu = report_data.execution_checks(
        mc_res, seasonal, geo_metadata={self.geos[2]: 'Chicago'}
    )
    self.assertEqual(seasonal_hu.issue_geos, ('Chicago',))
    self.assertIs(seasonal_hu.verified, False)

  def test_execution_checks_uppercase_columns(self):
    mc_res, mc_data = report_test_utils.make_analysis_inputs(
        self.multicell_design
    )
    upper_checks = report_data.execution_checks(
        mc_res, mc_data.rename(columns=str.upper)
    )
    self.assertTrue(all(c.has_spend for c in upper_checks))


_FLAGGED = report_test_utils.FLAGGED_GEO
_EMPTY = report_test_utils.EMPTY_GEO
_USER_GEO = report_test_utils.USER_EXCLUDED_GEO
_GAP = report_test_utils.GAP_GEO
_SPIKE = report_test_utils.SPIKE_DATE
_USER_DATE = report_test_utils.USER_EXCLUDED_DATE


def _quality(
    design: api.Design, data: pd.DataFrame | None = None
) -> report_data.PretestQuality:
  return cast(
      report_data.PretestQuality, report_data.pretest_quality(design, data)
  )


# A geo whose only row falls on a date that the design excluded.
_EXCLUDED_DATE_GEO = '299999'


def _with_geo_on_excluded_date(design: api.Design) -> api.Design:
  """Adds one row of `_EXCLUDED_DATE_GEO` on the user-excluded date."""
  data = cast(pd.DataFrame, design.data)
  row = data[data['date'] == _USER_DATE].head(1)
  return dataclasses.replace(
      design, data=pd.concat([data, row.assign(location=_EXCLUDED_DATE_GEO)])
  )


class PretestQualityTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.design = report_test_utils.make_quality_design()
    self.quality = _quality(self.design)

  def test_findings_and_geo_statuses(self):
    self.assertLen(self.quality.geos, len(report_test_utils.DMA_CODES))
    self.assertEqual(self.quality.flagged_geos, (_FLAGGED,))
    self.assertEqual(self.quality.empty_geos, (_EMPTY,))
    self.assertEqual(self.quality.user_excluded_geos, (_USER_GEO,))
    self.assertEqual(self.quality.flagged_dates, (_SPIKE,))
    self.assertEqual(self.quality.user_excluded_dates, (_USER_DATE,))
    self.assertTrue(self.quality.geos_auto_excluded)
    self.assertTrue(self.quality.dates_auto_excluded)
    self.assertEqual(
        {
            geo: self.quality.geo_status(geo)
            for geo in (_FLAGGED, _EMPTY, _USER_GEO)
        },
        {
            _FLAGGED: report_data.GeoStatus.FLAGGED,
            _EMPTY: report_data.GeoStatus.NO_CONVERSIONS,
            _USER_GEO: report_data.GeoStatus.USER_EXCLUDED,
        },
    )
    self.assertEqual(
        self.quality.geo_status(_GAP), report_data.GeoStatus.HAS_DATA
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='flags_excluded',
          auto_exclude=True,
          geos=(_EMPTY, _USER_GEO),
          dates=(_USER_DATE,),
      ),
      dict(
          testcase_name='flags_kept',
          auto_exclude=False,
          geos=(_EMPTY, _FLAGGED, _USER_GEO),
          dates=(_SPIKE, _USER_DATE),
      ),
  )
  def test_suggested_exclusions(self, auto_exclude, geos, dates):
    quality = (
        self.quality
        if auto_exclude
        else _quality(report_test_utils.make_quality_design(auto_exclude=False))
    )
    self.assertEqual(quality.suggested_exclusions(), (geos, dates))

  def test_has_suggestions(self):
    self.assertTrue(self.quality.has_suggestions)
    auto_excluded_only = dataclasses.replace(self.quality, empty_geos=())
    self.assertFalse(auto_excluded_only.has_suggestions)
    self.assertTrue(
        dataclasses.replace(
            auto_excluded_only, geos_auto_excluded=False
        ).has_suggestions
    )
    self.assertTrue(
        dataclasses.replace(
            auto_excluded_only, flagged_geos=(), dates_auto_excluded=False
        ).has_suggestions
    )

  def test_without_quality_check_result(self):
    design = dataclasses.replace(self.design, quality_check_result=None)
    quality = _quality(design)

    self.assertEmpty(quality.flagged_geos)
    self.assertEmpty(quality.flagged_dates)
    self.assertFalse(quality.geos_auto_excluded)
    # Unflagged, the geo with spend but no conversions is suggested instead.
    self.assertEqual(quality.empty_geos, (_EMPTY, _FLAGGED))

  def test_flags_that_the_user_also_excluded(self):
    constraints = cast(api.Constraints, self.design.constraints)
    design = dataclasses.replace(
        self.design,
        constraints=dataclasses.replace(
            constraints,
            excluded_geos={*constraints.excluded_geos, _FLAGGED},
            excluded_dates={*constraints.excluded_dates, _SPIKE},
        ),
    )
    quality = _quality(design)

    # User exclusions come first, so the geo and date count only once.
    self.assertEmpty(quality.flagged_geos)
    self.assertEmpty(quality.flagged_dates)
    self.assertEqual(quality.user_excluded_geos, (_FLAGGED, _USER_GEO))
    self.assertEqual(quality.user_excluded_dates, (_SPIKE, _USER_DATE))

  @parameterized.named_parameters(
      dict(testcase_name='with_constraints', use_constraints=True),
      dict(testcase_name='without_constraints', use_constraints=False),
  )
  def test_out_of_data_exclusions(self, use_constraints):
    extra_user_geo = '299998'
    extra_outlier_geo = '299997'
    extra_date = pd.Timestamp('2020-05-01')
    constraints = cast(api.Constraints, self.design.constraints)
    qc = cast(api.QualityCheckResult, self.design.quality_check_result)
    updated_constraints = None
    if use_constraints:
      updated_constraints = dataclasses.replace(
          constraints,
          excluded_geos={*constraints.excluded_geos, extra_user_geo},
          excluded_dates={*constraints.excluded_dates, extra_date},
      )
    design = dataclasses.replace(
        self.design,
        excluded_geos={
            *self.design.excluded_geos,
            extra_user_geo,
            extra_outlier_geo,
        },
        excluded_dates={*self.design.excluded_dates, extra_date},
        constraints=updated_constraints,
        quality_check_result=dataclasses.replace(
            qc, outlier_geos={*qc.outlier_geos, extra_outlier_geo}
        ),
    )
    quality = _quality(design)

    # User exclusions outside the data stay in suggested_exclusions(), while
    # out-of-data outlier geos are omitted from both flagged and user geos.
    self.assertEqual(quality.user_excluded_geos, (_USER_GEO, extra_user_geo))
    self.assertEqual(quality.user_excluded_dates, (_USER_DATE, extra_date))
    self.assertEqual(quality.flagged_geos, (_FLAGGED,))
    self.assertEqual(
        quality.suggested_exclusions(),
        ((_EMPTY, _USER_GEO, extra_user_geo), (_USER_DATE, extra_date)),
    )
    totals = report_data.pretest_totals(design, quality)
    self.assertEqual(
        list(totals.loc[totals['marked'], 'date']), [_SPIKE, _USER_DATE]
    )

  @parameterized.named_parameters(
      dict(testcase_name='flags_excluded', auto_exclude=True),
      dict(testcase_name='flags_kept', auto_exclude=False),
  )
  def test_without_constraints(self, auto_exclude):
    base = (
        self.design
        if auto_exclude
        else report_test_utils.make_quality_design(auto_exclude=False)
    )
    design = dataclasses.replace(base, constraints=None)
    quality = _quality(design)

    # The design's exclusions that the checks didn't make are the user's.
    self.assertEqual(quality.user_excluded_geos, (_USER_GEO,))
    self.assertEqual(quality.user_excluded_dates, (_USER_DATE,))
    self.assertEqual(quality.flagged_geos, (_FLAGGED,))
    self.assertEqual(quality.flagged_dates, (_SPIKE,))

  def test_without_pretest_data(self):
    design = dataclasses.replace(self.design, data=None)
    self.assertIsNone(report_data.pretest_quality(design))
    self.assertIsNone(report_data.pretest_quality(design, pd.DataFrame()))
    data = cast(pd.DataFrame, self.design.data)
    for column in ('date', 'location', 'conversions'):
      with self.subTest(missing=column):
        self.assertIsNone(
            report_data.pretest_quality(design, data.drop(columns=[column]))
        )
    with self.assertRaisesRegex(ValueError, 'no pretest data'):
      report_data.pretest_totals(design, self.quality)
    with self.assertRaisesRegex(ValueError, 'no pretest data'):
      report_data.geo_quality_frame(design, self.quality)

  def test_pretest_totals(self):
    totals = report_data.pretest_totals(self.design, self.quality)

    self.assertEqual(
        list(totals.columns), ['date', 'conversions', 'spend', 'marked']
    )
    self.assertLen(totals, report_test_utils.PRETEST_DAYS)
    self.assertEqual(
        list(totals.loc[totals['marked'], 'date']), [_SPIKE, _USER_DATE]
    )
    data = cast(pd.DataFrame, self.design.data)
    first_day = data[
        (data['date'] == report_test_utils.PRETEST_START)
        & (data['location'] != _USER_GEO)
    ]
    self.assertAlmostEqual(
        totals['conversions'].iloc[0], first_day['conversions'].sum()
    )
    self.assertAlmostEqual(totals['spend'].iloc[0], first_day['spend'].sum())

  def test_pretest_totals_sum_the_spend_of_every_cell(self):
    data = cast(pd.DataFrame, self.design.data).rename(
        columns={'spend': 'spend_cell_1'}
    )
    data['spend_cell_2'] = 2.0 * data['spend_cell_1']
    totals = report_data.pretest_totals(
        self.design, _quality(self.design, data), data
    )

    self.assertEqual(
        list(totals.columns), ['date', 'conversions', 'spend', 'marked']
    )
    first_day = data[
        (data['date'] == report_test_utils.PRETEST_START)
        & (data['location'] != _USER_GEO)
    ]
    self.assertAlmostEqual(
        totals['spend'].iloc[0], 3.0 * first_day['spend_cell_1'].sum()
    )

  def test_pretest_totals_without_spend(self):
    data = cast(pd.DataFrame, self.design.data).drop(columns=['spend'])
    totals = report_data.pretest_totals(
        self.design, _quality(self.design, data), data
    )
    self.assertEqual(list(totals.columns), ['date', 'conversions', 'marked'])

  def test_weekly_geo_conversions_sums_calendar_weeks_of_daily_data(self):
    conversions = report_data.weekly_geo_conversions(self.design, self.quality)

    # 90 days from Wednesday Jan 1 to Monday Mar 30 cover 12 full Mon-Sun weeks
    # from Jan 6 to Mar 23; the partial 5-day head and 1-day tail are dropped.
    self.assertLen(conversions.columns, 12)
    self.assertEqual(conversions.columns[0], pd.Timestamp('2020-01-06'))
    self.assertEqual(conversions.columns[-1], pd.Timestamp('2020-03-23'))
    self.assertNotIn(_USER_GEO, conversions.index)
    self.assertEqual(
        conversions.loc[_GAP, report_test_utils.GAP_WEEK_START], 0.0
    )
    data = cast(pd.DataFrame, self.design.data)
    geo = data[data['location'] == '200501']
    first_full = geo['date'].between('2020-01-06', '2020-01-12')
    self.assertAlmostEqual(
        conversions.loc['200501', pd.Timestamp('2020-01-06')],
        geo.loc[first_full, 'conversions'].sum(),
    )
    # The week of the excluded spike date keeps the spike.
    spike_week = geo['date'].between('2020-02-03', '2020-02-09')
    self.assertAlmostEqual(
        conversions.loc['200501', pd.Timestamp('2020-02-03')],
        geo.loc[spike_week, 'conversions'].sum(),
    )
    # Interior weeks with a missing date stay in (only boundary partials drop).
    interior_gap = data[data['date'] != pd.Timestamp('2020-01-15')]
    gap_conversions = report_data.weekly_geo_conversions(
        self.design, _quality(self.design, interior_gap), interior_gap
    )
    self.assertIn(pd.Timestamp('2020-01-13'), gap_conversions.columns)

  def test_weekly_geo_conversions_keeps_weekly_data(self):
    weekly_design = report_test_utils.make_design(
        ['1', '2'],
        {'cell_1': ['1']},
        time_granularity=api.TimeGranularity.WEEKLY,
    )
    self.assertTrue(report_data.is_weekly_design(weekly_design))
    self.assertFalse(report_data.is_weekly_design(self.design))
    # Wednesdays, which daily data would move to the Monday of their week.
    # Omit ('1', 2020-01-15) to verify missing geo-weeks zero-fill.
    data = pd.DataFrame({
        'date': pd.to_datetime(['2020-01-08', '2020-01-08', '2020-01-15']),
        'location': ['1', '2', '2'],
        'conversions': [5.0, 3.0, 4.0],
    })
    conversions = report_data.weekly_geo_conversions(
        weekly_design, _quality(weekly_design, data), data
    )

    self.assertEqual(
        list(conversions.columns),
        list(pd.to_datetime(['2020-01-08', '2020-01-15'])),
    )
    self.assertEqual(conversions.loc['1'].tolist(), [5.0, 0.0])

  def test_marked_weeks(self):
    # Daily data: the Mondays of the spike date (Wed Feb 5) that the checks
    # flagged and of the date (Thu Feb 20) that the user excluded.
    self.assertEqual(
        report_data.marked_weeks(self.design, self.quality),
        {pd.Timestamp('2020-02-03'), pd.Timestamp('2020-02-17')},
    )
    # Weekly data: the dates themselves, as `weekly_geo_conversions` labels
    # its weeks.
    weekly_design = report_test_utils.make_design(
        ['1', '2'],
        {'cell_1': ['1']},
        time_granularity=api.TimeGranularity.WEEKLY,
    )
    quality = dataclasses.replace(
        self.quality,
        flagged_dates=(pd.Timestamp('2020-01-15'),),
        user_excluded_dates=(),
    )
    self.assertEqual(
        report_data.marked_weeks(weekly_design, quality),
        {pd.Timestamp('2020-01-15')},
    )
    self.assertEqual(
        report_data.marked_weeks(
            weekly_design,
            dataclasses.replace(quality, flagged_dates=()),
        ),
        frozenset(),
    )

  def test_geo_week_anomalies_without_deviation_score_zero(self):
    shares = (0.1, 0.2, 0.3, 0.4)
    conversions = pd.DataFrame(
        [[size * share for share in shares] for size in (100.0, 50.0, 0.0)],
        index=['a', 'b', 'c'],
        columns=pd.date_range('2020-01-06', periods=4, freq='7D'),
    )
    anomalies = report_data.geo_week_anomalies(conversions)

    self.assertEqual(
        list(anomalies.columns),
        ['location', 'week', 'conversions', 'expected', 'z', 'marked'],
    )
    self.assertLen(anomalies, 12)
    np.testing.assert_allclose(
        anomalies['expected'], anomalies['conversions'], atol=1e-9
    )
    np.testing.assert_array_equal(anomalies['z'], 0.0)

  def test_geo_week_anomalies_score_zero_when_the_mad_is_zero(self):
    # Four of the five weeks of each geo have the same residual, so the MADs
    # are 0 and the last week scores 0 although it deviates.
    conversions = pd.DataFrame(
        [[10.0, 10.0, 10.0, 10.0, 100.0], [10.0] * 5],
        index=['a', 'b'],
        columns=pd.date_range('2020-01-06', periods=5, freq='7D'),
    )
    anomalies = report_data.geo_week_anomalies(conversions)

    last_week = anomalies.iloc[4]
    self.assertGreater(last_week['conversions'], last_week['expected'] + 10)
    np.testing.assert_array_equal(anomalies['z'], 0.0)

  def test_geo_week_anomalies_use_median_ratio_baseline(self):
    # Geos 'a' and 'b' share exact week factors [0.4, 0.8, 1.2, 1.6], so geo
    # 'c' gets level median([30, 22.5, 25, 50]) = 27.5 and expected
    # [11, 22, 33, 44], residuals [1, -4, -3, 36] (median -1, MAD 2.5).
    conversions = pd.DataFrame(
        [
            [10.0, 20.0, 30.0, 40.0],
            [20.0, 40.0, 60.0, 80.0],
            [12.0, 18.0, 30.0, 80.0],
        ],
        index=['a', 'b', 'c'],
        columns=pd.date_range('2020-01-06', periods=4, freq='7D'),
    )
    anomalies = report_data.geo_week_anomalies(conversions)

    c_rows = anomalies[anomalies['location'] == 'c']
    np.testing.assert_allclose(c_rows['expected'], [11.0, 22.0, 33.0, 44.0])
    np.testing.assert_allclose(
        c_rows['z'], np.array([2.0, -3.0, -2.0, 37.0]) / (1.4826 * 2.5)
    )
    # Healthy geos 'a' and 'b' remain exact with z = 0.
    healthy = anomalies[anomalies['location'] != 'c']
    np.testing.assert_array_equal(healthy['z'], 0.0)
    np.testing.assert_array_equal(anomalies['marked'], False)

  def test_geo_week_anomalies_leave_marked_weeks_unscored(self):
    # 11 geos cycling through 98..102 over 10 weeks, with a 4x spike in week 3
    # in every geo, as on an outlier date. Its residuals grow 4x and would
    # reach |z| > 6.
    values = np.array(
        [[100.0 + (i + w) % 5 - 2 for w in range(10)] for i in range(11)]
    )
    values[:, 3] *= 4.0
    weeks = pd.date_range('2020-01-06', periods=10, freq='7D')
    conversions = pd.DataFrame(
        values, index=[f'g{i}' for i in range(11)], columns=weeks
    )
    unmarked = report_data.geo_week_anomalies(conversions)
    anomalies = report_data.geo_week_anomalies(conversions, {weeks[3]})

    by_cell = anomalies.set_index(['location', 'week'])
    spike = by_cell.xs(weeks[3], level='week')
    # The spike week keeps its expectations but scores 0.
    np.testing.assert_allclose(
        spike['expected'], spike['conversions'], rtol=0.03
    )
    np.testing.assert_array_equal(spike['z'], 0.0)
    np.testing.assert_array_equal(spike['marked'], True)
    self.assertFalse(by_cell.drop(index=weeks[3], level='week')['marked'].any())
    self.assertGreater(unmarked['z'].abs().max(), 6.0)
    self.assertLessEqual(anomalies['z'].abs().max(), report_data.STRONG_Z)
    self.assertEqual(report_data.unusual_week_geos(anomalies), ())
    # Every week marked: the expectations stay, and nothing is scored.
    all_marked = report_data.geo_week_anomalies(conversions, weeks)
    np.testing.assert_allclose(all_marked['expected'], unmarked['expected'])
    np.testing.assert_array_equal(all_marked['z'], 0.0)

  def test_geo_week_anomalies_do_not_flag_a_shared_dip(self):
    # A week at a quarter of the usual level in every geo, with the same
    # additive noise, as in a holiday or a partial tracking outage. The week
    # factor absorbs the dip, so the week's residuals stay as small as usual.
    values = np.array(
        [[100.0 + (i + w) % 5 - 2 for w in range(10)] for i in range(11)]
    )
    values[:, 3] -= 75.0
    conversions = pd.DataFrame(
        values,
        index=[f'g{i}' for i in range(11)],
        columns=pd.date_range('2020-01-06', periods=10, freq='7D'),
    )
    anomalies = report_data.geo_week_anomalies(conversions)

    self.assertLessEqual(anomalies['z'].abs().max(), report_data.STRONG_Z)
    self.assertEqual(report_data.unusual_week_geos(anomalies), ())

  @parameterized.named_parameters(
      dict(testcase_name='spike', factor=3.0, expected_sign=1.0),
      dict(testcase_name='drop', factor=0.0, expected_sign=-1.0),
  )
  def test_geo_week_anomalies_flag_spike_and_drop_without_shifting_others(
      self, factor, expected_sign
  ):
    # 11 geos cycling through 98..102 over 10 weeks (2 full cycles).
    values = np.array(
        [[100.0 + (i + w) % 5 - 2 for w in range(10)] for i in range(11)]
    )
    values[0, 3] *= factor
    conversions = pd.DataFrame(
        values,
        index=[f'g{i}' for i in range(11)],
        columns=pd.date_range('2020-01-06', periods=10, freq='7D'),
    )
    anomalies = report_data.geo_week_anomalies(conversions)
    by_cell = anomalies.set_index(['location', 'week'])['z']

    event_week = conversions.columns[3]
    # Unclipped z reflects full severity (> 10 in magnitude).
    self.assertGreater(expected_sign * by_cell[('g0', event_week)], 10.0)
    self.assertLessEqual(
        by_cell['g0'].drop(index=event_week).abs().max(),
        report_data.STRONG_Z,
    )
    # Healthy geos stay well within STRONG_Z despite the single-geo event.
    healthy = by_cell.drop(index='g0', level='location')
    self.assertLessEqual(healthy.abs().max(), report_data.STRONG_Z)
    self.assertEqual(report_data.unusual_week_geos(anomalies), ('g0',))

  def test_zero_week_and_heatmap_geos(self):
    weeks = pd.date_range('2020-01-06', periods=4, freq='7D')
    conversions = pd.DataFrame(
        {
            'big': [90.0, 95.0, 100.0, 105.0],
            'mid': [40.0, 42.0, 44.0, 46.0],
            'border': [30.0, 31.0, 32.0, 33.0],
            'spike_a': [25.0, 26.0, 27.0, 28.0],
            'spike_b': [15.0, 16.0, 17.0, 18.0],
            'spike_two': [12.0, 13.0, 14.0, 15.0],
            'gap': [20.0, 0.0, 22.0, 24.0],
            'empty': [0.0] * 4,
        },
        index=weeks,
    ).T
    anomalies = report_data.geo_week_anomalies(conversions).assign(z=0.0)
    # Set explicit z-scores: |z| == 3.0 on 'border' is NOT unusual, 'spike_two'
    # has 2 unusual weeks, and 'spike_a' / 'spike_b' tie at 1 unusual week.
    anomalies.loc[
        (anomalies['location'] == 'border') & (anomalies['week'] == weeks[0]),
        'z',
    ] = 3.0
    anomalies.loc[
        (anomalies['location'] == 'spike_two')
        & (anomalies['week'].isin([weeks[0], weeks[1]])),
        'z',
    ] = 4.5
    anomalies.loc[
        (anomalies['location'] == 'spike_a') & (anomalies['week'] == weeks[2]),
        'z',
    ] = -4.0
    anomalies.loc[
        (anomalies['location'] == 'spike_b') & (anomalies['week'] == weeks[2]),
        'z',
    ] = 3.2

    self.assertEqual(report_data.zero_week_geos(conversions), ('empty', 'gap'))
    self.assertEqual(
        report_data.unusual_week_geos(anomalies),
        ('spike_two', 'spike_a', 'spike_b'),
    )
    # Active problem geos ('gap', 'spike_*') sort ahead of all-zero 'empty',
    # with 'border' (|z| == 3.0) treated as a healthy geo.
    self.assertEqual(
        report_data.heatmap_geos(anomalies),
        ('big', 'mid', 'border', 'gap', 'spike_two', 'spike_a', 'spike_b',
         'empty'),
    )
    # Problem geos get at most half of the rows while others are left, and
    # active problem geos aren't crowded out by 'empty'.
    self.assertEqual(
        report_data.heatmap_geos(anomalies, max_geos=4),
        ('big', 'mid', 'gap', 'spike_two'),
    )
    self.assertEqual(
        report_data.heatmap_geos(anomalies, max_geos=2), ('big', 'gap')
    )
    self.assertEqual(report_data.heatmap_geos(anomalies, max_geos=0), ())
    with self.assertRaisesRegex(ValueError, 'max_geos'):
      report_data.heatmap_geos(anomalies, max_geos=-1)

  def test_heatmap_geos_give_problem_geos_the_rows_others_leave(self):
    weeks = pd.date_range('2020-01-06', periods=4, freq='7D')
    conversions = pd.DataFrame(
        {
            'ok': [50.0, 52.0, 54.0, 56.0],
            'gap_a': [30.0, 0.0, 31.0, 32.0],
            'gap_b': [20.0, 21.0, 0.0, 22.0],
            'empty': [0.0] * 4,
        },
        index=weeks,
    ).T
    anomalies = report_data.geo_week_anomalies(conversions).assign(z=0.0)

    # Only one other geo is left, so the problem geos get 3 of the 4 rows,
    # with active gap geos ahead of all-zero 'empty'.
    self.assertEqual(
        report_data.heatmap_geos(anomalies, max_geos=4),
        ('ok', 'gap_a', 'gap_b', 'empty'),
    )

  @parameterized.named_parameters(
      ('empty', 0, 0.0), ('all_zero', 2, 0.0), ('mostly_zero', 2, 5.0)
  )
  def test_geo_week_helpers_without_active_medians(self, n_geos, last_value):
    geos = [f'g{i}' for i in range(n_geos)]
    conversions = pd.DataFrame(
        0.0,
        index=geos,
        columns=pd.date_range('2020-01-06', periods=4, freq='7D'),
    )
    if n_geos and last_value:
      conversions.iloc[:, -1] = last_value
    anomalies = report_data.geo_week_anomalies(conversions)

    self.assertLen(anomalies, 4 * n_geos)
    np.testing.assert_array_equal(anomalies['z'], 0.0)
    self.assertEqual(report_data.zero_week_geos(conversions), tuple(geos))
    self.assertEqual(report_data.unusual_week_geos(anomalies), ())
    self.assertEqual(report_data.heatmap_geos(anomalies), tuple(geos))

  def test_geo_quality_frame_strata_follow_assigned_geo_order(self):
    frame = report_data.geo_quality_frame(self.design, self.quality).set_index(
        'location'
    )
    kept = sorted(set(self.quality.geos) - {_FLAGGED, _USER_GEO})
    self.assertEqual(
        [frame.loc[geo, 'stratum'] for geo in kept[:5]], [1, 2, 3, 4, 1]
    )
    self.assertIsNone(frame.loc[_FLAGGED, 'stratum'])
    self.assertIsNone(frame.loc[_USER_GEO, 'stratum'])

    # Strata come from assigned geos, so data overrides still populate them
    # when design.data is None.
    no_data = dataclasses.replace(self.design, data=None)
    override_frame = report_data.geo_quality_frame(
        no_data, self.quality, data=self.design.data
    ).set_index('location')
    self.assertEqual(
        override_frame['stratum'].tolist(), frame['stratum'].tolist()
    )

    # A geo whose rows all fall on excluded dates is unassigned and leaves the
    # other geos' strata in place.
    with_extra = _with_geo_on_excluded_date(self.design)
    extra_frame = report_data.geo_quality_frame(
        with_extra, _quality(with_extra)
    ).set_index('location')
    self.assertIsNone(extra_frame.loc[_EXCLUDED_DATE_GEO, 'stratum'])
    self.assertEqual(
        [extra_frame.loc[geo, 'stratum'] for geo in kept[:5]], [1, 2, 3, 4, 1]
    )

    mismatched = dataclasses.replace(
        self.design, control_geos={*self.design.control_geos, _FLAGGED}
    )
    self.assertTrue(
        report_data.geo_quality_frame(mismatched, self.quality)['stratum']
        .isna()
        .all()
    )
    unstratified = dataclasses.replace(self.design, geo_stratum_labels=None)
    self.assertTrue(
        report_data.geo_quality_frame(unstratified, self.quality)['stratum']
        .isna()
        .all()
    )

  def test_geo_quality_frame(self):
    frame = report_data.geo_quality_frame(self.design, self.quality).set_index(
        'location'
    )

    self.assertEqual(
        list(frame.columns), ['status', 'mean_conversions', 'cv', 'stratum']
    )
    self.assertEqual(
        frame.loc[_USER_GEO, 'status'], report_data.GeoStatus.USER_EXCLUDED
    )
    self.assertEqual(frame.loc[_EMPTY, 'mean_conversions'], 0.0)
    self.assertTrue(math.isnan(frame.loc[_EMPTY, 'cv']))
    self.assertIsNone(frame.loc[_FLAGGED, 'stratum'])
    self.assertEqual(frame.loc['200501', 'stratum'], 1)

    data = cast(pd.DataFrame, self.design.data)
    kept_series = data.loc[
        (data['location'] == '200501')
        & ~data['date'].isin(list(self.design.excluded_dates)),
        'conversions',
    ]
    self.assertAlmostEqual(
        frame.loc['200501', 'mean_conversions'], kept_series.mean()
    )
    self.assertAlmostEqual(
        frame.loc['200501', 'cv'], kept_series.std() / kept_series.mean()
    )

  def test_geo_quality_frame_exact_statistics(self):
    # Date 3 is excluded with a large spike; geo 'b' misses date 2 (zero-fill).
    dates = pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-03'])
    data = pd.DataFrame({
        'date': [dates[0], dates[1], dates[2], dates[0], dates[2]],
        'location': ['a', 'a', 'a', 'b', 'b'],
        'conversions': [10.0, 30.0, 1_000.0, 10.0, 1_000.0],
    })
    design = dataclasses.replace(
        report_test_utils.make_design(['a', 'b'], {'cell_1': ['a']}, data=data),
        excluded_dates={dates[2]},
    )
    frame = report_data.geo_quality_frame(design, _quality(design)).set_index(
        'location'
    )

    self.assertAlmostEqual(frame.loc['a', 'mean_conversions'], 20.0)
    self.assertAlmostEqual(frame.loc['a', 'cv'], math.sqrt(200.0) / 20.0)
    self.assertAlmostEqual(frame.loc['b', 'mean_conversions'], 5.0)
    self.assertAlmostEqual(frame.loc['b', 'cv'], math.sqrt(50.0) / 5.0)

    # A single kept date has a defined mean but NaN CV.
    one_date = dataclasses.replace(design, excluded_dates={dates[1], dates[2]})
    single_frame = report_data.geo_quality_frame(
        one_date, _quality(one_date)
    ).set_index('location')
    self.assertAlmostEqual(single_frame.loc['a', 'mean_conversions'], 10.0)
    self.assertTrue(math.isnan(single_frame.loc['a', 'cv']))

  def test_geo_quality_frame_without_rows_on_kept_dates(self):
    design = _with_geo_on_excluded_date(self.design)
    frame = report_data.geo_quality_frame(design, _quality(design)).set_index(
        'location'
    )
    self.assertEqual(frame.loc[_EXCLUDED_DATE_GEO, 'mean_conversions'], 0.0)
    self.assertEqual(
        frame.loc[_EXCLUDED_DATE_GEO, 'status'],
        report_data.GeoStatus.NO_CONVERSIONS,
    )

    data = cast(pd.DataFrame, design.data)
    all_excluded = dataclasses.replace(
        design, excluded_dates=set(pd.to_datetime(data['date'].unique()))
    )
    frame = report_data.geo_quality_frame(all_excluded, _quality(all_excluded))
    self.assertEqual(
        frame['mean_conversions'].tolist(), [0.0] * len(frame)
    )


class DesignScheduleAndChanceTest(parameterized.TestCase):

  def test_design_schedule_with_ramp_and_cooldown(self):
    schedule = report_data.design_schedule(
        '2020-04-01',
        datetime.timedelta(days=30),
        ramp_days=5,
        cooldown_days=7,
    )
    self.assertEqual(schedule.start, datetime.date(2020, 4, 1))
    self.assertEqual(schedule.ramp_end, datetime.date(2020, 4, 5))
    self.assertEqual(schedule.main_test_start, datetime.date(2020, 4, 6))
    self.assertEqual(schedule.test_end, datetime.date(2020, 4, 30))
    self.assertEqual(schedule.cooldown_start, datetime.date(2020, 5, 1))
    self.assertEqual(schedule.cooldown_end, datetime.date(2020, 5, 7))
    self.assertEqual(schedule.schedule_end, datetime.date(2020, 5, 7))

  def test_design_schedule_without_ramp_or_cooldown(self):
    schedule = report_data.design_schedule(
        datetime.date(2020, 4, 1), datetime.timedelta(days=14)
    )
    self.assertIsNone(schedule.ramp_end)
    self.assertEqual(schedule.main_test_start, datetime.date(2020, 4, 1))
    self.assertIsNone(schedule.cooldown_start)
    self.assertIsNone(schedule.cooldown_end)
    self.assertEqual(schedule.schedule_end, datetime.date(2020, 4, 14))

  @parameterized.named_parameters(
      ('zero_duration', '2020-04-01', 0, 0, 0),
      ('negative_ramp', '2020-04-01', 30, -1, 0),
      ('negative_cooldown', '2020-04-01', 30, 0, -1),
      ('ramp_exceeds_duration', '2020-04-01', 10, 11, 0),
      ('bad_date', 'not-a-date', 30, 0, 0),
      ('nat_date', pd.NaT, 30, 0, 0),
  )
  def test_design_schedule_invalid(
      self, test_start, days, ramp_days, cooldown_days
  ):
    with self.assertRaises(ValueError):
      report_data.design_schedule(
          test_start,
          datetime.timedelta(days=days),
          ramp_days=ramp_days,
          cooldown_days=cooldown_days,
      )

  def test_conclusive_chance(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, target_budget=12_000.0
    )
    _, design = report_test_utils.first_design(design_set)
    planned_goals = report_data.DesignGoals(target_cpic=1.0)
    planned_summary = report_data.design_summaries(design_set, planned_goals)[0]
    self.assertAlmostEqual(
        cast(
            float,
            report_data.conclusive_chance(
                planned_summary, design, planned_goals
            ),
        ),
        0.8,
        places=4,
    )
    budget_goals = report_data.DesignGoals(
        target_budget=12_000.0, target_cpic=1.0
    )
    budget_summary = report_data.design_summaries(design_set, budget_goals)[0]
    two_sided = cast(
        float,
        report_data.conclusive_chance(budget_summary, design, budget_goals),
    )
    self.assertAlmostEqual(two_sided, 0.981459, places=5)
    one_sided_design = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, design.design_config),
            test_type=api.TestType.ONE_SIDED,
        ),
    )
    one_sided = cast(
        float,
        report_data.conclusive_chance(
            budget_summary, one_sided_design, budget_goals
        ),
    )
    self.assertAlmostEqual(one_sided, 0.971493, places=5)
    self.assertIsNone(
        report_data.conclusive_chance(
            budget_summary, design, report_data.DesignGoals()
        )
    )

  @parameterized.named_parameters(
      ('invalid_alpha', 1.0, 0.8, 8_000.0),
      ('invalid_power', 0.1, 0.0, 8_000.0),
      ('non_finite_mde', 0.1, 0.8, float('nan')),
  )
  def test_conclusive_chance_returns_none_for_invalid_inputs(
      self, alpha, power, mde_abs
  ):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    design_set = report_test_utils.with_metric(
        design_set, 'cell_1', 'mde_abs', mde_abs
    )
    _, design = report_test_utils.first_design(design_set)
    config = dataclasses.replace(
        cast(api.DesignConfig, design.design_config), alpha=alpha, power=power
    )
    design = dataclasses.replace(design, design_config=config)
    goals = report_data.DesignGoals(target_cpic=1.0)
    summary = report_data.design_summaries(design_set, goals)[0]
    self.assertIsNone(report_data.conclusive_chance(summary, design, goals))

  def test_multicell_chance_takes_minimum_across_cells(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[_GO_DARK, _HEAVY_UP],
        target_budget=None,
    )
    # Give cell_1 larger mde_abs than cell_2 so cell_1 has lower power.
    design_set = report_test_utils.with_metric(
        design_set, 'cell_1', 'mde_abs', 10_000.0
    )
    design_set = report_test_utils.with_metric(
        design_set, 'cell_2', 'mde_abs', 5_000.0
    )
    _, design = report_test_utils.first_design(design_set)
    goals = report_data.DesignGoals(target_cpic=1.0)
    summary = report_data.design_summaries(design_set, goals)[0]
    cell_1_only = dataclasses.replace(
        summary, cells={'cell_1': summary.cells['cell_1']}
    )
    cell_2_only = dataclasses.replace(
        summary, cells={'cell_2': summary.cells['cell_2']}
    )
    min_chance = min(
        cast(float, report_data.conclusive_chance(cell_1_only, design, goals)),
        cast(float, report_data.conclusive_chance(cell_2_only, design, goals)),
    )
    self.assertAlmostEqual(
        cast(float, report_data.conclusive_chance(summary, design, goals)),
        min_chance,
    )

    # Unequal holdback cell budgets apply per cell rather than equal pooling.
    holdback_set = report_test_utils.make_design_set(
        n_candidates=1,
        cells=2,
        budgets={'cell_1': 12_000.0, 'cell_2': 4_000.0},
    )
    _, holdback_design = report_test_utils.first_design(holdback_set)
    holdback_goals = report_data.default_goals(
        holdback_design, report_data.DesignGoals()
    )
    holdback_summary = report_data.design_summaries(
        holdback_set, holdback_goals
    )[0]
    self.assertLess(
        cast(
            float,
            report_data.conclusive_chance(
                holdback_summary, holdback_design, holdback_goals
            ),
        ),
        0.5,
    )
    # Mismatched holdback cells fall back to pooled target_budget.
    single_holdback = dataclasses.replace(
        holdback_summary, cells={'cell_1': holdback_summary.cells['cell_1']}
    )
    self.assertAlmostEqual(
        cast(
            float,
            report_data.conclusive_chance(
                single_holdback, holdback_design, holdback_goals
            ),
        ),
        cast(
            float,
            report_data.conclusive_chance(
                single_holdback,
                holdback_design,
                report_data.DesignGoals(
                    target_budget=16_000.0, target_cpic=1.0
                ),
            ),
        ),
    )

    # Defaulted goals use each holdback cell's iCPA; explicit target_cpic
    # overrides all cells uniformly.
    cpic_set = report_test_utils.make_design_set(
        n_candidates=1,
        cells=2,
        budgets={'cell_1': 12_000.0, 'cell_2': 12_000.0},
        cpics={'cell_1': 1.0, 'cell_2': 3.0},
    )
    for cell in ('cell_1', 'cell_2'):
      cpic_set = report_test_utils.with_metric(cpic_set, cell, 'mde_abs', 8_000)
    _, cpic_design = report_test_utils.first_design(cpic_set)
    cpic_goals = report_data.default_goals(
        cpic_design, report_data.DesignGoals()
    )
    cpic_summary = report_data.design_summaries(cpic_set, cpic_goals)[0]
    self.assertAlmostEqual(
        cast(
            float,
            report_data.conclusive_chance(
                cpic_summary, cpic_design, cpic_goals
            ),
        ),
        0.343983,
        places=5,
    )
    explicit_goals = dataclasses.replace(
        cpic_goals, target_cpic=1.0, cpic_from_design=False
    )
    self.assertAlmostEqual(
        cast(
            float,
            report_data.conclusive_chance(
                cpic_summary, cpic_design, explicit_goals
            ),
        ),
        0.981459,
        places=5,
    )

  def test_national_budget_scope(self):
    geos = ['501', '803', '602']
    day = pd.Timestamp('2020-01-01')

    def conv_data(weights: tuple[float, ...]) -> pd.DataFrame:
      return pd.DataFrame(
          {'date': day, 'location': geos, 'conversions': list(weights)}
      )

    data = conv_data((30.0, 35.0, 35.0))
    design = report_test_utils.make_design(
        geos, {'cell_1': ['501']}, budget=8_000.0, data=data
    )
    design_set = api.DesignSet(
        designs={'cand0': design},
        design_metrics=pd.DataFrame([{
            'design_id': 'cand0',
            'cell': 'cell_1',
            'mde': 0.02,
            'mde_abs': 8_000.0,
        }]),
    )
    goals = report_data.default_goals(design, report_data.DesignGoals())
    summary = report_data.design_summaries(design_set, goals)[0]
    scope = cast(
        report_data.NationalBudgetScope,
        report_data.national_budget_scope(summary, design, goals),
    )
    self.assertAlmostEqual(scope.treatment_share, 0.3)
    self.assertAlmostEqual(scope.treatment_spend, 3_600.0)
    self.assertAlmostEqual(scope.chance, 0.299465, places=5)
    # Explicit pooled goal (cell_budgets=None) also scales by treatment_share.
    pooled_scope = cast(
        report_data.NationalBudgetScope,
        report_data.national_budget_scope(
            summary,
            design,
            report_data.DesignGoals(target_budget=12_000.0, target_cpic=1.0),
        ),
    )
    self.assertAlmostEqual(pooled_scope.chance, 0.299465, places=5)

    # Mixed holdback + underpowered go-dark scores only the holdback cell.
    mixed_design = report_test_utils.make_design(
        geos,
        {'cell_1': ['501'], 'cell_2': ['803']},
        experiment_types={'cell_1': _HOLDBACK, 'cell_2': _GO_DARK},
        budget=8_000.0,
        data=data,
    )
    mixed_set = api.DesignSet(
        designs={'cand0': mixed_design},
        design_metrics=pd.DataFrame([
            {
                'design_id': 'cand0',
                'cell': 'cell_1',
                'mde': 0.02,
                'mde_abs': 8_000.0,
            },
            {
                'design_id': 'cand0',
                'cell': 'cell_2',
                'mde': 0.02,
                'mde_abs': 30_000.0,
            },
        ]),
    )
    mixed_goals = report_data.default_goals(
        mixed_design, report_data.DesignGoals()
    )
    mixed_summary = report_data.design_summaries(mixed_set, mixed_goals)[0]
    mixed_scope = cast(
        report_data.NationalBudgetScope,
        report_data.national_budget_scope(
            mixed_summary, mixed_design, mixed_goals
        ),
    )
    self.assertAlmostEqual(mixed_scope.treatment_share, 0.3)
    self.assertAlmostEqual(mixed_scope.treatment_spend, 3_600.0)
    self.assertAlmostEqual(mixed_scope.chance, 0.299465, places=5)

    # Two-cell holdback scales each cell by its own share (per-cell and pooled).
    two_cell_design = report_test_utils.make_design(
        geos,
        {'cell_1': ['501'], 'cell_2': ['803']},
        experiment_types={'cell_1': _HOLDBACK, 'cell_2': _HOLDBACK},
        budget=8_000.0,
        target_budget=8_000.0 / 0.30,
        data=conv_data((15.0, 15.0, 70.0)),
    )
    two_cell_set = api.DesignSet(
        designs={'cand0': two_cell_design},
        design_metrics=pd.DataFrame([
            {'design_id': 'cand0', 'cell': c, 'mde': 0.02, 'mde_abs': 8_000.0}
            for c in ('cell_1', 'cell_2')
        ]),
    )
    two_cell_goals = report_data.default_goals(
        two_cell_design, report_data.DesignGoals()
    )
    two_cell_summary = report_data.design_summaries(
        two_cell_set, two_cell_goals
    )[0]
    two_cell_scope = cast(
        report_data.NationalBudgetScope,
        report_data.national_budget_scope(
            two_cell_summary, two_cell_design, two_cell_goals
        ),
    )
    self.assertAlmostEqual(two_cell_scope.treatment_share, 0.3)
    self.assertAlmostEqual(two_cell_scope.treatment_spend, 8_000.0)
    self.assertAlmostEqual(two_cell_scope.chance, 0.343983, places=5)

    unequal_scope = cast(
        report_data.NationalBudgetScope,
        report_data.national_budget_scope(
            two_cell_summary,
            two_cell_design,
            report_data.DesignGoals(target_budget=40_000.0, target_cpic=1.0),
            data=conv_data((10.0, 20.0, 70.0)),
        ),
    )
    self.assertAlmostEqual(unequal_scope.treatment_share, 0.3)
    self.assertAlmostEqual(unequal_scope.treatment_spend, 12_000.0)
    self.assertAlmostEqual(unequal_scope.chance, 0.343983, places=5)

    # Zero-share cell or underflowing scaled budget returns None.
    self.assertIsNone(
        report_data.national_budget_scope(
            two_cell_summary,
            two_cell_design,
            two_cell_goals,
            data=conv_data((30.0, 0.0, 70.0)),
        )
    )
    self.assertIsNone(
        report_data.national_budget_scope(
            two_cell_summary,
            two_cell_design,
            report_data.DesignGoals(target_budget=1e-323, target_cpic=1.0),
        )
    )

    # Go-dark has no holdback cell, so national scope check does not apply.
    go_dark_set = report_test_utils.make_design_set(
        n_candidates=1, types=[_GO_DARK], target_budget=None
    )
    _, go_dark_design = report_test_utils.first_design(go_dark_set)
    go_dark_summary = report_data.design_summaries(go_dark_set, goals)[0]
    self.assertIsNone(
        report_data.national_budget_scope(
            go_dark_summary, go_dark_design, goals
        )
    )

  def test_windows_and_candidate_diagnostics(self):
    design_set = report_test_utils.make_design_set(n_candidates=1, cells=2)
    design_set = report_test_utils.with_metric(design_set, 'cell_1', 'r2', 0.91)
    design_set = report_test_utils.with_metric(design_set, 'cell_2', 'r2', 0.84)
    design_id, design = report_test_utils.first_design(design_set)
    design = dataclasses.replace(
        design,
        designs={
            cell: dataclasses.replace(design.designs[cell], p_value=p)
            for cell, p in (('cell_1', 0.62), ('cell_2', 0.31))
        },
    )
    design_set.designs[design_id] = design
    self.assertEqual(
        report_data.pretest_window(design),
        (datetime.date(2020, 1, 1), datetime.date(2020, 3, 30)),
    )
    excluded = dataclasses.replace(
        design, excluded_dates={pd.Timestamp('2020-03-30')}
    )
    self.assertEqual(
        report_data.aa_window(excluded),
        (datetime.date(2020, 2, 29), datetime.date(2020, 3, 29)),
    )
    dirty_dates = pd.DataFrame({
        api.DATE: (
            list(pd.date_range('2020-01-01', periods=31).astype(str))
            + ['not-a-date']
        )
    })
    self.assertEqual(
        report_data.aa_window(
            dataclasses.replace(
                design, excluded_dates={pd.Timestamp('2020-01-31')}
            ),
            data=dirty_dates,
        ),
        (datetime.date(2020, 1, 1), datetime.date(2020, 1, 30)),
    )
    short_data = pd.DataFrame(
        {api.DATE: pd.date_range('2020-01-01', periods=29)}
    )
    self.assertIsNone(report_data.aa_window(design, data=short_data))
    exact_data = pd.DataFrame(
        {api.DATE: pd.date_range('2020-01-01', periods=30)}
    )
    self.assertEqual(
        report_data.aa_window(design, data=exact_data),
        (datetime.date(2020, 1, 1), datetime.date(2020, 1, 30)),
    )
    weekly_data = pd.DataFrame(
        {api.DATE: pd.date_range('2020-01-06', periods=6, freq='7D')}
    )
    cfg = cast(api.DesignConfig, design.design_config)
    weekly = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cfg,
            time_granularity=api.TimeGranularity.WEEKLY,
            experiment_duration=datetime.timedelta(days=28),
        ),
    )
    self.assertEqual(
        report_data.aa_window(weekly, data=weekly_data),
        (datetime.date(2020, 1, 20), datetime.date(2020, 2, 10)),
    )
    bad_weekly = dataclasses.replace(
        weekly,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, weekly.design_config),
            experiment_duration=datetime.timedelta(days=30),
        ),
    )
    self.assertIsNone(report_data.aa_window(bad_weekly, data=weekly_data))
    self.assertAlmostEqual(
        cast(float, report_data.candidate_r2(design_set, design_id)), 0.84
    )
    self.assertAlmostEqual(
        cast(float, report_data.candidate_aa_p_value(design_set, design_id)),
        0.31,
    )
    nan_r2 = report_test_utils.with_metric(
        design_set, 'cell_2', 'r2', float('nan')
    )
    self.assertTrue(
        math.isnan(cast(float, report_data.candidate_r2(nan_r2, design_id)))
    )
    nan_cell_2 = dataclasses.replace(
        design.designs['cell_2'], p_value=float('nan')
    )
    nan_aa = dataclasses.replace(
        design_set,
        designs={
            design_id: dataclasses.replace(
                design, designs={**design.designs, 'cell_2': nan_cell_2}
            )
        },
    )
    self.assertTrue(
        math.isnan(
            cast(float, report_data.candidate_aa_p_value(nan_aa, design_id))
        )
    )
    metrics_only = report_test_utils.with_metric(
        dataclasses.replace(design_set, designs={}),
        'cell_1',
        'p_value (AA)',
        0.42,
    )
    metrics_only = report_test_utils.with_metric(
        metrics_only, 'cell_2', 'p_value (AA)', 0.61
    )
    self.assertAlmostEqual(
        cast(float, report_data.candidate_aa_p_value(metrics_only, design_id)),
        0.42,
    )
    no_r2_set = report_test_utils.make_design_set(n_candidates=1)
    no_r2_id, _ = report_test_utils.first_design(no_r2_set)
    self.assertIsNone(report_data.candidate_r2(no_r2_set, no_r2_id))

  def test_market_bau_spend_sums_all_geos_across_cells(self):
    single_set = report_test_utils.make_design_set(n_candidates=1)
    _, single_design = report_test_utils.first_design(single_set)
    single_df = cast(pd.DataFrame, single_design.data).assign(spend=100.0)
    single_design = dataclasses.replace(single_design, data=single_df)
    market_single = cast(float, report_data.market_bau_spend(single_design))
    treatment_single = cast(
        float, report_data.treatment_bau_spend(single_design)
    )
    self.assertGreater(market_single, treatment_single)
    # 12 geos * 30 days * 100/day = 36,000.
    self.assertAlmostEqual(market_single, 36_000.0)

    multi_set = report_test_utils.make_design_set(
        n_candidates=1, types=[_GO_DARK, _HEAVY_UP], target_budget=None
    )
    _, multi_design = report_test_utils.first_design(multi_set)
    # Identical or near-identical columns (including matching NaNs and float
    # rounding drift) are not double-counted.
    multi_df = cast(pd.DataFrame, multi_design.data)
    first_date = multi_df[api.DATE].min()
    same_channel_df = multi_df.assign(
        spend_cell_1=np.where(multi_df[api.DATE] == first_date, math.nan, 100),
        spend_cell_2=np.where(
            multi_df[api.DATE] == first_date, math.nan, 100.0 + 1e-10
        ),
    )
    self.assertAlmostEqual(
        cast(
            float,
            report_data.market_bau_spend(
                dataclasses.replace(multi_design, data=same_channel_df)
            ),
        ),
        36_000.0,
    )
    # Missing a non-holdback cell spend column returns None (no partial sum).
    partial_df = cast(pd.DataFrame, multi_design.data).assign(
        spend_cell_1=100.0
    )
    self.assertIsNone(
        report_data.market_bau_spend(
            dataclasses.replace(multi_design, data=partial_df)
        )
    )
    # Distinct columns (disjoint-channel multi-cell) are summed across cells.
    disjoint_df = cast(pd.DataFrame, multi_design.data).assign(
        spend_cell_1=100.0, spend_cell_2=200.0
    )
    self.assertAlmostEqual(
        cast(
            float,
            report_data.market_bau_spend(
                dataclasses.replace(multi_design, data=disjoint_df)
            ),
        ),
        108_000.0,
    )
    # Mixed designs missing or all-NaN on holdback spend use non-holdback spend.
    mixed_set = report_test_utils.make_design_set(
        n_candidates=1, types=[_HOLDBACK, _HEAVY_UP], target_budget=12_000.0
    )
    _, mixed_design = report_test_utils.first_design(mixed_set)
    mixed_df = cast(pd.DataFrame, mixed_design.data).assign(spend_cell_2=100.0)
    for df in (mixed_df, mixed_df.assign(spend_cell_1=math.nan)):
      self.assertAlmostEqual(
          cast(
              float,
              report_data.market_bau_spend(
                  dataclasses.replace(mixed_design, data=df)
              ),
          ),
          36_000.0,
      )

    # Non-design geos in a data override are ignored; all-NaN returns None.
    extra_geo = single_df.iloc[:1].assign(location='999', spend=999_999.0)
    self.assertAlmostEqual(
        cast(
            float,
            report_data.market_bau_spend(
                single_design, data=pd.concat([single_df, extra_geo])
            ),
        ),
        36_000.0,
    )
    all_nan = dataclasses.replace(
        single_design, data=single_df.assign(spend=math.nan)
    )
    self.assertIsNone(report_data.market_bau_spend(all_nan))

    # Excluded dates filter rows and trigger mean-scaling on short pretests;
    # excluding every date returns None.
    date_series = pd.to_datetime(single_df[api.DATE]).dt.date
    dates = sorted(date_series.unique())
    excluded = set(dates[:-10])
    short_df = single_df.assign(
        spend=np.where(date_series.isin(excluded), 999.0, 200.0)
    )
    short_design = dataclasses.replace(
        single_design, data=short_df, excluded_dates=excluded
    )
    # 12 geos * 200/day mean scaled over 30 days = 72,000.
    self.assertAlmostEqual(
        cast(float, report_data.market_bau_spend(short_design)), 72_000.0
    )
    all_excluded = dataclasses.replace(single_design, excluded_dates=set(dates))
    self.assertIsNone(report_data.market_bau_spend(all_excluded))

    # Weekly granularity scales over periods in weeks (2 weeks = 14 days).
    weekly_config = dataclasses.replace(
        cast(api.DesignConfig, single_design.design_config),
        experiment_duration=datetime.timedelta(days=14),
        time_granularity=api.TimeGranularity.WEEKLY,
    )
    weekly_df = single_df[
        pd.to_datetime(single_df[api.DATE]).dt.date.isin(dates[::7][:4])
    ]
    weekly_design = dataclasses.replace(
        single_design, design_config=weekly_config, data=weekly_df
    )
    # 12 geos * 2 weeks * 100/week = 2,400.
    self.assertAlmostEqual(
        cast(float, report_data.market_bau_spend(weekly_design)), 2_400.0
    )

    no_spend = dataclasses.replace(
        single_design, data=single_df.drop(columns=[api.SPEND])
    )
    self.assertIsNone(report_data.market_bau_spend(no_spend))

    # Non-ISO dates sort chronologically, unparseable dates and all-NaN dates
    # are ignored rather than depressing the trailing window, and inf/invalid
    # weekly durations return None.
    with_excluded = dataclasses.replace(single_design, excluded_geos={'ex1'})
    self.assertIn('ex1', report_data.design_geos(with_excluded))
    two_day_design = dataclasses.replace(
        single_design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, single_design.design_config),
            experiment_duration=datetime.timedelta(days=2),
        ),
    )
    dirty_dates = pd.DataFrame({
        api.DATE: [
            '12/01/2019',
            '01/02/2020',
            '01/03/2020',
            '01/04/2020',
            'not-a-date',
        ],
        api.LOCATION: [sorted(single_design.control_geos)[0]] * 5,
        api.SPEND: [1_000.0, 100.0, 200.0, float('nan'), 999.0],
    })
    # Trailing 2 valid non-NaN dates chronologically: 01/02 (100) + 01/03 (200).
    self.assertAlmostEqual(
        cast(
            float,
            report_data.market_bau_spend(two_day_design, data=dirty_dates),
        ),
        300.0,
    )
    inf_df = single_df.assign(spend=float('inf'))
    self.assertIsNone(
        report_data.market_bau_spend(
            dataclasses.replace(single_design, data=inf_df)
        )
    )
    bad_weekly = dataclasses.replace(
        weekly_design,
        design_config=dataclasses.replace(
            weekly_config, experiment_duration=datetime.timedelta(days=30)
        ),
    )
    self.assertIsNone(report_data.market_bau_spend(bad_weekly))

  def test_geo_roster_and_csv_exports(self):
    single_design = report_test_utils.make_quality_design()
    single_df = cast(pd.DataFrame, single_design.data)
    excluded_geo = sorted(single_design.excluded_geos)[0]
    roster = report_data.geo_roster(single_design)
    self.assertEqual(
        [g.label for g in roster], ['Treatment', 'Control', 'Excluded']
    )
    self.assertAlmostEqual(sum(g.share or 0.0 for g in roster), 1.0)
    zero_roster = report_data.geo_roster(
        single_design, data=single_df.assign(conversions=0.0)
    )
    self.assertTrue(all(g.share is None for g in zero_roster))
    nodata_roster = report_data.geo_roster(
        dataclasses.replace(single_design, data=None)
    )
    self.assertTrue(all(g.share is None for g in nodata_roster))
    neg_df = single_df.copy()
    neg_df.loc[
        neg_df['location'].astype(str) == excluded_geo, 'conversions'
    ] = -100.0
    neg_roster = {
        g.label: g.share
        for g in report_data.geo_roster(single_design, data=neg_df)
    }
    self.assertIsNone(neg_roster['Excluded'])

    metadata_df = pd.DataFrame(
        {'location': [excluded_geo], 'geo_name': ['Zeta City']}
    )
    csv_rows = report_data.geo_csv_rows(single_design, geo_metadata=metadata_df)
    total_geos = (
        len(single_design.designs['cell_1'].treatment_geos)
        + len(single_design.control_geos)
        + len(single_design.excluded_geos)
    )
    self.assertLen(csv_rows, total_geos)
    self.assertEqual(tuple(csv_rows[0].keys()), report_data.GEO_CSV_COLUMNS)
    excluded_rows = [r for r in csv_rows if r['location'] == excluded_geo]
    self.assertEqual(
        excluded_rows,
        [{
            'location': excluded_geo,
            'geo_name': 'Zeta City',
            'group': 'Excluded',
            'stratum': 'Excluded',
        }],
    )
    self.assertTrue(
        all(
            r['stratum'].startswith('Stratum ')
            for r in csv_rows
            if r['group'] != 'Excluded'
        )
    )
    unstratified = dataclasses.replace(single_design, geo_stratum_labels=None)
    unstratified_rows = report_data.geo_csv_rows(unstratified)
    self.assertTrue(all(not r['stratum'] for r in unstratified_rows))
    self.assertTrue(
        all(r['geo_name'] == r['location'] for r in unstratified_rows)
    )

    # Numeric location with None (float64 upcast) and Excluded group export.
    numeric_tmap = pd.DataFrame({
        'location': [int(excluded_geo), None],
        'postal_code': ['90001', '00000'],
    })
    _, excl_trows = report_data.targeting_csv_rows(
        single_design, numeric_tmap, geo_metadata=metadata_df
    )
    self.assertEqual(
        excl_trows,
        ({
            'group': 'Excluded',
            'location': excluded_geo,
            'geo_name': 'Zeta City',
            'postal_code': '90001',
        },),
    )

    # Multi-cell labels and targeting_map normalization + CSV join.
    multi_set = report_test_utils.make_design_set(
        n_candidates=1, types=[_GO_DARK, _HEAVY_UP], target_budget=None
    )
    _, multi_design = report_test_utils.first_design(multi_set)
    self.assertNotIn(
        'Excluded',
        {r['group'] for r in report_data.geo_csv_rows(multi_design)},
    )
    cell1_geo = sorted(multi_design.designs['cell_1'].treatment_geos)[0]
    cell2_geo = sorted(multi_design.designs['cell_2'].treatment_geos)[0]
    tmap = pd.DataFrame({
        'location': [f' {cell2_geo} ', cell1_geo, cell1_geo, 'unknown', None],
        'postal_code': ['20001', '10001', '10002', '99999', '00000'],
        'note': ['ok', None, 'zip2', 'skip', 'skip'],
    })
    meta_df = pd.DataFrame({
        'location': [cell1_geo, cell2_geo],
        'geo_name': ['Alpha', 'Beta'],
    })
    cols, trows = report_data.targeting_csv_rows(
        multi_design, tmap, geo_metadata=meta_df
    )
    index = report_data.index_targeting_map(tmap)
    self.assertIsNotNone(index)
    self.assertEqual(
        report_data.targeting_csv_rows(multi_design, index, meta_df),
        (cols, trows),
    )
    self.assertEqual(
        cols, ('group', 'location', 'geo_name', 'postal_code', 'note')
    )
    self.assertEqual(
        trows,
        (
            {
                'group': 'Treatment 1',
                'location': cell1_geo,
                'geo_name': 'Alpha',
                'postal_code': '10001',
                'note': '',
            },
            {
                'group': 'Treatment 1',
                'location': cell1_geo,
                'geo_name': 'Alpha',
                'postal_code': '10002',
                'note': 'zip2',
            },
            {
                'group': 'Treatment 2',
                'location': cell2_geo,
                'geo_name': 'Beta',
                'postal_code': '20001',
                'note': 'ok',
            },
        ),
    )
    empty_cols, empty_rows = report_data.targeting_csv_rows(
        multi_design,
        pd.DataFrame({'location': ['  ', None], 'postal_code': ['1', '2']}),
    )
    self.assertEqual(
        empty_cols, ('group', 'location', 'geo_name', 'postal_code')
    )
    self.assertEqual(empty_rows, ())

    cat_tmap = pd.DataFrame({
        'location': pd.Categorical([cell1_geo, f' {cell1_geo} ', '  ']),
        'postal_code': ['10001', '10002', '00000'],
    })
    cat_index = report_data.index_targeting_map(cat_tmap)
    self.assertIsNotNone(cat_index)
    self.assertEqual(set(cat_index.records), {cell1_geo})
    self.assertLen(cat_index.records[cell1_geo], 2)

    self.assertIsNone(report_data.index_targeting_map(None))
    with self.assertRaisesRegex(TypeError, 'DataFrame'):
      report_data.index_targeting_map(cast(Any, {'location': ['1']}))
    with self.assertRaisesRegex(TypeError, 'DataFrame'):
      report_data.targeting_csv_rows(multi_design, cast(Any, None))
    with self.assertRaisesRegex(ValueError, 'location'):
      report_data.index_targeting_map(pd.DataFrame({'postal_code': ['1']}))
    with self.assertRaisesRegex(ValueError, "target column.*'group'"):
      report_data.index_targeting_map(
          pd.DataFrame({'location': ['1'], 'group': ['T'], 'geo_name': ['A']})
      )
    dup_df = pd.DataFrame([['1', 'a', 'b']], columns=['location', 'zip', 'zip'])
    with self.assertRaisesRegex(ValueError, 'duplicate'):
      report_data.index_targeting_map(dup_df)

  def test_sensitivity_curve(self):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    _, design = report_test_utils.first_design(design_set)
    goals = report_data.DesignGoals(target_mde=0.05)
    summary = report_data.design_summaries(design_set, goals)[0]
    curve = cast(
        report_data.SensitivityCurve,
        report_data.sensitivity_curve(summary, design, goals),
    )
    self.assertAlmostEqual(curve.mde, summary.max_mde)
    self.assertAlmostEqual(curve.target_power, 0.8)
    self.assertAlmostEqual(cast(float, curve.target_mde), 0.05)
    self.assertTrue(curve.meets_mde)
    self.assertAlmostEqual(
        curve.x_max, max(2.2 * curve.mde, 1.35 * 0.05), places=9
    )
    self.assertAlmostEqual(curve.points[0][0], 0.0)
    self.assertAlmostEqual(curve.points[0][1], 0.05, places=6)
    self.assertAlmostEqual(curve.points[-1][0], curve.x_max)
    # Exact (mde, target_power) point is included and curve is non-decreasing.
    mde_points = [
        p for lift, p in curve.points if math.isclose(lift, curve.mde)
    ]
    self.assertLen(mde_points, 1)
    self.assertEqual(mde_points[0], curve.target_power)
    powers = [p for _, p in curve.points]
    self.assertEqual(powers, sorted(powers))
    # Verify an interior normal-approximation CDF point and grid boundaries.
    normal = statistics.NormalDist()
    z_crit = -normal.inv_cdf(0.05)
    se_rel = curve.mde / (z_crit + normal.inv_cdf(0.8))
    interior_lift, interior_power = curve.points[10]
    self.assertAlmostEqual(
        interior_power, normal.cdf(interior_lift / se_rel - z_crit), places=6
    )

    # design_config=None falls back to default alpha=0.1, power=0.8, two-sided.
    no_cfg = cast(
        report_data.SensitivityCurve,
        report_data.sensitivity_curve(
            summary, dataclasses.replace(design, design_config=None)
        ),
    )
    self.assertAlmostEqual(no_cfg.points[0][1], 0.05, places=6)
    self.assertAlmostEqual(no_cfg.target_power, 0.8)

    # Tiny alpha stays finite via -inv_cdf(tail); subnormal tail returns None.
    tiny_alpha = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, design.design_config), alpha=1e-20
        ),
    )
    tiny_curve = cast(
        report_data.SensitivityCurve,
        report_data.sensitivity_curve(summary, tiny_alpha),
    )
    self.assertAlmostEqual(tiny_curve.points[0][1], 5e-21)
    underflow_alpha = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, design.design_config),
            alpha=math.nextafter(0.0, 1.0),
        ),
    )
    self.assertIsNone(report_data.sensitivity_curve(summary, underflow_alpha))

    # Exact mde == target_mde meets the goal.
    exact_goal = cast(
        report_data.SensitivityCurve,
        report_data.sensitivity_curve(
            summary, design, report_data.DesignGoals(target_mde=curve.mde)
        ),
    )
    self.assertTrue(exact_goal.meets_mde)

    # One-sided alpha=0.1 starts at 0.1 at lift=0; without goal x_max=2.2*mde.
    one_sided = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, design.design_config),
            test_type=api.TestType.ONE_SIDED,
            power=0.85,
        ),
    )
    no_goal_curve = cast(
        report_data.SensitivityCurve,
        report_data.sensitivity_curve(summary, one_sided),
    )
    self.assertAlmostEqual(no_goal_curve.points[0][1], 0.1, places=6)
    self.assertAlmostEqual(no_goal_curve.target_power, 0.85)
    self.assertIsNone(no_goal_curve.target_mde)
    self.assertIsNone(no_goal_curve.meets_mde)
    self.assertAlmostEqual(no_goal_curve.x_max, 2.2 * curve.mde)

    # Missed goal marks meets_mde=False and scales x_max by 2.2*mde.
    tight_goals = report_data.DesignGoals(target_mde=0.005)
    missed = cast(
        report_data.SensitivityCurve,
        report_data.sensitivity_curve(summary, design, tight_goals),
    )
    self.assertFalse(missed.meets_mde)
    self.assertAlmostEqual(missed.x_max, 2.2 * curve.mde)

    # Large target_mde concentrates most grid points over the rising S-curve.
    wide_goals = report_data.DesignGoals(target_mde=0.5)
    wide = cast(
        report_data.SensitivityCurve,
        report_data.sensitivity_curve(summary, design, wide_goals),
    )
    self.assertAlmostEqual(wide.x_max, 1.35 * 0.5, places=9)
    self.assertEqual(wide.points[-1][0], wide.x_max)
    rising_points = [lift for lift, _ in wide.points if 0.0 < lift < wide.mde]
    self.assertGreaterEqual(len(rising_points), 20)

    # Invalid MDE or statistical parameters return None.
    for bad_mde in (
        float('nan'),
        0.0,
        1e308,
        math.nextafter(0.0, 1.0),
    ):
      bad_summary = dataclasses.replace(summary, max_mde=bad_mde)
      self.assertIsNone(
          report_data.sensitivity_curve(bad_summary, design, goals)
      )
    bad_power = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, design.design_config), alpha=0.1, power=0.04
        ),
    )
    self.assertIsNone(report_data.sensitivity_curve(summary, bad_power, goals))


_EFFECT = report_text.Effect


class CellReadoutsTest(parameterized.TestCase):
  """Card 1 readouts: verdict, effect, efficiency and spend."""

  def setUp(self):
    super().setUp()
    geos = report_test_utils.locations(10)
    self.design = report_test_utils.make_design(
        geos, {'cell_1': geos[:2]}, target_budget=None
    )
    self.result = report_test_utils.make_analysis_result(self.design, icpd=0.5)

  def test_window_coverage(self):
    window = report_data.analysis_window(self.result)
    self.assertEqual(
        (window.complete, window.test_days, window.cooldown_periods),
        (True, 30, 7),
    )
    early = report_data.analysis_window(
        report_test_utils.make_analysis_result(self.design, observed_days=14)
    )
    self.assertEqual((early.complete, early.test_days), (False, 14))

  @parameterized.parameters(
      (dict(), report_data.Verdict.YES),
      (dict(lift=100, half_width=400), report_data.Verdict.NO),
      (dict(lift=-1_000, half_width=100), report_data.Verdict.NEEDS_REVIEW),
      (dict(observed_days=14), report_data.Verdict.TOO_EARLY),
  )
  def test_verdict(self, kwargs, expected):
    result = report_test_utils.make_analysis_result(self.design, **kwargs)
    (readout,) = report_data.cell_readouts(result)
    self.assertEqual(readout.verdict, expected)
    early = expected == report_data.Verdict.TOO_EARLY
    self.assertEqual(report_data.analysis_window(result).complete, not early)
    if early:
      self.assertIsNone(readout.split)

  @parameterized.parameters(
      ((1_000, 600, 1_400, 0.01), _EFFECT.LIFT, report_data.Verdict.YES),
      ((-1_000, -1_100, -900, 0.01), _EFFECT.DECREASE,
       report_data.Verdict.NEEDS_REVIEW),
      # The point estimate lies outside its interval.
      ((10, 20, 30, 0.01), _EFFECT.OUTSIDE_CI,
       report_data.Verdict.NEEDS_REVIEW),
      ((100, -300, 500, 0.4), _EFFECT.INCONCLUSIVE, report_data.Verdict.NO),
      # The CI excludes zero but the p-value is not below alpha.
      ((900, 100, 1_700, 0.2), _EFFECT.MIXED, report_data.Verdict.NO),
      # One-sided test: an infinite upper bound.
      ((1_000, 600, math.inf, 0.01), _EFFECT.LIFT, report_data.Verdict.YES),
      # Within the 1e-6 relative tolerance of the bound.
      ((1_000, 1_000.0005, 1_400, 0.01), _EFFECT.LIFT,
       report_data.Verdict.YES),
      # The point and a CI that excludes zero disagree on the sign.
      ((10, -30, -20, 0.01), _EFFECT.OUTSIDE_CI,
       report_data.Verdict.NEEDS_REVIEW),
      ((0.0, 1e-7, 1.0, 0.01), _EFFECT.OUTSIDE_CI,
       report_data.Verdict.NEEDS_REVIEW),
      ((1e-8, -1.0, -1e-7, 0.01), _EFFECT.OUTSIDE_CI,
       report_data.Verdict.NEEDS_REVIEW),
  )
  def test_effect(self, lift, effect, verdict):
    point, low, high, p_value = lift
    estimate = api.Estimate(point, low, high, 1.0, p_value)
    result = dataclasses.replace(self.result, results={
        cell: dataclasses.replace(metrics, lift=estimate)
        for cell, metrics in self.result.results.items()
    })
    (readout,) = report_data.cell_readouts(result)
    self.assertEqual((readout.effect, readout.verdict), (effect, verdict))
    self.assertEqual(readout.significant, effect is _EFFECT.LIFT)

  def _with(
      self, result: api.AnalysisResult | None = None, **changes
  ) -> api.AnalysisResult:
    result = result or self.result
    return dataclasses.replace(result, results={
        cell: dataclasses.replace(metrics, **changes)
        for cell, metrics in result.results.items()
    })

  def test_alpha_sources(self):
    # p = 0.05 is significant at the default alpha of 0.1; at alpha 0.05 the
    # exact boundary is not.
    lift = api.Estimate(1_000, 600, 1_400, 1.0, 0.05)

    def effect(result: api.AnalysisResult) -> report_text.Effect:
      (readout,) = report_data.cell_readouts(self._with(result, lift=lift))
      return readout.effect

    self.assertIs(effect(self.result), _EFFECT.LIFT)
    override = report_test_utils.make_analysis_result(self.design, alpha=0.05)
    self.assertIs(effect(override), _EFFECT.MIXED)
    design_config = self.design.design_config
    assert design_config is not None
    design = dataclasses.replace(
        self.design,
        design_config=dataclasses.replace(design_config, alpha=0.05),
    )
    result = report_test_utils.make_analysis_result(design)
    unset = dataclasses.replace(
        result,
        analysis_config=dataclasses.replace(result.analysis_config, alpha=None),
    )
    self.assertIs(effect(unset), _EFFECT.MIXED)

  def test_negative_icpd_and_non_finite_lift(self):
    negative = self._with(icpd=api.Estimate(-0.5, -0.7, -0.3, 0.1, 0.01))
    (readout,) = report_data.cell_readouts(negative)
    self.assertTrue(readout.significant)
    self.assertEqual(readout.efficiency, (-0.5, -0.7, -0.3))
    self.assertIsNone(readout.efficiency_value)
    infinite = self._with(lift=api.Estimate(math.inf, 600, math.inf, 1, 0.01))
    (readout,) = report_data.cell_readouts(infinite)
    self.assertIsNotNone(readout.efficiency)
    self.assertIsNone(readout.spend)

  def test_efficiency(self):
    (readout,) = report_data.cell_readouts(self.result)
    assert readout.efficiency is not None
    point, lower, upper = readout.efficiency
    # The iCPD itself, not its reciprocal.
    self.assertAlmostEqual(point, 0.5)
    self.assertLess(lower, point)
    self.assertGreater(upper, point)
    self.assertEqual(readout.efficiency_value, point)
    assert readout.spend is not None
    self.assertAlmostEqual(readout.spend, 2_000.0)
    # Not significant: no headline iCPD.
    weak = report_test_utils.make_analysis_result(
        self.design, lift=100, half_width=400, icpd=0.5
    )
    (weak_readout,) = report_data.cell_readouts(weak)
    self.assertIsNotNone(weak_readout.efficiency)
    self.assertIsNone(weak_readout.efficiency_value)

  @parameterized.parameters(
      (0.5, 0.3, 0.7, True),
      (0.5, 0.7, 0.3, True),  # Flipped by a spend cut, not across zero.
      (5.0, 0.3, 0.7, False),
      (-1120.55, 1932.77, -3667.16, False),
      (0.0, -0.1, 0.1, False),
      (math.nan, 0.3, 0.7, False),
      (0.5, 0.3, math.inf, True),  # One-sided test.
      (0.5, -math.inf, 0.7, True),
      (math.inf, 0.3, math.inf, False),
      (0.5, math.nan, 0.7, False),
      # A float32 point one ULP past its bound is still inside.
      (0.7 * (1 + 1e-7), 0.3, 0.7, True),
  )
  def test_icpd_usable(self, point, low, high, usable):
    icpd = api.Estimate(point, low, high, 1.0, 0.5)
    self.assertEqual(report_data.icpd_usable(icpd), usable)

  def test_one_sided_efficiency(self):
    icpd = api.Estimate(0.5, 0.3, math.inf, 0.1, 0.01)
    one_sided = dataclasses.replace(self.result, results={
        cell: dataclasses.replace(metrics, icpd=icpd)
        for cell, metrics in self.result.results.items()
    })
    (readout,) = report_data.cell_readouts(one_sided)
    self.assertEqual(readout.efficiency, (0.5, 0.3, math.inf))
    assert readout.spend is not None
    self.assertAlmostEqual(readout.spend, 2_000.0)

  def test_unusable_icpd(self):
    no_spend = report_test_utils.make_analysis_result(self.design, icpd=None)
    degenerate = report_test_utils.with_degenerate_icpd(self.result)
    zero = report_test_utils.make_analysis_result(
        self.design, lift=0.0, icpd=0.0
    )
    for result in (no_spend, degenerate, zero):
      (readout,) = report_data.cell_readouts(result)
      self.assertIsNone(readout.efficiency)
      self.assertIsNone(readout.spend)


class CumulativeSummaryTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geos = report_test_utils.locations(6)
    self.design = report_test_utils.make_design(
        self.geos, {'cell_1': self.geos[:2]}
    )
    self.multicell_design = report_test_utils.make_multicell_design(self.geos)
    self.two_holdback = report_test_utils.make_design(
        self.geos, {'cell_1': self.geos[:2], 'cell_2': self.geos[2:4]}
    )
    self.dates = pd.date_range('2020-04-01', periods=4)
    self.window = report_data.AnalysisWindow(
        start=self.dates[0], end=self.dates[-1], planned_days=4
    )
    self.metrics = report_test_utils.make_analysis_result(
        self.design, observed_days=4
    ).results['cell_1']

  def _with_config_cpic(
      self, design: api.Design, cpic: float | dict[str, float]
  ) -> api.Design:
    assert design.design_config is not None
    # Assign after construction so a scalar is not normalized into a dict.
    config = dataclasses.replace(design.design_config)
    config.cost_per_incremental_conversion = cpic
    return dataclasses.replace(design, design_config=config)

  def _lift_summary(
      self,
      rows: list[tuple[float, float, float]],
      window: report_data.AnalysisWindow | None = None,
  ) -> report_data.CumulativeLiftSummary | None:
    frame = pd.DataFrame(
        rows,
        columns=['lift', 'lower_bound', 'upper_bound'],
        index=self.dates[: len(rows)],
    )
    return report_data.cumulative_lift_summary(
        dataclasses.replace(self.metrics, cumulative_lift=frame),
        window or self.window,
    )

  def _icpd_metrics(
      self, rows: list[tuple[float, float, float]]
  ) -> api.AnalysisMetrics:
    frame = pd.DataFrame(
        rows,
        columns=['icpd', 'lower_bound', 'upper_bound'],
        index=self.dates[: len(rows)],
    )
    return dataclasses.replace(self.metrics, cumulative_icpd=frame)

  def test_cell_target_cpic_design_defaults(self):
    self.assertEqual(report_data.cell_target_cpic(self.design, 'cell_1'), 1.0)
    # Design-config targets apply only to holdback cells.
    for cell in ('cell_1', 'cell_2'):
      self.assertIsNone(
          report_data.cell_target_cpic(self.multicell_design, cell)
      )
    two_targets = self._with_config_cpic(
        self.two_holdback, {'cell_1': 1.5, 'cell_2': 3.0}
    )
    self.assertEqual(report_data.cell_target_cpic(two_targets, 'cell_1'), 1.5)
    self.assertEqual(report_data.cell_target_cpic(two_targets, 'cell_2'), 3.0)

  def test_cell_target_cpic_explicit_target_wins(self):
    self.assertEqual(
        report_data.cell_target_cpic(
            self.multicell_design, 'cell_1', target_cpic=2.5
        ),
        2.5,
    )
    self.assertEqual(
        report_data.cell_target_cpic(
            self.two_holdback, 'cell_1', target_cpic={'cell_1': 4.0}
        ),
        4.0,
    )
    # A mapping hides design defaults for cells it does not list.
    self.assertIsNone(
        report_data.cell_target_cpic(
            self.two_holdback, 'cell_2', target_cpic={'cell_1': 4.0}
        )
    )
    self.assertIsNone(
        report_data.cell_target_cpic(self.design, 'cell_1', target_cpic={})
    )
    # Non-float Real scalars are accepted.
    self.assertEqual(
        report_data.cell_target_cpic(
            self.design,
            'cell_1',
            target_cpic=cast(float, fractions.Fraction(3, 2)),
        ),
        1.5,
    )

  @parameterized.named_parameters(
      ('zero', 0.0),
      ('subnormal', 1e-310),
      ('scalar_on_go_dark', 2.0, 'multicell'),
      ('dict_on_go_dark', {'cell_1': 2.0}, 'multicell'),
  )
  def test_cell_target_cpic_ignores_unusable_config(
      self, cpic: float | dict[str, float], design_name: str = 'single'
  ):
    design = self.design if design_name == 'single' else self.multicell_design
    self.assertIsNone(
        report_data.cell_target_cpic(
            self._with_config_cpic(design, cpic), 'cell_1'
        )
    )

  def test_cell_target_cpic_without_design_config(self):
    no_config = dataclasses.replace(self.design, design_config=None)
    self.assertIsNone(report_data.cell_target_cpic(no_config, 'cell_1'))

  @parameterized.named_parameters(
      ('zero', 0.0),
      ('negative', -1.0),
      ('nan', float('nan')),
      ('inf', float('inf')),
      ('subnormal', 1e-310),
      ('bool', True),
      ('string', '1.0'),
  )
  def test_cell_target_cpic_rejects_invalid_target(self, bad_target: Any):
    with self.assertRaisesRegex(ValueError, 'target_cpic'):
      report_data.cell_target_cpic(
          self.design, 'cell_1', target_cpic=bad_target
      )
    with self.assertRaisesRegex(ValueError, 'target_cpic'):
      report_data.cell_target_cpic(
          self.design, 'cell_1', target_cpic={'cell_1': bad_target}
      )

  def test_cell_target_cpic_validates_every_mapping_value(self):
    with self.assertRaisesRegex(ValueError, 'target_cpic'):
      report_data.cell_target_cpic(
          self.two_holdback, 'cell_1', {'cell_1': 2.0, 'cell_2': -1.0}
      )

  def test_cell_target_cpic_unknown_cell_raises(self):
    with self.assertRaisesRegex(ValueError, 'Unknown cell'):
      report_data.cell_target_cpic(self.design, 'cell_99')
    with self.assertRaisesRegex(ValueError, 'Unknown cell'):
      report_data.cell_target_cpic(
          self.design, 'cell_1', target_cpic={'cell1': 2.0}
      )

  def test_cumulative_lift_summary_tracks_trailing_positive_streak(self):
    dates = pd.date_range('2020-04-01', periods=5)
    # Day 2 touches zero (inconclusive), days 3-5 stay strictly above it.
    cum = pd.DataFrame(
        {
            'lift': [100.0, 150.0, 250.0, 400.0, 550.0],
            'lower_bound': [10.0, 0.0, 20.0, 80.0, 150.0],
            'upper_bound': [190.0, 300.0, 480.0, 720.0, 950.0],
        },
        index=dates,
    )
    window = report_data.AnalysisWindow(
        start=dates[0], end=dates[-1], planned_days=5
    )
    summary = report_data.cumulative_lift_summary(
        dataclasses.replace(self.metrics, cumulative_lift=cum.iloc[::-1]),
        window,
    )
    self.assertIsNotNone(summary)
    assert summary is not None
    self.assertEqual(summary.final_date, dates[-1])
    self.assertAlmostEqual(summary.final_lift, 550.0)
    self.assertEqual(summary.direction, 1)
    self.assertEqual(summary.conclusive_since, dates[2])

  @parameterized.named_parameters(
      ('nan_row', (math.nan, math.nan, math.nan)),
      ('half_missing_row', (150.0, 20.0, math.nan)),
  )
  def test_cumulative_lift_summary_gap_breaks_streak(
      self, gap_row: tuple[float, float, float]
  ):
    summary = self._lift_summary([
        (100.0, 15.0, 190.0),
        gap_row,
        (250.0, 20.0, 480.0),
        (400.0, 80.0, 720.0),
    ])
    self.assertIsNotNone(summary)
    assert summary is not None
    self.assertEqual(summary.direction, 1)
    self.assertEqual(summary.conclusive_since, self.dates[2])

  def test_cumulative_lift_summary_tracks_trailing_negative_streak(self):
    summary = self._lift_summary([
        (-20.0, -80.0, 40.0),
        (-50.0, -130.0, 0.0),
        (-120.0, -220.0, -20.0),
        (-200.0, -320.0, -80.0),
    ])
    self.assertIsNotNone(summary)
    assert summary is not None
    self.assertEqual(summary.direction, -1)
    self.assertEqual(summary.conclusive_since, self.dates[2])

  @parameterized.named_parameters(
      ('touches_zero', (200.0, 0.0, 400.0), 0),
      ('one_sided_above_zero', (200.0, 15.0, math.inf), 1),
      ('one_sided_below_zero', (-200.0, -math.inf, -15.0), -1),
      ('one_sided_includes_zero', (200.0, -5.0, math.inf), 0),
      ('unbounded', (200.0, -math.inf, math.inf), 0),
      ('missing_lower', (200.0, math.nan, 500.0), None),
      ('missing_upper', (200.0, 10.0, math.nan), None),
      ('missing_both', (200.0, math.nan, math.nan), None),
  )
  def test_cumulative_lift_summary_final_band_direction(
      self, row: tuple[float, float, float], expected: int | None
  ):
    summary = self._lift_summary([row])
    self.assertIsNotNone(summary)
    assert summary is not None
    self.assertAlmostEqual(summary.final_lift, row[0])
    self.assertEqual(summary.direction, expected)
    self.assertEqual(
        summary.conclusive_since, self.dates[0] if expected else None
    )

  def test_cumulative_lift_summary_clips_to_window(self):
    # Rows outside the window would break the streak and flip the final band.
    window = report_data.AnalysisWindow(
        start=self.dates[1], end=self.dates[2], planned_days=2
    )
    summary = self._lift_summary(
        [
            (10.0, -5.0, 25.0),
            (100.0, 15.0, 185.0),
            (250.0, 80.0, 420.0),
            (999.0, -10.0, 2_000.0),
        ],
        window,
    )
    self.assertIsNotNone(summary)
    assert summary is not None
    self.assertEqual(summary.final_date, self.dates[2])
    self.assertEqual(summary.direction, 1)
    self.assertEqual(summary.conclusive_since, self.dates[1])

  @parameterized.named_parameters(
      ('trailing_nan', [(100.0, 10.0, 190.0), (math.nan, 20.0, 300.0)]),
      ('trailing_inf', [(100.0, 10.0, 190.0), (math.inf, 20.0, 300.0)]),
      ('all_nan', [(math.nan, math.nan, math.nan)] * 2),
  )
  def test_cumulative_lift_summary_non_finite_final_lift_returns_none(
      self, rows: list[tuple[float, float, float]]
  ):
    self.assertIsNone(self._lift_summary(rows))

  def test_cumulative_lift_summary_without_in_window_rows_returns_none(self):
    self.assertIsNone(
        report_data.cumulative_lift_summary(
            dataclasses.replace(self.metrics, cumulative_lift=pd.DataFrame()),
            self.window,
        )
    )
    later = report_data.AnalysisWindow(
        start=pd.Timestamp('2021-01-01'),
        end=pd.Timestamp('2021-01-04'),
        planned_days=4,
    )
    self.assertIsNone(self._lift_summary([(100.0, 10.0, 190.0)], later))

  @parameterized.named_parameters(
      ('meets_target', 1.0, 1.0, True),
      ('misses_target', 0.25, 4.0, False),
      ('no_target', None, None, None),
  )
  def test_cumulative_efficiency_summary_against_target(
      self,
      target_cpic: float | None,
      target_icpd: float | None,
      meets_target: bool | None,
  ):
    # Leading NaN day (zero ramp-up spend) and a one-sided +inf upper bound.
    metrics = self._icpd_metrics([
        (math.nan, math.nan, math.nan),
        (1.8, 0.6, math.inf),
        (2.5, 1.1, math.inf),
        (2.773, 1.3, math.inf),
    ])
    summary = report_data.cumulative_efficiency_summary(
        metrics, self.window, target_cpic=target_cpic
    )
    self.assertEqual(
        summary,
        report_data.CumulativeEfficiencySummary(
            final_icpd=2.773,
            target_icpd=target_icpd,
            meets_target=meets_target,
        ),
    )

  @parameterized.named_parameters(
      ('within_tolerance', 1.0 - 1e-12, True),
      ('just_outside_tolerance', 1.0 - 1e-6, False),
  )
  def test_cumulative_efficiency_summary_tolerance(
      self, final_icpd: float, meets_target: bool
  ):
    summary = report_data.cumulative_efficiency_summary(
        self._icpd_metrics([(final_icpd, 0.5, 1.5)]),
        self.window,
        target_cpic=1.0,
    )
    self.assertIsNotNone(summary)
    assert summary is not None
    self.assertEqual(summary.meets_target, meets_target)

  @parameterized.named_parameters(
      ('across_zero', (-1.14, -2.91, 0.63), True),
      ('touches_zero', (0.5, 0.0, 1.0), True),
      ('above_zero', (2.773, 1.3, math.inf), False),
      ('below_zero', (-0.5, -0.9, -0.1), False),
      ('missing_bound', (0.5, math.nan, 1.0), False),
  )
  def test_cumulative_efficiency_summary_includes_zero(
      self, final_row: tuple[float, float, float], includes_zero: bool
  ):
    # Only the final band counts, as for the cumulative lift's direction.
    summary = report_data.cumulative_efficiency_summary(
        self._icpd_metrics([(0.2, -0.4, 0.8), final_row]),
        self.window,
        target_cpic=1.0,
    )
    self.assertIsNotNone(summary)
    assert summary is not None
    self.assertEqual(summary.includes_zero, includes_zero)

  @parameterized.named_parameters(
      ('positive_icpd', 2.0), ('zero_icpd', 0.0), ('negative_icpd', -0.5)
  )
  def test_cumulative_efficiency_summary_from_fixture(self, icpd: float):
    result = report_test_utils.make_analysis_result(
        self.design, observed_days=4, lift=400.0, icpd=icpd
    )
    summary = report_data.cumulative_efficiency_summary(
        result.results['cell_1'], report_data.analysis_window(result)
    )
    self.assertIsNotNone(summary)
    assert summary is not None
    self.assertAlmostEqual(summary.final_icpd, icpd)

  @parameterized.named_parameters(
      ('trailing_nan', [(1.8, 0.6, 3.0), (math.nan, math.nan, math.nan)]),
      (
          'all_non_finite',
          [(math.nan, math.nan, math.nan), (math.inf, 1.0, 2.0)],
      ),
  )
  def test_cumulative_efficiency_summary_non_finite_final_returns_none(
      self, rows: list[tuple[float, float, float]]
  ):
    self.assertIsNone(
        report_data.cumulative_efficiency_summary(
            self._icpd_metrics(rows), self.window, target_cpic=1.0
        )
    )

  def test_cumulative_efficiency_summary_without_in_window_rows(self):
    self.assertIsNone(
        report_data.cumulative_efficiency_summary(self.metrics, self.window)
    )
    empty = dataclasses.replace(self.metrics, cumulative_icpd=pd.DataFrame())
    self.assertIsNone(
        report_data.cumulative_efficiency_summary(empty, self.window)
    )
    later = report_data.AnalysisWindow(
        start=pd.Timestamp('2021-01-01'),
        end=pd.Timestamp('2021-01-04'),
        planned_days=4,
    )
    self.assertIsNone(
        report_data.cumulative_efficiency_summary(
            self._icpd_metrics([(1.8, 0.6, 3.0)]), later
        )
    )

  def test_cumulative_efficiency_summary_invalid_target_raises(self):
    # Raises even when there is no cumulative_icpd to summarize.
    with self.assertRaisesRegex(ValueError, 'target_cpic'):
      report_data.cumulative_efficiency_summary(
          self.metrics, self.window, target_cpic=0.0
      )


class RegionsSplitAndAnalysisExclusionsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.dates = pd.date_range('2020-01-01', periods=8)
    self.base_design = report_test_utils.make_design(
        ['501', '803', '602', '807'],
        {'cell_1': ['501', '803'], 'cell_2': ['602']},
    )

  def _with_design(
      self, result: api.AnalysisResult, **kwargs: Any
  ) -> api.AnalysisResult:
    return dataclasses.replace(
        result,
        analysis_config=dataclasses.replace(
            result.analysis_config,
            design=dataclasses.replace(result.analysis_config.design, **kwargs),
        ),
    )

  def test_treatment_cell_splits_single_and_multicell(self):
    d0 = self.dates[0]
    single_data = pd.DataFrame({
        'date': d0,
        'location': ['501', '803', '602', '807'],
        'conversions': [300.0, 300.0, 400.0, 1_000.0],
    })
    single_design = dataclasses.replace(
        report_test_utils.make_design(
            ['501', '803', '602'], {'cell_1': ['501', '803']}, data=single_data
        ),
        excluded_geos={'807'},
    )
    # Tie between '501' and '803' (300.0): 'Albany' beats 'Boston'.
    self.assertEqual(
        report_data.treatment_cell_splits(
            single_design, {'501': 'Boston, MA', '803': 'Albany, NY'}
        ),
        (
            report_data.TreatmentCellSplit(
                'Treatment', 2, 0.3, 'Albany, NY', 0.5
            ),
        ),
    )

    multi_data = pd.DataFrame({
        'Date': d0,
        'Location': ['602', '501', '623', '803', '807'],
        'Conversions': [200.0, 200.0, 100.0, 400.0, 100.0],
    })
    multi_design = dataclasses.replace(
        report_test_utils.make_design(
            ['602', '501', '623', '803'],
            {'cell_2': ['623'], 'cell_1': ['602', '501']},
            experiment_types={'cell_1': _GO_DARK, 'cell_2': _HEAVY_UP},
            data=None,
        ),
        excluded_geos={'807'},
    )
    meta_df = pd.DataFrame(
        {'location': ['803'], 'geo_name': ['Los Angeles, CA']}
    )
    orig_cols = list(multi_data.columns)
    splits = report_data.treatment_cell_splits(
        multi_design, geo_metadata=meta_df, data=multi_data
    )
    self.assertEqual(list(multi_data.columns), orig_cols)
    # Unmapped equal conversions (200.0) break tie by ID ('501' < '602').
    self.assertEqual(
        splits,
        (
            report_data.TreatmentCellSplit(
                'Treatment 1 · ads paused', 2, 0.4, '501', 0.5
            ),
            report_data.TreatmentCellSplit(
                'Treatment 2 · spend increased', 1, 0.1, '623', 1.0
            ),
        ),
    )

  @parameterized.named_parameters(
      ('none_data', None, ()),
      ('empty_df', {'location': [], 'conversions': []}, ()),
      ('missing_conversions', {'location': ['501']}, ()),
      ('missing_location', {'conversions': [10.0]}, ()),
      (
          'zero_and_non_finite',
          {
              'location': ['501', '803', '602', '807'],
              'conversions': [0.0, math.nan, math.inf, -math.inf],
          },
          (),
      ),
      (
          'all_dates_excluded',
          {'date': ['2020-01-01'], 'location': ['501'], 'conversions': [9.0]},
          ('2020-01-01',),
      ),
  )
  def test_treatment_cell_splits_unavailable_shares(
      self, raw_data: dict[str, Any] | None, excluded_dates: tuple[str, ...]
  ):
    design = dataclasses.replace(
        self.base_design,
        data=None if raw_data is None else pd.DataFrame(raw_data),
        excluded_dates={pd.Timestamp(d) for d in excluded_dates},
    )
    split = report_data.TreatmentCellSplit
    self.assertEqual(
        report_data.treatment_cell_splits(design),
        (
            split('Treatment 1 · campaign on', 2, None, None, None),
            split('Treatment 2 · campaign on', 1, None, '602', None),
        ),
    )
    named = report_data.treatment_cell_splits(design, {'602': 'Chicago, IL'})
    self.assertEqual(named[1].largest_geo, 'Chicago, IL')
    self.assertIsNone(named[1].largest_share)

  @parameterized.named_parameters(
      (
          'negative_and_nan_cell',
          [-50.0, math.nan, 0.0, 200.0],
          (None, None, None),
          (0.0, '602', None),
      ),
      (
          'string_object_conversions',
          pd.Series(['100.0', 'inf', 'bad', '300.0'], dtype=object),
          (0.25, '501', 1.0),
          (0.0, '602', None),
      ),
      (
          'negative_excluded_causes_cell_share_over_100',
          [150.0, 0.0, 0.0, -50.0],
          (None, '501', 1.0),
          (0.0, '602', None),
      ),
      (
          'negative_peer_causes_top_share_over_100',
          [150.0, -50.0, 50.0, 50.0],
          (0.5, None, None),
          (0.25, '602', 1.0),
      ),
      (
          'negative_control_makes_denominator_zero',
          [60.0, 40.0, 50.0, -150.0],
          (None, None, None),
          (None, '602', None),
      ),
      (
          'negative_single_geo_with_positive_denominator',
          [100.0, 100.0, -10.0, 0.0],
          (None, '501', 0.5),
          (None, '602', None),
      ),
  )
  def test_treatment_cell_splits_numeric_and_string_coercion(
      self, conversions: Any, c1: Any, c2: Any
  ):
    frame = pd.DataFrame(
        {'location': ['501', '803', '602', '807'], 'conversions': conversions}
    )
    splits = report_data.treatment_cell_splits(self.base_design, data=frame)
    self.assertEqual(
        (splits[0].share, splits[0].largest_geo, splits[0].largest_share), c1
    )
    self.assertEqual(
        (splits[1].share, splits[1].largest_geo, splits[1].largest_share), c2
    )

  def test_treatment_cell_splits_excludes_dates_and_ignores_nat(self):
    spike_data = pd.DataFrame({
        'date': [self.dates[0]] * 4 + [self.dates[2]],
        'location': ['501', '803', '602', '807', '501'],
        'conversions': [40.0, 60.0, 100.0, 200.0, 99_999.0],
    })
    design = dataclasses.replace(
        self.base_design,
        excluded_dates=cast(set[pd.Timestamp], {self.dates[2], pd.NaT}),
        data=spike_data,
    )
    splits = report_data.treatment_cell_splits(design)
    self.assertEqual(
        (splits[0].share, splits[0].largest_geo, splits[0].largest_share),
        (0.25, '803', 0.6),
    )

  def _pretest_fixture(self) -> tuple[api.AnalysisResult, pd.DataFrame]:
    geos = ['501', '803']
    rows = [
        {'Date': d, 'Location': g, 'Conversions': 100.0}
        for d, g in itertools.product(self.dates, geos)
    ]
    rows.append({'Date': 'not-a-date', 'Location': '501', 'Conversions': 1.0})
    design = dataclasses.replace(
        report_test_utils.make_design(geos, {'cell_1': ['501']}),
        excluded_dates={self.dates[0]},
        data=pd.DataFrame(
            {'date': self.dates[0], 'location': geos, 'conversions': 50.0}
        ),
    )
    result = report_test_utils.make_analysis_result(
        design,
        test_start=self.dates[5],
        analysis_end_date=self.dates[6],
        excluded_dates={self.dates[1]},
        outlier_dates={self.dates[2]},
        exclude_outlier_dates=True,
    )
    return result, pd.DataFrame(rows)

  def test_analysis_pretest_data_filters_window_washout_and_exclusions(self):
    result, full_data = self._pretest_fixture()
    washout_result = dataclasses.replace(
        result,
        analysis_config=dataclasses.replace(
            result.analysis_config, pretest_end_date=self.dates[3]
        ),
    )
    orig_cols = list(full_data.columns)
    filtered = report_data.analysis_pretest_data(washout_result, full_data)
    self.assertEqual(list(full_data.columns), orig_cols)
    assert filtered is not None
    # design.excluded_dates (dates[0]) is preserved when caller data is passed.
    self.assertEqual(
        set(pd.to_datetime(filtered['date'])), {self.dates[0], self.dates[3]}
    )

    no_washout = report_data.analysis_pretest_data(result, full_data)
    assert no_washout is not None
    self.assertEqual(
        set(pd.to_datetime(no_washout['date'])),
        {self.dates[0], self.dates[3], self.dates[4]},
    )

  @parameterized.named_parameters(
      ('none_override', 'none', False, False, set()),
      ('spend_only_override', 'spend', False, False, set()),
      ('filtered_empty_no_fallback', 'test', True, False, set()),
      ('none_design_config', 'none', True, True, {3}),
      ('design_fallback_excludes_design_dates', 'none', False, True, {3}),
      ('missing_source_returns_none', 'no_data', True, False, None),
  )
  def test_analysis_pretest_data_fallbacks(
      self,
      mode: str,
      clean_design: bool,
      drop_cfg: bool,
      expected_days: set[int] | None,
  ):
    result, _ = self._pretest_fixture()
    if clean_design:
      if mode == 'no_data':
        d_data = None
      else:
        d_data = pd.DataFrame({
            'date': [self.dates[3]],
            'location': ['501'],
            'conversions': [50.0],
        })
      cfg = result.analysis_config.design.design_config
      result = self._with_design(
          result,
          excluded_dates=set(),
          design_config=None if drop_cfg else cfg,
          data=d_data,
      )
    elif drop_cfg:
      d_data = pd.DataFrame({
          'date': [self.dates[0], self.dates[3]],
          'location': ['501', '501'],
          'conversions': [50.0, 50.0],
      })
      result = self._with_design(result, data=d_data)
    overrides = {
        'none': None,
        'no_data': None,
        'spend': pd.DataFrame(
            {'date': [self.dates[0]], 'location': ['501'], 'spend': [10.0]}
        ),
        'test': pd.DataFrame({
            'date': [self.dates[5]],
            'location': ['501'],
            'conversions': [100.0],
        }),
    }
    out = report_data.analysis_pretest_data(result, overrides[mode])
    if expected_days is None:
      self.assertIsNone(out)
    else:
      assert out is not None
      expected = {self.dates[i] for i in expected_days}
      self.assertEqual(set(pd.to_datetime(out['date'])), expected)

  def test_analysis_pretest_data_nat_date_free_and_unexcluded_outliers(self):
    result, full_data = self._pretest_fixture()
    cfg = copy.copy(result.analysis_config)
    object.__setattr__(cfg, 'pretest_end_date', pd.NaT)
    nat_out = report_data.analysis_pretest_data(
        dataclasses.replace(result, analysis_config=cfg), full_data
    )
    assert nat_out is not None
    self.assertEqual(
        set(pd.to_datetime(nat_out['date'])),
        {self.dates[0], self.dates[3], self.dates[4]},
    )

    date_free = pd.DataFrame(
        {'Location': ['501', '803'], 'Conversions': [12.0, 34.0]}
    )
    df_out = report_data.analysis_pretest_data(result, date_free)
    assert df_out is not None
    self.assertEqual(list(df_out.columns), ['location', 'conversions'])
    self.assertLen(df_out, 2)

    kept_res = report_test_utils.make_analysis_result(
        self._with_design(result, excluded_dates=set()).analysis_config.design,
        test_start=self.dates[5],
        analysis_end_date=self.dates[6],
        excluded_dates={self.dates[1]},
        outlier_dates={self.dates[2]},
        exclude_outlier_dates=False,
    )
    kept_out = report_data.analysis_pretest_data(kept_res, full_data)
    assert kept_out is not None
    kept_dates = set(pd.to_datetime(kept_out['date']))
    self.assertIn(self.dates[2], kept_dates)
    self.assertNotIn(self.dates[1], kept_dates)

  @parameterized.named_parameters(
      ('empty', False, (), (), (), True, (), (), (), False),
      (
          'combines_and_ignores_design_dates',
          True,
          ('807', '623'),
          (pd.Timestamp('2020-01-05'), datetime.date(2020, 1, 5), '2020-01-03'),
          ('2020-01-10', pd.Timestamp('2020-01-05')),
          True,
          ('623', '807'),
          (3, 5, 10),
          (5, 10),
          True,
      ),
      (
          'outliers_flagged_only',
          True,
          (),
          ('2020-01-03',),
          ('2020-01-10',),
          False,
          ('807',),
          (3,),
          (10,),
          False,
      ),
  )
  def test_analysis_exclusions(
      self,
      with_design: bool,
      excluded_geos: tuple[str, ...],
      excluded_dates: tuple[Any, ...],
      outlier_dates: tuple[Any, ...],
      exclude_outliers: bool,
      expected_geos: tuple[str, ...],
      expected_excluded_days: tuple[int, ...],
      expected_outlier_days: tuple[int, ...],
      expected_outliers_excluded: bool,
  ):
    design = report_test_utils.make_design(
        ['501', '803', '602'], {'cell_1': ['501']}
    )
    if with_design:
      design = dataclasses.replace(
          design,
          excluded_geos={'807'},
          excluded_dates={pd.Timestamp('2020-01-01')},
          quality_check_result=api.QualityCheckResult(
              api.QualityCheckConfig(),
              pd.DataFrame(),
              outlier_dates={pd.Timestamp('2020-01-02')},
          ),
      )
    result = report_test_utils.make_analysis_result(
        design,
        excluded_geos=excluded_geos,
        excluded_dates=excluded_dates or None,
        outlier_dates=outlier_dates or None,
        exclude_outlier_dates=exclude_outliers,
    )
    if with_design:
      result = dataclasses.replace(
          result,
          excluded_dates=cast(
              set[pd.Timestamp], {*result.excluded_dates, pd.NaT}
          ),
      )
    self.assertEqual(
        report_data.analysis_exclusions(result),
        report_data.AnalysisExclusions(
            expected_geos,
            tuple(datetime.date(2020, 1, d) for d in expected_excluded_days),
            tuple(datetime.date(2020, 1, d) for d in expected_outlier_days),
            expected_outliers_excluded,
        ),
    )


def _slider(**overrides: float) -> report_data.SliderRange:
  """A valid `SliderRange` from 1 to 10, with `overrides`."""
  kwargs = dict(minimum=1.0, maximum=10.0, step=1.0, initial=5.0)
  kwargs.update(overrides)
  return report_data.SliderRange(**kwargs)


def _simulator_cell(**overrides: Any) -> report_data.SimulatorCell:
  """A valid `SimulatorCell` for `d1`/`cell_1`, with `overrides`."""
  kwargs: dict[str, Any] = dict(
      design_id='d1',
      cell='cell_1',
      se_abs=100.0,
      treatment_conversions=1_000.0,
      bau_spend=500.0,
      max_bau_pct=None,
  )
  kwargs.update(overrides)
  return report_data.SimulatorCell(**kwargs)


def _two_cells() -> tuple[report_data.SimulatorCell, ...]:
  """Two valid cells of candidate `d1`."""
  return (
      _simulator_cell(max_bau_pct=100.0),
      _simulator_cell(cell='cell_2', se_abs=120.0, bau_spend=800.0),
  )


def _simulator_kwargs(**overrides: Any) -> dict[str, Any]:
  """Valid single-cell holdback `PowerSimulator` kwargs, with `overrides`."""
  kwargs: dict[str, Any] = dict(
      cells=(_simulator_cell(),),
      cell_options=(),
      selected_design_id='d1',
      spend_mode='currency',
      spend_slider=_slider(),
      cpic_slider=_slider(),
      planning_cpic=2.0,
      cpic_is_user_goal=False,
      initial_test_type=api.TestType.TWO_SIDED,
      initial_alpha=0.1,
      alpha_options=(0.05, 0.1, 0.2),
      has_heavy_up=False,
      has_go_dark=False,
      shared_experiment_type=_HOLDBACK,
      bell_x_domain=(-350.0, 1_000.0),
  )
  kwargs.update(overrides)
  return kwargs


class PowerSimulatorTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('nan_min', dict(minimum=math.nan, maximum=10.0, step=1.0, initial=5.0)),
      ('inf_max', dict(minimum=1.0, maximum=math.inf, step=1.0, initial=5.0)),
      ('zero_step', dict(minimum=1.0, maximum=10.0, step=0.0, initial=5.0)),
      ('neg_step', dict(minimum=1.0, maximum=10.0, step=-1.0, initial=5.0)),
      ('min_eq_max', dict(minimum=5.0, maximum=5.0, step=1.0, initial=5.0)),
      ('min_gt_max', dict(minimum=10.0, maximum=5.0, step=1.0, initial=5.0)),
      ('init_below', dict(minimum=2.0, maximum=10.0, step=1.0, initial=1.0)),
      ('init_above', dict(minimum=2.0, maximum=10.0, step=1.0, initial=11.0)),
  )
  def test_slider_range_invalid_raises(self, kwargs: dict[str, float]):
    with self.assertRaises(ValueError):
      report_data.SliderRange(**kwargs)

  @parameterized.named_parameters(
      ('blank_design_id', dict(design_id=' ')),
      ('empty_cell', dict(cell='')),
      ('zero_se', dict(se_abs=0.0)),
      ('nan_se', dict(se_abs=math.nan)),
      ('inf_se', dict(se_abs=math.inf)),
      ('zero_conv', dict(treatment_conversions=0.0)),
      ('neg_bau', dict(bau_spend=-10.0)),
      ('inf_max_pct', dict(max_bau_pct=math.inf)),
  )
  def test_simulator_cell_invalid_raises(self, overrides: dict[str, Any]):
    kwargs: dict[str, Any] = dict(
        design_id='d1',
        cell='cell_1',
        se_abs=100.0,
        treatment_conversions=1_000.0,
        bau_spend=500.0,
        max_bau_pct=100.0,
    )
    kwargs.update(overrides)
    with self.assertRaises(ValueError):
      report_data.SimulatorCell(**kwargs)

  @parameterized.named_parameters(
      ('initial_at_minimum', 1.0),
      ('initial_at_maximum', 10.0),
  )
  def test_slider_range_accepts_inclusive_bounds(self, initial: float):
    slider = report_data.SliderRange(
        minimum=1.0, maximum=10.0, step=1.0, initial=initial
    )
    self.assertEqual(slider.initial, initial)

  def test_power_simulator_valid_single_cell(self):
    sim = report_data.PowerSimulator(**_simulator_kwargs())
    self.assertEqual(sim.cell_options, ())
    self.assertEqual(sim.spend_mode, 'currency')

  def test_power_simulator_valid_multicell_bau_pct(self):
    options = (('cell_1', 'Treatment 1'), ('cell_2', 'Treatment 2'))
    sim = report_data.PowerSimulator(
        **_simulator_kwargs(
            cells=_two_cells(),
            cell_options=options,
            spend_mode='bau_pct',
            has_heavy_up=True,
            shared_experiment_type=None,
        )
    )
    self.assertEqual(sim.cell_options, options)
    self.assertEqual(sim.spend_mode, 'bau_pct')

  @parameterized.named_parameters(
      ('empty_cells', dict(cells=()), 'at least one cell'),
      (
          'duplicate_cell_keys',
          dict(cells=(_simulator_cell(), _simulator_cell(se_abs=120.0))),
          'duplicate keys',
      ),
      ('bad_spend_mode', dict(spend_mode='percent'), 'spend_mode must be'),
      (
          'non_positive_spend_min',
          dict(spend_slider=_slider(minimum=0.0)),
          'spend_slider minimum',
      ),
      (
          'non_positive_cpic_min',
          dict(cpic_slider=_slider(minimum=-1.0)),
          'cpic_slider minimum',
      ),
      (
          'unexpected_cell_options_for_single_cell',
          dict(cell_options=(('cell_1', 'Treatment'),)),
          'must be empty',
      ),
      (
          'cell_options_missing_a_cell',
          dict(cells=_two_cells(), cell_options=(('cell_1', 'Treatment 1'),)),
          'must match unique cells',
      ),
      (
          'cell_options_duplicate_cell',
          dict(
              cells=_two_cells(),
              cell_options=(('cell_1', 'A'), ('cell_1', 'B')),
          ),
          'must match unique cells',
      ),
      (
          'cell_options_unknown_cell',
          dict(
              cells=_two_cells(),
              cell_options=(
                  ('cell_1', 'A'),
                  ('cell_2', 'B'),
                  ('cell_3', 'C'),
              ),
          ),
          'must match unique cells',
      ),
      (
          'blank_cell_option_label',
          dict(
              cells=_two_cells(),
              cell_options=(('cell_1', 'Treatment 1'), ('cell_2', ' ')),
          ),
          'labels must be non-blank',
      ),
      (
          'bau_pct_without_bau_spend',
          dict(
              spend_mode='bau_pct',
              cells=(_simulator_cell(bau_spend=None),),
              shared_experiment_type=_GO_DARK,
              has_go_dark=True,
          ),
          'requires bau_spend',
      ),
      (
          'bau_pct_for_holdback',
          dict(spend_mode='bau_pct'),
          'invalid for HOLDBACK',
      ),
      (
          'unknown_selected_design',
          dict(selected_design_id='missing'),
          'not found in cells',
      ),
      ('zero_planning_cpic', dict(planning_cpic=0.0), 'planning_cpic'),
      ('alpha_out_of_range', dict(initial_alpha=1.0), 'initial_alpha'),
      ('nan_alpha', dict(initial_alpha=math.nan), 'initial_alpha'),
      ('alpha_not_in_options', dict(initial_alpha=0.15), 'in alpha_options'),
      ('empty_alpha_options', dict(alpha_options=()), 'non-empty'),
      (
          'alpha_option_out_of_range',
          dict(alpha_options=(0.1, 1.5)),
          'non-empty values',
      ),
      (
          'nan_alpha_option',
          dict(alpha_options=(math.nan, 0.1)),
          'non-empty values',
      ),
      (
          'unsorted_alpha_options',
          dict(alpha_options=(0.2, 0.1, 0.05)),
          'strictly increasing',
      ),
      (
          'duplicate_alpha_options',
          dict(alpha_options=(0.05, 0.1, 0.1)),
          'strictly increasing',
      ),
      (
          'inverted_bell_domain',
          dict(bell_x_domain=(10.0, -10.0)),
          'bell_x_domain',
      ),
      (
          'equal_bell_domain',
          dict(bell_x_domain=(10.0, 10.0)),
          'bell_x_domain',
      ),
      (
          'nan_bell_domain',
          dict(bell_x_domain=(-10.0, math.nan)),
          'bell_x_domain',
      ),
      (
          'test_type_not_enum',
          dict(initial_test_type='TWO_SIDED'),
          'must be a TestType',
      ),
      (
          'experiment_type_not_enum',
          dict(shared_experiment_type='HOLDBACK'),
          'must be an ExperimentType',
      ),
      (
          'heavy_up_without_has_heavy_up',
          dict(shared_experiment_type=_HEAVY_UP),
          'contradicts',
      ),
      ('holdback_with_has_heavy_up', dict(has_heavy_up=True), 'contradicts'),
      (
          'go_dark_with_has_heavy_up',
          dict(shared_experiment_type=_GO_DARK, has_heavy_up=True),
          'contradicts',
      ),
      (
          'go_dark_without_has_go_dark',
          dict(shared_experiment_type=_GO_DARK),
          'has_go_dark=False contradicts',
      ),
      (
          'holdback_with_has_go_dark',
          dict(has_go_dark=True),
          'has_go_dark=True contradicts',
      ),
  )
  def test_power_simulator_invalid_raises(
      self, overrides: dict[str, Any], message: str
  ):
    with self.assertRaisesRegex(ValueError, message):
      report_data.PowerSimulator(**_simulator_kwargs(**overrides))

  def test_single_cell_holdback_defaults_and_exact_values(self):
    design_set = report_test_utils.make_design_set(n_candidates=2)
    _, first = report_test_utils.first_design(design_set)
    goals = report_data.default_goals(first, report_data.DesignGoals())
    summaries = report_data.design_summaries(design_set, goals)

    sim = report_data.power_simulator(design_set, summaries, goals)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.selected_design_id, summaries[0].design_id)
    self.assertEqual(sim.cell_options, ())
    self.assertEqual(sim.spend_mode, 'currency')
    self.assertEqual(
        sim.spend_slider,
        report_data.SliderRange(
            minimum=2_400.0, maximum=36_000.0, step=120.0, initial=12_000.0
        ),
    )
    self.assertEqual(
        sim.cpic_slider,
        report_data.SliderRange(
            minimum=0.2, maximum=3.0, step=0.02, initial=1.0
        ),
    )
    self.assertAlmostEqual(sim.planning_cpic, 1.0)
    self.assertFalse(sim.cpic_is_user_goal)
    self.assertEqual(sim.initial_test_type, api.TestType.TWO_SIDED)
    self.assertEqual(sim.initial_alpha, 0.1)
    self.assertEqual(sim.alpha_options, (0.05, 0.1, 0.2))
    self.assertFalse(sim.has_heavy_up)
    self.assertEqual(sim.shared_experiment_type, _HOLDBACK)

    # Exact normal SE at alpha=0.1 two-sided (z_crit=1.6448536) + power=0.8
    # (z_power=0.8416212) -> z_sum=2.48647486.
    self.assertLen(sim.cells, 2)
    c0, c1 = sim.cells
    self.assertAlmostEqual(c0.se_abs, 3_217.406348, places=5)
    self.assertIsNotNone(c0.treatment_conversions)
    assert c0.treatment_conversions is not None
    self.assertAlmostEqual(c0.treatment_conversions, 533_333.333333, places=4)
    self.assertIsNone(c0.bau_spend)
    self.assertIsNone(c0.max_bau_pct)
    self.assertAlmostEqual(c1.se_abs, 4_222.845832, places=5)
    # bell_x_domain uses max_se (c1) and max_base_spend (12,000 from slider).
    self.assertAlmostEqual(sim.bell_x_domain[0], -14_779.960410, places=4)
    self.assertAlmostEqual(sim.bell_x_domain[1], 36_379.960410, places=4)

  def test_explicit_user_cpic_and_non_first_ranked_winner(self):
    design_set = report_test_utils.make_design_set(n_candidates=2)
    # Make cand0001 win by setting cand0000's MDE above the goal.
    did0, d0 = report_test_utils.first_design(design_set)
    updated_d0 = dataclasses.replace(
        d0,
        designs={
            'cell_1': dataclasses.replace(
                d0.designs['cell_1'], minimum_detectable_effect=0.05
            )
        },
    )
    design_set = dataclasses.replace(
        design_set, designs={**design_set.designs, did0: updated_d0}
    )
    goals = report_data.DesignGoals(
        target_mde=0.03, target_budget=30_000.0, target_cpic=2.5
    )
    summaries = report_data.design_summaries(design_set, goals)
    self.assertTrue(summaries[0].design_id.startswith('cand0001'))

    sim = report_data.power_simulator(design_set, summaries, goals)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.selected_design_id, summaries[0].design_id)
    self.assertTrue(sim.cpic_is_user_goal)
    self.assertAlmostEqual(sim.planning_cpic, 2.5)
    self.assertEqual(
        sim.cpic_slider,
        report_data.SliderRange(
            minimum=0.5, maximum=7.5, step=0.05, initial=2.5
        ),
    )
    self.assertAlmostEqual(sim.spend_slider.initial, 30_000.0)

  def test_holdback_uses_cell_specific_budget(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[_HOLDBACK, _HOLDBACK],
        budgets={'cell_1': 9_000.0, 'cell_2': 15_000.0},
    )
    _, first = report_test_utils.first_design(design_set)
    goals = report_data.default_goals(first, report_data.DesignGoals())
    summaries = report_data.design_summaries(design_set, goals)

    sim = report_data.power_simulator(design_set, summaries, goals)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.spend_mode, 'currency')
    self.assertAlmostEqual(sim.spend_slider.initial, 9_000.0)
    self.assertLen(sim.cell_options, 2)

  @parameterized.named_parameters(
      ('full_pause', 3_150.0, 10.0, 100.0, 100.0),
      ('small_pause_lowers_min', 157.5, 5.0, 100.0, 5.0),
      ('over_bau_caps_initial', 5_000.0, 10.0, 100.0, 100.0),
  )
  def test_pure_go_dark_uses_bau_pct_slider(
      self,
      planned_budget: float,
      want_min: float,
      want_max: float,
      want_init: float,
  ):
    geos = report_test_utils.locations(6)
    data = report_test_utils.make_data(geos, include_metrics=True)
    # Treatment geos 0 and 1 have daily spend 50 + 55 = 105 -> 30d BAU = 3,150.
    design = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:2]},
        experiment_types={'cell_1': _GO_DARK},
        budget=planned_budget,
        data=data,
    )
    design_set = api.DesignSet(
        designs={'d1': design},
        design_metrics=pd.DataFrame([{
            'design_id': 'd1',
            'cell': 'cell_1',
            'mde': 0.02,
            'mde_abs': 630.0,
        }]),
    )
    summaries = report_data.design_summaries(design_set)
    sim = report_data.power_simulator(design_set, summaries)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.spend_mode, 'bau_pct')
    self.assertEqual(
        sim.spend_slider,
        report_data.SliderRange(
            minimum=want_min, maximum=want_max, step=1.0, initial=want_init
        ),
    )
    self.assertIsNotNone(sim.cells[0].bau_spend)
    assert sim.cells[0].bau_spend is not None
    self.assertAlmostEqual(sim.cells[0].bau_spend, 3_150.0)
    self.assertEqual(sim.cells[0].max_bau_pct, 100.0)
    self.assertFalse(sim.has_heavy_up)
    self.assertEqual(sim.shared_experiment_type, _GO_DARK)
    # No target_cpic: falls back to first_currency_spend / first_mde_abs.
    self.assertFalse(sim.cpic_is_user_goal)
    self.assertAlmostEqual(
        sim.planning_cpic, (want_init / 100.0) * 3_150.0 / 630.0
    )

  @parameterized.named_parameters(
      ('ratio_1e16', 3.15e16),
      ('ratio_1e300', 3.15e300),
  )
  def test_extreme_heavy_up_ratio_never_raises(self, planned_budget: float):
    geos = report_test_utils.locations(6)
    data = report_test_utils.make_data(geos, include_metrics=True)
    design = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:2]},
        experiment_types={'cell_1': _HEAVY_UP},
        budget=planned_budget,
        data=data,
    )
    design_set = api.DesignSet(
        designs={'d1': design},
        design_metrics=pd.DataFrame([{
            'design_id': 'd1',
            'cell': 'cell_1',
            'mde': 0.02,
            'mde_abs': 1_000.0,
        }]),
    )
    # Planned spend is ~1e15 to 1e299 times BAU: the simulator either builds
    # a valid slider or is left out, but never raises.
    sim = report_data.power_simulator(
        design_set, report_data.design_summaries(design_set)
    )
    if sim is not None:
      slider = sim.spend_slider
      self.assertTrue(0 < slider.minimum <= slider.initial <= slider.maximum)
      self.assertLess(slider.maximum, math.inf)

  @parameterized.named_parameters(
      ('standard_heavy_up', 1_575.0, 5.0, 300.0, 1.0, 50.0),
      # 94.5 / 3,150 = 3% lowers the minimum below the usual 5%.
      ('small_heavy_up_lowers_min', 94.5, 3.0, 300.0, 1.0, 3.0),
      # No planned budget: the slider starts at 100% of BAU.
      ('zero_budget_starts_at_bau', 0.0, 5.0, 300.0, 1.0, 100.0),
      ('large_heavy_up_scales_max_and_step', 7_875.0, 6.0, 750.0, 2.0, 250.0),
  )
  def test_heavy_up_slider_bounds(
      self,
      planned_budget: float,
      want_min: float,
      want_max: float,
      want_step: float,
      want_init: float,
  ):
    geos = report_test_utils.locations(6)
    data = report_test_utils.make_data(geos, include_metrics=True)
    design = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:2]},
        experiment_types={'cell_1': _HEAVY_UP},
        budget=planned_budget,
        data=data,
    )
    design_set = api.DesignSet(
        designs={'d1': design},
        design_metrics=pd.DataFrame([{
            'design_id': 'd1',
            'cell': 'cell_1',
            'mde': 0.02,
            'mde_abs': 1_000.0,
        }]),
    )
    sim = report_data.power_simulator(
        design_set, report_data.design_summaries(design_set)
    )
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.spend_mode, 'bau_pct')
    self.assertEqual(
        sim.spend_slider,
        report_data.SliderRange(
            minimum=want_min,
            maximum=want_max,
            step=want_step,
            initial=want_init,
        ),
    )
    self.assertIsNone(sim.cells[0].max_bau_pct)
    self.assertTrue(sim.has_heavy_up)
    self.assertEqual(sim.shared_experiment_type, _HEAVY_UP)

  def test_multicell_go_dark_and_heavy_up(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, types=[_GO_DARK, _HEAVY_UP], include_metrics=True
    )
    goals = report_data.DesignGoals(target_cpic=6.5)
    summaries = report_data.design_summaries(design_set, goals)

    sim = report_data.power_simulator(design_set, summaries, goals)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.spend_mode, 'bau_pct')
    self.assertEqual(
        sim.cell_options,
        (
            ('cell_1', 'Treatment 1 · ads paused'),
            ('cell_2', 'Treatment 2 · spend increased'),
        ),
    )
    self.assertTrue(sim.has_heavy_up)
    self.assertTrue(sim.has_go_dark)
    self.assertIsNone(sim.shared_experiment_type)
    self.assertEqual(sim.cells[0].max_bau_pct, 100.0)
    self.assertIsNone(sim.cells[1].max_bau_pct)

    # BAU spend per cell comes from the candidate's own pretest data.
    first = design_set.designs[sim.cells[0].design_id]
    self.assertEqual(
        [c.bau_spend for c in sim.cells[:2]],
        [
            report_data.treatment_bau_spend(first, cell='cell_1'),
            report_data.treatment_bau_spend(first, cell='cell_2'),
        ],
    )

  @parameterized.named_parameters(
      # 30d BAU 3,150; 1,118.25 is 35.5% of it.
      ('heavy_up', _HEAVY_UP, 1_118.25, 5.0, 300.0, 35.5),
      # 1,559.25 is 49.5% of BAU paused.
      ('go_dark', _GO_DARK, 1_559.25, 10.0, 100.0, 49.5),
  )
  def test_fractional_plan_keeps_one_decimal_and_exact_spend(
      self,
      experiment_type: api.ExperimentType,
      planned_budget: float,
      want_min: float,
      want_max: float,
      want_init: float,
  ):
    geos = report_test_utils.locations(6)
    data = report_test_utils.make_data(geos, include_metrics=True)
    design = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:2]},
        experiment_types={'cell_1': experiment_type},
        budget=planned_budget,
        data=data,
    )
    design_set = api.DesignSet(
        designs={'d1': design},
        design_metrics=pd.DataFrame([{
            'design_id': 'd1',
            'cell': 'cell_1',
            'mde': 0.02,
            'mde_abs': 1_000.0,
        }]),
    )
    sim = report_data.power_simulator(
        design_set, report_data.design_summaries(design_set)
    )
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(
        sim.spend_slider,
        report_data.SliderRange(
            minimum=want_min, maximum=want_max, step=0.1, initial=want_init
        ),
    )
    # The opening spend is the exact planned budget, like conclusive_chance,
    # so the fallback iCPA is that budget over the MDE effect.
    self.assertAlmostEqual(
        sim.planning_cpic,
        round(planned_budget / 1_000.0, 2),
    )

  def test_go_dark_cap_sets_the_bell_domain_in_mixed_bau_pct(self):
    geos = report_test_utils.locations(12)
    data = report_test_utils.make_data(geos, cells=2, include_metrics=True)
    # cell_1 heavy-up: 30d BAU 3,150, planned 6,300 = 200%. cell_2 go-dark
    # over 6 geos: 30d BAU (60 + 65 + 70 + 75 + 80 + 85) x 30 = 13,050.
    design = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:2], 'cell_2': geos[2:8]},
        experiment_types={'cell_1': _HEAVY_UP, 'cell_2': _GO_DARK},
        budget=6_300.0,
        data=data,
    )
    design_set = api.DesignSet(
        designs={'d1': design},
        design_metrics=pd.DataFrame([
            {'design_id': 'd1', 'cell': c, 'mde': 0.02, 'mde_abs': 600.0}
            for c in ('cell_1', 'cell_2')
        ]),
    )
    sim = report_data.power_simulator(
        design_set, report_data.design_summaries(design_set)
    )
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.spend_mode, 'bau_pct')
    self.assertEqual(sim.spend_slider.initial, 200.0)
    # At 200%, the go-dark cell caps at 100% of its 13,050 BAU, which is the
    # largest base spend (not 26,100 uncapped, nor cell_1's 6,300).
    max_se = max(c.se_abs for c in sim.cells)
    self.assertAlmostEqual(
        sim.bell_x_domain[1],
        1.8 * 13_050.0 / sim.planning_cpic + 3.5 * max_se,
    )

  def test_candidate_without_bau_spend_falls_back_to_currency(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, types=[_HEAVY_UP], include_metrics=True
    )
    second = list(design_set.designs)[1]
    design_set.designs[second] = dataclasses.replace(
        design_set.designs[second], data=None
    )
    sim = report_data.power_simulator(
        design_set, report_data.design_summaries(design_set)
    )
    self.assertIsNotNone(sim)
    assert sim is not None
    # One candidate lacks pretest spend, so `% of BAU` can't apply to all.
    self.assertEqual(sim.spend_mode, 'currency')
    self.assertLen({c.design_id for c in sim.cells}, 2)

  @parameterized.named_parameters(
      ('mixed_holdback_and_heavy_up', [_HOLDBACK, _HEAVY_UP], True),
      ('go_dark_without_spend_data', [_GO_DARK], False),
  )
  def test_falls_back_to_currency_mode(
      self, experiment_types: list[api.ExperimentType], include_spend: bool
  ):
    design_set = report_test_utils.make_design_set(
        n_candidates=1, types=experiment_types, include_metrics=include_spend
    )
    summaries = report_data.design_summaries(design_set)
    sim = report_data.power_simulator(design_set, summaries)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.spend_mode, 'currency')

  def test_mixed_cell_labels_disambiguate_pill_names(self):
    geos = report_test_utils.locations(8)
    d1 = report_test_utils.make_design(geos, {'cell_1': geos[:2]})
    d2 = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:2], 'cell_2': geos[2:4]},
        experiment_types={'cell_1': _GO_DARK, 'cell_2': _HEAVY_UP},
    )
    design_set = api.DesignSet(
        designs={'d1': d1, 'd2': d2},
        design_metrics=pd.DataFrame([
            {
                'design_id': 'd1',
                'cell': 'cell_1',
                'mde': 0.02,
                'mde_abs': 500.0,
            },
            {
                'design_id': 'd2',
                'cell': 'cell_1',
                'mde': 0.03,
                'mde_abs': 600.0,
            },
            {
                'design_id': 'd2',
                'cell': 'cell_2',
                'mde': 0.03,
                'mde_abs': 600.0,
            },
        ]),
    )
    summaries = report_data.design_summaries(design_set)
    sim = report_data.power_simulator(design_set, summaries)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(
        sim.cell_options,
        (
            ('cell_1', 'Treatment 1'),
            ('cell_2', 'Treatment 2 · spend increased'),
        ),
    )

  @parameterized.named_parameters(
      (
          'custom_alpha_added',
          0.025,
          api.TestType.ONE_SIDED,
          0.025,
          (0.025, 0.05, 0.1, 0.2),
      ),
      (
          'near_standard_alpha_snaps',
          0.1 + 1e-12,
          api.TestType.TWO_SIDED,
          0.1,
          (0.05, 0.1, 0.2),
      ),
  )
  def test_alpha_options_and_test_type(
      self,
      alpha: float,
      test_type: api.TestType,
      want_alpha: float,
      want_options: tuple[float, ...],
  ):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    did, design = report_test_utils.first_design(design_set)
    updated = dataclasses.replace(
        design,
        design_config=dataclasses.replace(
            cast(api.DesignConfig, design.design_config),
            alpha=alpha,
            test_type=test_type,
        ),
    )
    design_set = dataclasses.replace(design_set, designs={did: updated})
    summaries = report_data.design_summaries(design_set)
    sim = report_data.power_simulator(design_set, summaries)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.initial_test_type, test_type)
    self.assertEqual(sim.initial_alpha, want_alpha)
    self.assertEqual(sim.alpha_options, want_options)

  @parameterized.named_parameters(
      (
          'second_custom_alpha_added',
          (0.1, 0.025),
          0.1,
          (0.025, 0.05, 0.1, 0.2),
      ),
      (
          'shared_custom_alpha_once',
          (0.025, 0.025),
          0.025,
          (0.025, 0.05, 0.1, 0.2),
      ),
      (
          'near_duplicate_merges',
          (0.025, 0.025 + 1e-12),
          0.025,
          (0.025, 0.05, 0.1, 0.2),
      ),
      ('near_standard_snaps', (0.1, 0.05 + 1e-12), 0.1, (0.05, 0.1, 0.2)),
  )
  def test_alpha_options_cover_every_candidate(
      self,
      alphas: tuple[float, float],
      want_initial: float,
      want_options: tuple[float, ...],
  ):
    design_set = report_test_utils.make_design_set(n_candidates=2)
    design_set = dataclasses.replace(
        design_set,
        designs={
            did: dataclasses.replace(
                design,
                design_config=dataclasses.replace(
                    cast(api.DesignConfig, design.design_config), alpha=alpha
                ),
            )
            for (did, design), alpha in zip(design_set.designs.items(), alphas)
        },
    )
    summaries = report_data.design_summaries(design_set)
    sim = report_data.power_simulator(design_set, summaries)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.selected_design_id, next(iter(design_set.designs)))
    self.assertEqual(sim.initial_alpha, want_initial)
    self.assertEqual(sim.alpha_options, want_options)

  def test_none_design_config_and_non_finite_mde(self):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    did, design = report_test_utils.first_design(design_set)
    updated = dataclasses.replace(
        design,
        design_config=None,
        designs={
            'cell_1': dataclasses.replace(
                design.designs['cell_1'], minimum_detectable_effect=math.nan
            )
        },
    )
    design_set = dataclasses.replace(design_set, designs={did: updated})
    summaries = report_data.design_summaries(design_set)
    sim = report_data.power_simulator(design_set, summaries)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.initial_test_type, api.TestType.TWO_SIDED)
    self.assertEqual(sim.initial_alpha, 0.1)
    self.assertIsNone(sim.cells[0].treatment_conversions)

  @parameterized.named_parameters(
      ('zero_mde_abs', 0.0),
      ('nan_mde_abs', math.nan),
      ('inf_mde_abs', math.inf),
  )
  def test_unusable_mde_abs_returns_none(self, bad_mde_abs: float):
    design_set = report_test_utils.with_metric(
        report_test_utils.make_design_set(n_candidates=1),
        'cell_1',
        'mde_abs',
        bad_mde_abs,
    )
    summaries = report_data.design_summaries(design_set)
    self.assertIsNone(report_data.power_simulator(design_set, summaries))

  def test_empty_summaries_returns_none(self):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    self.assertIsNone(report_data.power_simulator(design_set, ()))

  def test_multicell_holdback_uses_cell_cpic_matching_conclusive_chance(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=1,
        types=[_HOLDBACK, _HOLDBACK],
        budgets={'cell_1': 12_000.0, 'cell_2': 12_000.0},
        cpics={'cell_1': 3.0, 'cell_2': 1.0},
    )
    _, first = report_test_utils.first_design(design_set)
    goals = report_data.default_goals(first, report_data.DesignGoals())
    self.assertEqual(goals.target_cpic, 1.0)
    self.assertTrue(goals.cpic_from_design)
    summaries = report_data.design_summaries(design_set, goals)

    sim = report_data.power_simulator(design_set, summaries, goals)
    self.assertIsNotNone(sim)
    assert sim is not None
    # Matches _holdback_cpics['cell_1'] = 3.0 and uses exact division (no
    # 0.6000000000000001 float drift).
    self.assertEqual(sim.planning_cpic, 3.0)
    self.assertFalse(sim.cpic_is_user_goal)
    self.assertEqual(sim.cpic_slider.minimum, 0.6)
    self.assertEqual(sim.cpic_slider.step, 0.06)

  def test_partial_invalid_candidate_cell_skips_whole_candidate(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, types=[_HOLDBACK, _HOLDBACK]
    )
    metrics = cast(pd.DataFrame, design_set.design_metrics).copy()
    mask = (metrics['design_id'].str.startswith('cand0000')) & (
        metrics['cell'] == 'cell_1'
    )
    metrics.loc[mask, 'mde_abs'] = 0.0
    design_set = dataclasses.replace(design_set, design_metrics=metrics)
    summaries = report_data.design_summaries(design_set)

    sim = report_data.power_simulator(design_set, summaries)
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertTrue(sim.selected_design_id.startswith('cand0001'))
    self.assertEqual(
        {(c.design_id, c.cell) for c in sim.cells},
        {
            (sim.selected_design_id, 'cell_1'),
            (sim.selected_design_id, 'cell_2'),
        },
    )

  def test_mixed_go_dark_caps_initial_bau_pct(self):
    geos = report_test_utils.locations(8)
    data = report_test_utils.make_data(geos, cells=2, include_metrics=True)
    # cell_1 (GO_DARK) has 30d BAU 3,150; budget=10,000 exceeds 200% of BAU.
    design = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:2], 'cell_2': geos[2:4]},
        experiment_types={'cell_1': _GO_DARK, 'cell_2': _HEAVY_UP},
        budget=10_000.0,
        data=data,
    )
    design_set = api.DesignSet(
        designs={'d1': design},
        design_metrics=pd.DataFrame([
            {
                'design_id': 'd1',
                'cell': 'cell_1',
                'mde': 0.02,
                'mde_abs': 600.0,
            },
            {
                'design_id': 'd1',
                'cell': 'cell_2',
                'mde': 0.02,
                'mde_abs': 600.0,
            },
        ]),
    )
    sim = report_data.power_simulator(
        design_set, report_data.design_summaries(design_set)
    )
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.spend_mode, 'bau_pct')
    # cell_2 (heavy-up, 30d BAU 3,750) plans 10,000 / 3,750 = 267%, so the
    # max scales to 3 x 267 = 800 with 3-point steps aligned on initial 100.
    self.assertEqual(
        sim.spend_slider,
        report_data.SliderRange(
            minimum=7.0, maximum=802.0, step=3.0, initial=100.0
        ),
    )

  def test_currency_bell_domain_ignores_unreachable_candidate_budget(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=12_000.0
    )
    ids = list(design_set.designs)
    d1 = design_set.designs[ids[1]]
    design_set.designs[ids[1]] = dataclasses.replace(
        d1,
        designs={
            'cell_1': dataclasses.replace(
                d1.designs['cell_1'], budget=300_000.0
            )
        },
    )
    goals = report_data.DesignGoals(target_budget=12_000.0, target_cpic=1.0)
    summaries = report_data.design_summaries(design_set, goals)
    sim = report_data.power_simulator(design_set, summaries, goals)
    self.assertIsNotNone(sim)
    assert sim is not None
    # Scales from spend_slider.initial (12,000), not candidate 2's 300,000.
    self.assertAlmostEqual(sim.bell_x_domain[1], 36_379.960410, places=4)

  def test_user_cpic_finer_than_step_stays_on_slider_grid(self):
    design_set = report_test_utils.make_design_set(n_candidates=1)
    goals = report_data.DesignGoals(target_budget=12_000.0, target_cpic=1.004)
    summaries = report_data.design_summaries(design_set, goals)
    sim = report_data.power_simulator(design_set, summaries, goals)
    self.assertIsNotNone(sim)
    assert sim is not None
    # 1.004 has 3 decimals but the 0.02 step only 2: the bounds keep 3, so
    # the initial value sits exactly 40 steps above the minimum.
    self.assertEqual(
        sim.cpic_slider,
        report_data.SliderRange(
            minimum=0.204, maximum=3.004, step=0.02, initial=1.004
        ),
    )

  def test_spend_fallback_never_borrows_another_candidates_budget(self):
    design_set = report_test_utils.make_design_set(
        n_candidates=2, target_budget=None
    )
    did0, d0 = report_test_utils.first_design(design_set)
    design_set.designs[did0] = dataclasses.replace(
        d0,
        designs={
            'cell_1': dataclasses.replace(d0.designs['cell_1'], budget=0.0)
        },
    )
    goals = report_data.DesignGoals(target_cpic=1.0)
    # Put the zero-budget candidate first, as if it had ranked best.
    summaries = sorted(
        report_data.design_summaries(design_set, goals),
        key=lambda summary: summary.design_id != did0,
    )
    # The selected candidate has no usable spend; the second candidate's
    # budget must not stand in for it.
    self.assertIsNone(report_data.power_simulator(design_set, summaries, goals))

  def test_implied_cpic_fallback_without_goal_or_design_cpic(self):
    geos = report_test_utils.locations(6)
    # Heavy-up without pretest spend data: currency mode, no holdback iCPA.
    design = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:2]},
        experiment_types={'cell_1': _HEAVY_UP},
        budget=1_102.5,
    )
    design_set = api.DesignSet(
        designs={'d1': design},
        design_metrics=pd.DataFrame([{
            'design_id': 'd1',
            'cell': 'cell_1',
            'mde': 0.02,
            'mde_abs': 2_854.0,
        }]),
    )
    sim = report_data.power_simulator(
        design_set, report_data.design_summaries(design_set)
    )
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.spend_mode, 'currency')
    self.assertFalse(sim.cpic_is_user_goal)
    # 1,102.5 / 2,854 = 0.3863, rounded to 2 iCPA digits.
    self.assertEqual(sim.planning_cpic, 0.39)
    self.assertEqual(
        sim.cpic_slider,
        report_data.SliderRange(
            minimum=0.078, maximum=1.166, step=0.008, initial=0.39
        ),
    )

  def test_fallback_cpic_rounds_cleanly_for_slider_readout(self):
    geos = report_test_utils.locations(6)
    data = report_test_utils.make_data(geos, include_metrics=True)
    # 30d BAU = 3,150; 35% heavy-up = 1,102.5; 1,102.5 / 2,854 = 0.3862999...
    design = report_test_utils.make_design(
        geos,
        {'cell_1': geos[:2]},
        experiment_types={'cell_1': _HEAVY_UP},
        budget=1_102.5,
        data=data,
    )
    design_set = api.DesignSet(
        designs={'d1': design},
        design_metrics=pd.DataFrame([{
            'design_id': 'd1',
            'cell': 'cell_1',
            'mde': 0.02,
            'mde_abs': 2_854.0,
        }]),
    )
    sim = report_data.power_simulator(
        design_set, report_data.design_summaries(design_set)
    )
    self.assertIsNotNone(sim)
    assert sim is not None
    self.assertEqual(sim.planning_cpic, 0.39)
    self.assertEqual(
        sim.cpic_slider,
        report_data.SliderRange(
            minimum=0.078, maximum=1.166, step=0.008, initial=0.39
        ),
    )


if __name__ == '__main__':
  absltest.main()
