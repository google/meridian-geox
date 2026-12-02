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

import dataclasses
import math
from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
from meridian_geox import api
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils

_HOLDBACK, _GO_DARK, _HEAVY_UP = (
    api.ExperimentType.HOLDBACK,
    api.ExperimentType.GO_DARK,
    api.ExperimentType.HEAVY_UP,
)


class DesignGoalsTest(parameterized.TestCase):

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
    self.assertTrue(summaries[0].design_id.startswith('cand0000'))
    # A max MDE equal to the goal meets it.
    at_goal = report_data.DesignGoals(target_mde=0.015)
    summary = report_data.design_summaries(self.design_set, at_goal)[0]
    self.assertIs(summary.meets_mde, True)

  def test_no_goals(self):
    summaries = report_data.design_summaries(self.design_set)
    self.assertTrue(all(s.feasible for s in summaries))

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
    self.assertEqual(summary.holdback_spend, 0.0)


if __name__ == '__main__':
  absltest.main()
