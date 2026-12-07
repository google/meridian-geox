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
import itertools
import math
from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
from meridian_geox import api
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
import pandas as pd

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


class AnalysisDataTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.design = self._design()
    self.result = report_test_utils.make_analysis_result(self.design)
    self.metrics = self.result.results['cell_1']

  def _design(self, types=None, cells=1):
    geos = report_test_utils.locations(10)
    treatment = {
        f'cell_{c}': geos[2 * (c - 1): 2 * c] for c in range(1, cells + 1)
    }
    return report_test_utils.make_design(
        geos, treatment, experiment_types=types, target_budget=None
    )

  def test_window(self):
    window = report_data.analysis_window(self.result)
    self.assertTrue(window.complete)
    self.assertEqual(window.cooldown_days, 7)
    self.assertEqual(window.test_days, window.planned_days)
    self.assertEqual(window.test_end, window.planned_end)
    self.assertEqual(
        window.cooldown_start, window.planned_end + pd.Timedelta(days=1)
    )
    self.assertAlmostEqual(report_data.confidence_level(self.result), 0.9)

  @parameterized.parameters(
      (dict(), report_data.Verdict.YES),
      (dict(lift=100, half_width=400), report_data.Verdict.NO),
      (dict(lift=-1_000, half_width=100), report_data.Verdict.NO),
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

  def test_inconsistent_estimate_is_no(self):
    # Significant, but the point estimate lies outside its interval.
    bad = api.Estimate(10.0, 20.0, 30.0, 1.0, 0.01)
    result = dataclasses.replace(self.result, results={
        cell: dataclasses.replace(metrics, lift=bad)
        for cell, metrics in self.result.results.items()
    })
    (readout,) = report_data.cell_readouts(result)
    self.assertTrue(readout.significant)
    self.assertEqual(readout.verdict, report_data.Verdict.NO)

  def test_efficiency(self):
    (readout,) = report_data.cell_readouts(self.result)
    assert readout.efficiency is not None
    point, lower, upper = readout.efficiency
    self.assertAlmostEqual(point, 2.0)
    self.assertLess(lower, point)
    self.assertGreater(upper, point)
    self.assertEqual(readout.efficiency_value, point)
    (roas,) = report_data.cell_readouts(self.result, response_is_value=True)
    assert roas.efficiency is not None
    self.assertAlmostEqual(roas.efficiency[0], 0.5)
    assert readout.spend is not None
    self.assertAlmostEqual(readout.spend, 2_000.0)
    # A CI that reaches zero lift gives an unbounded iCPA.
    weak = report_test_utils.make_analysis_result(
        self.design, lift=100, half_width=400
    )
    (weak_readout,) = report_data.cell_readouts(weak)
    assert weak_readout.efficiency is not None
    self.assertTrue(math.isinf(weak_readout.efficiency[2]))
    self.assertIsNone(weak_readout.efficiency_value)

  @parameterized.parameters(
      (0.5, 0.3, 0.7, True),
      (0.5, 0.7, 0.3, True),  # Flipped by a spend cut, not across zero.
      (5.0, 0.3, 0.7, False),
      (-1120.55, 1932.77, -3667.16, False),
      (0.0, -0.1, 0.1, False),
      (math.nan, 0.3, 0.7, False),
  )
  def test_icpd_usable(self, point, low, high, usable):
    icpd = api.Estimate(point, low, high, 1.0, 0.5)
    self.assertEqual(report_data.icpd_usable(icpd), usable)

  def test_unusable_icpd(self):
    no_spend = report_test_utils.make_analysis_result(self.design, icpd=None)
    degenerate = report_test_utils.with_degenerate_icpd(self.result)
    for result in (no_spend, degenerate):
      (readout,) = report_data.cell_readouts(result)
      self.assertIsNone(readout.efficiency)
      self.assertIsNone(readout.spend)

  def test_effect_split(self):
    (readout,) = report_data.cell_readouts(self.result)
    assert readout.split is not None
    (test_effect, lower, upper), cooldown_effect = readout.split
    self.assertAlmostEqual(test_effect, 1_000 * 30 / 37)
    self.assertAlmostEqual(cooldown_effect, 1_000 * 7 / 37)
    half_width = 400 * math.sqrt(30 / 37)
    assert lower is not None and upper is not None
    self.assertAlmostEqual(lower, test_effect - half_width)
    self.assertAlmostEqual(upper, test_effect + half_width)

  def test_execution_checks_holdback(self):
    data = report_test_utils.make_analysis_data(self.design)
    (check,) = report_data.execution_checks(self.result, data)
    self.assertTrue(check.has_spend)
    self.assertIsNone(check.planned_change)
    # A holdback without a planned change cannot be verified.
    self.assertIsNone(check.status)
    self.assertEqual(check.issue_geos, ())
    assert check.treatment_change is not None
    assert check.control_change is not None
    self.assertAlmostEqual(check.treatment_change, 0.5)
    self.assertAlmostEqual(check.control_change, 0.0)
    (check,) = report_data.execution_checks(self.result, None)
    self.assertFalse(check.has_spend)
    self.assertIsNone(check.status)

  def test_execution_checks_multicell(self):
    types = {
        'cell_1': api.ExperimentType.GO_DARK,
        'cell_2': api.ExperimentType.HEAVY_UP,
    }
    design = self._design(types, cells=2)
    result = report_test_utils.make_analysis_result(design)
    data = report_test_utils.make_analysis_data(design)
    checks = report_data.execution_checks(result, data)
    self.assertEqual([c.status for c in checks], [True, True])
    issue_geo = sorted(design.designs['cell_1'].treatment_geos)[0]
    bad = report_test_utils.make_analysis_data(
        design, spend_issue_geo=issue_geo
    )
    checks = report_data.execution_checks(result, bad)
    self.assertEqual(checks[0].issue_geos, (issue_geo,))
    self.assertEqual([c.status for c in checks], [False, True])
    # Seasonality: every geo spends 40% less during the test window; changes
    # are measured relative to the control geos, so both cells still match
    # their plans.
    in_test = data['date'] >= report_test_utils.PRETEST_START + pd.Timedelta(
        days=report_test_utils.PRETEST_DAYS
    )
    for column in ('spend_cell_1', 'spend_cell_2'):
      data.loc[in_test, column] *= 0.6
    checks = report_data.execution_checks(result, data)
    heavy_up = checks[1]
    # The raw changes are what the report shows.
    assert heavy_up.treatment_change is not None
    assert heavy_up.control_change is not None
    self.assertAlmostEqual(heavy_up.treatment_change, 0.2)
    self.assertAlmostEqual(heavy_up.control_change, -0.4)
    self.assertEqual([c.status for c in checks], [True, True])

  def test_daily_spend_by_group(self):
    design = self._design()
    result = report_test_utils.make_analysis_result(design)
    data = report_test_utils.make_analysis_data(design)
    frame = report_data.daily_spend_by_group(result, data, 'cell_1')
    self.assertEqual(set(frame['group']), {'Treatment', 'Control'})
    self.assertEqual(list(frame.columns), ['date', 'group', 'spend'])


if __name__ == '__main__':
  absltest.main()
