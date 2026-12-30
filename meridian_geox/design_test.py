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

import datetime
import itertools
import logging
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from meridian_geox import api
from meridian_geox import design
from meridian_geox import generate_candidates
from meridian_geox.methodology import registry
import numpy as np
import pandas as pd


class DesignTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='two_sided',
          test_type=api.TestType.TWO_SIDED,
      ),
      dict(
          testcase_name='one_sided',
          test_type=api.TestType.ONE_SIDED,
      ),
  )
  def test_tbr_random_design(self, test_type):
    # Create dummy data with 20 locations and 30 days.
    dates = pd.date_range(start='2023-01-01', periods=30)
    locations = [f'geo_{i}' for i in range(20)]
    data_list = []

    for date, loc in itertools.product(dates, locations):
      # Use deterministic data to avoid flakiness in A/A tests.
      # All geos behave identically over time.
      val = 100.0 + (date.day % 7) * 5.0
      data_list.append({
          api.DATE: date,
          api.LOCATION: loc,
          api.CONVERSIONS: val,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        methodology=api.Methodology.TBR,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        n_candidates=10,
        n_ranked_candidates=5,
        design_output_count=2,
        seed=42,
        test_type=test_type,
    )

    constraints = api.Constraints()

    result = design.run_design(data, design_config, constraints)

    self.assertIsInstance(result, api.DesignSet)
    self.assertNotEmpty(result.designs)
    self.assertLessEqual(len(result.designs), 2)

    for _, design_obj in result.designs.items():
      self.assertIsInstance(design_obj, api.Design)

      self.assertIn('cell_1', design_obj.designs)
      treatment_geos = design_obj.designs['cell_1'].treatment_geos
      self.assertNotEmpty(treatment_geos)
      self.assertNotEmpty(design_obj.control_geos)

      # Check treatment and control are disjoint.
      self.assertTrue(treatment_geos.isdisjoint(design_obj.control_geos))

      # Check that union of treatment and control is subset of all locations.
      all_design_geos = treatment_geos.union(design_obj.control_geos)
      self.assertTrue(all_design_geos.issubset(set(locations)))

    self.assertFalse(result.design_metrics.empty)
    self.assertIn('mde', result.design_metrics.columns)
    columns_list = list(result.design_metrics.columns)
    mde_idx = columns_list.index('mde')
    mde_abs_idx = columns_list.index('mde_abs')
    self.assertEqual(mde_abs_idx, mde_idx + 1)
    self.assertIn('p_value (AA)', result.design_metrics.columns)
    self.assertIn('cell', result.design_metrics.columns)
    self.assertIn('design_methodology', result.design_metrics.columns)
    self.assertIn('treatment_conversions_pct', result.design_metrics.columns)
    self.assertIn('treatment_geo_count', result.design_metrics.columns)
    self.assertIn('design_implied_cpic', result.design_metrics.columns)
    self.assertTrue(
        (result.design_metrics['treatment_conversions_pct'] >= 0.0).all()
        and (result.design_metrics['treatment_conversions_pct'] <= 100.0).all()
    )
    self.assertTrue((result.design_metrics['cell'] == 'cell_1').all())
    self.assertTrue(
        (result.design_metrics['design_methodology'] == 'RANDOM-TBR').all()
    )

  def test_random_design_min_geos_requirement(self):
    dates = pd.date_range(start='2023-01-01', periods=6)
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
    )
    constraints = api.Constraints(budget_constraint=api.Budget(budget=1000.0))

    # 3 geos: 2 treatment + 2 control = 4 required for RANDOM.
    locations = ['geo_1', 'geo_2', 'geo_3']
    data_list = []
    for d, l in itertools.product(dates, locations):
      data_list.append({api.DATE: d, api.LOCATION: l, api.CONVERSIONS: 10.0})
    data_3 = pd.DataFrame(data_list)
    with self.assertRaisesRegex(ValueError, 'Not enough geos.'):
      design.run_design(
          data_3,
          design_config,
          constraints,
      )

  def test_random_design_returns_distinct_designs(self):
    dates = pd.date_range(start='2023-01-01', periods=30)
    locations = [f'geo_{i}' for i in range(8)]
    data = pd.DataFrame([
        {
            api.DATE: date,
            api.LOCATION: loc,
            api.CONVERSIONS: 100.0 + (date.day % 7) * 5.0,
        }
        for date, loc in itertools.product(dates, locations)
    ])
    # 8 geos with the default max_conversions_percent give C(8, 2) = 28
    # candidate designs, far fewer than n_candidates.
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        n_candidates=1000,
        design_output_count=10,
        seed=42,
    )

    result = design.run_design(data, design_config, api.Constraints())

    treatment_sets = [
        frozenset(design_obj.designs['cell_1'].treatment_geos)
        for design_obj in result.designs.values()
    ]
    self.assertLen(treatment_sets, 10)
    self.assertLen(set(treatment_sets), 10)

  def test_random_design_raises_with_single_candidate(self):
    dates = pd.date_range(start='2023-01-01', periods=30)
    locations = [f'geo_{i}' for i in range(6)]
    data = pd.DataFrame([
        {
            api.DATE: date,
            api.LOCATION: loc,
            api.CONVERSIONS: 100.0 + (date.day % 7) * 5.0,
        }
        for date, loc in itertools.product(dates, locations)
    ])
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        seed=42,
    )
    # 6 geos with max_conversions_percent=0.4 give 2 treated geos, and forcing
    # 4 geos to control leaves a single candidate.
    constraints = api.Constraints(
        max_conversions_percent=0.4,
        included_control_geos={'geo_2', 'geo_3', 'geo_4', 'geo_5'},
    )

    with self.assertRaisesRegex(
        ValueError, 'At least 2 distinct valid candidates'
    ):
      design.run_design(data, design_config, constraints)

  def test_design_small_n_geos(self):
    # 6 geos.
    dates = pd.date_range(start='2023-01-01', periods=10)
    locations = [f'geo_{i}' for i in range(6)]
    data_list = []
    for d, l in itertools.product(dates, locations):
      data_list.append({
          api.DATE: d,
          api.LOCATION: l,
          api.CONVERSIONS: float((d - dates[0]).days + 1) * 10.0,
      })
    data = pd.DataFrame(data_list)
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        experiment_types=api.ExperimentType.HOLDBACK,
        n_candidates=5,
    )
    constraints = api.Constraints(
        max_conversions_percent=0.4,
        budget_constraint=api.Budget(budget=1000.0),
    )

    result = design.run_design(data, design_config, constraints)

    for _, design_obj in result.designs.items():
      # n_treated should be at least 2 and at most n_geos - 2.
      # With 6 geos and
      # max_conversions_percent=0.4, 0.4 * 6 = 2.4 -> 2 treated, 4 control.
      t_geos = design_obj.designs['cell_1'].treatment_geos
      c_geos = design_obj.control_geos
      self.assertLen(t_geos, 2)
      self.assertLen(c_geos, 4)

  def test_design_excluded_geos(self):
    dates = pd.date_range(start='2023-01-01', periods=30)
    locations = [f'geo_{i}' for i in range(10)]
    data_list = []
    for date, loc in itertools.product(dates, locations):
      data_list.append({
          api.DATE: date,
          api.LOCATION: loc,
          api.CONVERSIONS: float((date - dates[0]).days + 1) * 100.0,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        n_candidates=10,
    )
    constraints = api.Constraints(
        excluded_geos={'geo_1'},
        max_conversions_percent=0.4,
        budget_constraint=api.Budget(budget=1000.0),
    )

    result = design.run_design(data, design_config, constraints)

    for _, design_obj in result.designs.items():
      # geo_1 should not be in treatment or control.
      self.assertNotIn('geo_1', design_obj.designs['cell_1'].treatment_geos)
      self.assertNotIn('geo_1', design_obj.control_geos)
      # geo_1 should be in excluded_geos.
      self.assertIn('geo_1', design_obj.excluded_geos)

  @mock.patch(
      'meridian_geox.data_quality.data_quality.check_design_data_quality'
  )
  def test_excluded_geos_removed_before_data_quality(
      self, mock_check_design_data_quality
  ):
    def side_effect(passed_data, design_config, quality_check_config):
      del design_config, quality_check_config
      self.assertNotIn('geo_6', passed_data[api.LOCATION].unique())
      raise ValueError('Short-circuit')

    mock_check_design_data_quality.side_effect = side_effect

    dates = pd.date_range(start='2023-01-01', periods=10)
    locations = ['geo_1', 'geo_2', 'geo_3', 'geo_4', 'geo_5', 'geo_6']
    data_list = []
    for date, loc in itertools.product(dates, locations):
      data_list.append({
          api.DATE: date,
          api.LOCATION: loc,
          api.CONVERSIONS: 100.0,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        n_candidates=5,
    )
    constraints = api.Constraints(
        excluded_geos={'geo_6'},
        max_conversions_percent=0.45,
        budget_constraint=api.Budget(budget=1000.0),
    )
    with self.assertRaisesRegex(ValueError, 'Short-circuit'):
      design.run_design(data, design_config, constraints)

  @mock.patch(
      'meridian_geox.data_quality.data_quality.check_design_data_quality'
  )
  def test_excluded_dates_removed_before_data_quality(
      self, mock_check_design_data_quality
  ):
    exclude_date = pd.Timestamp('2023-01-01')

    def side_effect(passed_data, design_config, quality_check_config):
      del design_config, quality_check_config
      self.assertNotIn(exclude_date, passed_data[api.DATE].unique())
      raise ValueError('Short-circuit')

    mock_check_design_data_quality.side_effect = side_effect

    dates = pd.date_range(start='2023-01-01', periods=15)
    locations = ['geo_1', 'geo_2', 'geo_3', 'geo_4', 'geo_5']
    data_list = []
    for date, loc in itertools.product(dates, locations):
      data_list.append({
          api.DATE: date,
          api.LOCATION: loc,
          api.CONVERSIONS: 10.0,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        n_candidates=5,
    )
    constraints = api.Constraints(
        excluded_dates={exclude_date},
        max_conversions_percent=0.45,
        budget_constraint=api.Budget(budget=1000.0),
    )
    with self.assertRaisesRegex(ValueError, 'Short-circuit'):
      design.run_design(data, design_config, constraints)

  @mock.patch(
      'meridian_geox.data_quality.data_quality.check_design_data_quality'
  )
  def test_outlier_geos_removed_after_data_quality(
      self, mock_check_design_data_quality
  ):
    mock_check_design_data_quality.return_value = api.QualityCheckResult(
        quality_check_config=api.QualityCheckConfig(),
        quality_metrics=pd.DataFrame(),
        outlier_geos={'geo_5'},
    )

    dates = pd.date_range(start='2023-01-01', periods=15)
    locations = ['geo_1', 'geo_2', 'geo_3', 'geo_4', 'geo_5', 'geo_6']
    data_list = []
    for date, loc in itertools.product(dates, locations):
      data_list.append({
          api.DATE: date,
          api.LOCATION: loc,
          api.CONVERSIONS: float((date - dates[0]).days + 1) * 10.0,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        n_candidates=5,
    )
    constraints = api.Constraints(
        max_conversions_percent=0.45,
        budget_constraint=api.Budget(budget=1000.0),
    )
    result = design.run_design(data, design_config, constraints)

    self.assertNotIn('geo_5', constraints.excluded_geos)
    for _, design_obj in result.designs.items():
      self.assertIsNotNone(design_obj.constraints)
      assert design_obj.constraints is not None
      self.assertNotIn('geo_5', design_obj.constraints.excluded_geos)
      self.assertIn('geo_5', design_obj.excluded_geos)
      self.assertNotIn('geo_5', design_obj.control_geos)
      for cell_design in design_obj.designs.values():
        self.assertNotIn('geo_5', cell_design.treatment_geos)

  @mock.patch(
      'meridian_geox.data_quality.data_quality.check_design_data_quality'
  )
  def test_outlier_dates_removed_after_data_quality(
      self, mock_check_design_data_quality
  ):
    mock_check_design_data_quality.return_value = api.QualityCheckResult(
        quality_check_config=api.QualityCheckConfig(),
        quality_metrics=pd.DataFrame(),
        outlier_dates={pd.Timestamp('2023-01-05')},
    )

    dates = pd.date_range(start='2023-01-01', periods=15)
    locations = ['geo_1', 'geo_2', 'geo_3', 'geo_4', 'geo_5', 'geo_6']
    data_list = []
    for date, loc in itertools.product(dates, locations):
      data_list.append({
          api.DATE: date,
          api.LOCATION: loc,
          api.CONVERSIONS: float((date - dates[0]).days + 1) * 10.0,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        n_candidates=5,
    )
    constraints = api.Constraints(
        max_conversions_percent=0.45,
        budget_constraint=api.Budget(budget=1000.0),
    )
    result = design.run_design(data, design_config, constraints)

    self.assertNotIn(pd.Timestamp('2023-01-05'), constraints.excluded_dates)
    for _, design_obj in result.designs.items():
      self.assertIsNotNone(design_obj.constraints)
      assert design_obj.constraints is not None
      self.assertNotIn(
          pd.Timestamp('2023-01-05'), design_obj.constraints.excluded_dates
      )
      self.assertIn(pd.Timestamp('2023-01-05'), design_obj.excluded_dates)

  @parameterized.named_parameters(
      dict(
          testcase_name='random',
          rule=api.GeoAssignmentRule.RANDOM,
      ),
      dict(
          testcase_name='stratified_sampling',
          rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
      ),
  )
  def test_design_reproducibility(self, rule):
    dates = pd.date_range(start='2023-01-01', periods=30)
    locations = [f'geo_{i}' for i in range(10)]
    data_list = []
    for d, (i, l) in itertools.product(dates, enumerate(locations)):
      # Add deterministic variation to help with stratified sampling.
      val = 100.0 + i * 10.0 + (d.day % 7) * 5.0
      data_list.append({api.DATE: d, api.LOCATION: l, api.CONVERSIONS: val})
    data = pd.DataFrame(data_list)

    config1 = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        seed=42,
        n_candidates=20,
        n_ranked_candidates=10,
        geo_assignment_rule=rule,
    )
    config2 = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        seed=42,
        n_candidates=20,
        n_ranked_candidates=10,
        geo_assignment_rule=rule,
    )

    result1 = design.run_design(
        data,
        config1,
        api.Constraints(budget_constraint=api.Budget(budget=1000.0)),
    )
    result2 = design.run_design(
        data,
        config2,
        api.Constraints(budget_constraint=api.Budget(budget=1000.0)),
    )

    # Check that design metrics are identical.
    pd.testing.assert_frame_equal(
        result1.design_metrics.drop(columns=['design_id']),
        result2.design_metrics.drop(columns=['design_id']),
    )

  def test_design_metrics_multicell_rank_and_conversion(self):
    dates = pd.date_range(start='2023-01-01', periods=10)
    locations = [f'geo_{i}' for i in range(20)]
    data_list = []
    for date, loc in itertools.product(dates, locations):
      i = int(loc.split('_')[1])
      val = 100.0 + i * 10.0 + (date.day % 7) * 5.0
      data_list.append({
          api.DATE: date,
          api.LOCATION: loc,
          api.CONVERSIONS: val,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        cell_count=2,
        experiment_types={
            'cell_1': api.ExperimentType.HOLDBACK,
            'cell_2': api.ExperimentType.HOLDBACK,
        },
        methodology=api.Methodology.TBR,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        design_output_count=2,
        n_candidates=10,
        n_ranked_candidates=10,
        seed=42,
    )

    constraints = api.Constraints(
        max_conversions_percent=0.49,
        budget_constraint=api.Budget(budget=1000.0),
    )

    result = design.run_design(data, design_config, constraints)

    self.assertIn('treatment_conversions_pct', result.design_metrics.columns)

    self.assertTrue(
        (result.design_metrics['treatment_conversions_pct'] >= 0.0).all()
    )
    self.assertTrue(
        (result.design_metrics['treatment_conversions_pct'] <= 100.0).all()
    )

  def test_cluster_geos(self):
    training_period = [
        pd.Timestamp('2024-01-01'),
        pd.Timestamp('2024-01-02'),
        pd.Timestamp('2024-01-03'),
        pd.Timestamp('2024-01-04'),
        pd.Timestamp('2024-01-05'),
    ]
    # long format data.
    data_list = []
    for date in training_period:
      for i, geo in enumerate(['G0', 'G1', 'G2', 'G3']):
        val = [1.0, 1.0, 2.0, 2.0][i]
        data_list.append(
            {api.DATE: date, api.LOCATION: geo, api.CONVERSIONS: val}
        )
    conversions_data = pd.DataFrame(data_list)
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=1),
        experiment_types=api.ExperimentType.HOLDBACK,
        num_strata=2,
        k_means_iterations=10,
    )
    # Create selection_train data matching conversions_data
    # Shape should be (n_dates, n_geos) = (5, 4)
    selection_train_values = []
    for _ in range(5):
      selection_train_values.append([1.0, 1.0, 2.0, 2.0])
    selection_train = jnp.array(selection_train_values)

    key = jax.random.PRNGKey(42)
    processed_data = design.ProcessedData(
        selection_train=selection_train,
        selection_eval=jnp.array([]),
        estimation_train=jnp.array([]),
        estimation_eval=jnp.array([]),
        training_period=training_period,
        filtered_data=conversions_data,
    )
    result = generate_candidates.cluster_geos(
        processed_data, design_config, key
    )
    means = result.means
    labels = result.labels
    self.assertEqual(means.shape, (2, 5))
    self.assertEqual(labels.shape, (4,))
    self.assertContainsSubset(set(np.asarray(labels)), {0, 1})
    np.testing.assert_array_equal(labels, jnp.array([0, 0, 1, 1]))

  def test_design_included_control_geos(self):
    dates = pd.date_range(start='2023-01-01', periods=30)
    locations = [f'geo_{i}' for i in range(10)]
    data_list = []
    for d, l in itertools.product(dates, locations):
      data_list.append({
          api.DATE: d,
          api.LOCATION: l,
          api.CONVERSIONS: float((d - dates[0]).days + 1) * 100.0,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        n_candidates=10,
        seed=42,
    )
    # Force geo_0 and geo_1 to be in control.
    included_control = {'geo_0', 'geo_1'}
    constraints = api.Constraints(
        included_control_geos=included_control,
        max_conversions_percent=0.4,
        budget_constraint=api.Budget(budget=1000.0),
    )

    result = design.run_design(data, design_config, constraints)

    self.assertNotEmpty(result.designs)
    for _, design_obj in result.designs.items():
      for geo in included_control:
        self.assertIn(geo, design_obj.control_geos)
        self.assertNotIn(geo, design_obj.designs['cell_1'].treatment_geos)

  def test_design_max_conversions_percent(self):
    dates = pd.date_range(start='2023-01-01', periods=30)
    # 10 locations.
    # geo_0 has 60% of volume.
    # geo_1..9 share 40% of volume.
    data_list = []
    for d in dates:
      t = float((d - dates[0]).days + 1)
      data_list.append(
          {api.DATE: d, api.LOCATION: 'geo_0', api.CONVERSIONS: t * 60.0}
      )
      for i in range(1, 10):
        data_list.append({
            api.DATE: d,
            api.LOCATION: f'geo_{i}',
            api.CONVERSIONS: t * 40.0 / 9,
        })
    data = pd.DataFrame(data_list)

    # Max conversions percent = 0.4.
    # geo_0 (60%) must be excluded from treatment.
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        n_candidates=10,
        seed=42,
    )
    constraints = api.Constraints(
        max_conversions_percent=0.4,
        budget_constraint=api.Budget(budget=1000.0),
    )

    result = design.run_design(data, design_config, constraints)

    self.assertNotEmpty(result.designs)
    for _, design_obj in result.designs.items():
      self.assertNotIn('geo_0', design_obj.designs['cell_1'].treatment_geos)
      self.assertIn('geo_0', design_obj.control_geos)

  def test_filter_results_by_aa_test(self):
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        alpha=0.1,
        design_output_count=2,
    )
    # The expanded dimensions are required because we are dealing with a single
    # cell and the code is vectorized to handle multicell.
    scored_candidates = design.ScoredCandidates(
        candidates=jnp.array([[0, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0]]),
        mde_abs=jnp.array([1.0, 2.0, 3.0])[:, None],
        mde_pct=jnp.array([0.1, 0.2, 0.3])[:, None],
        p_values=jnp.array([0.05, 0.15, 0.2])[
            :, None
        ],  # Candidate 0 fails (p < alpha)
        r2_scores=jnp.array([0.9, 0.8, 0.7])[:, None],
        observed_conversions=jnp.zeros((3, 5))[:, None, :],
        counterfactual_conversions=jnp.zeros((3, 5))[:, None, :],
    )

    # p_values >= alpha (0.1).
    # 0.05 >= 0.1 -> False
    # 0.15 >= 0.1 -> True
    # 0.2 >= 0.1 -> True

    filtered_results = design._filter_results_by_aa_test(
        scored_candidates, design_config
    )

    self.assertLen(filtered_results.candidates, 2)
    np.testing.assert_array_equal(
        filtered_results.candidates, scored_candidates.candidates[1:]
    )
    np.testing.assert_array_equal(
        filtered_results.p_values, scored_candidates.p_values[1:]
    )

  def test_filter_results_by_aa_test_all_fail(self):
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        alpha=0.1,
    )
    # The expanded dimensions are required because we are dealing with a single
    # cell and the code is vectorized to handle multicell.
    scored_candidates = design.ScoredCandidates(
        candidates=jnp.array([[0, 0, 1, 1]]),
        mde_abs=jnp.array([1.0])[:, None],
        mde_pct=jnp.array([0.1])[:, None],
        p_values=jnp.array([0.05])[:, None],  # Fails (p < alpha)
        r2_scores=jnp.array([0.9])[:, None],
        observed_conversions=jnp.zeros((1, 5))[:, None, :],
        counterfactual_conversions=jnp.zeros((1, 5))[:, None, :],
    )

    with self.assertRaisesRegex(ValueError, 'No designs passed the A/A test'):
      design._filter_results_by_aa_test(scored_candidates, design_config)

  def test_filter_results_by_min_r2(self):
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        min_r2=0.8,
    )
    scored_candidates = design.ScoredCandidates(
        candidates=jnp.array([[0, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0]]),
        mde_abs=jnp.array([1.0, 2.0, 3.0])[:, None],
        mde_pct=jnp.array([0.1, 0.2, 0.3])[:, None],
        p_values=jnp.array([0.5, 0.5, 0.5])[:, None],
        r2_scores=jnp.array([0.9, 0.8, 0.7])[
            :, None
        ],  # Candidate 2 fails (r2 < min_r2)
        observed_conversions=jnp.zeros((3, 5))[:, None, :],
        counterfactual_conversions=jnp.zeros((3, 5))[:, None, :],
    )

    filtered_results = design._filter_results_by_min_r2(
        scored_candidates, design_config
    )

    self.assertLen(filtered_results.candidates, 2)
    np.testing.assert_array_equal(
        filtered_results.candidates, scored_candidates.candidates[:2]
    )
    np.testing.assert_array_equal(
        filtered_results.r2_scores, scored_candidates.r2_scores[:2]
    )

  def test_filter_results_by_min_r2_multicell(self):
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types={
            'cell_1': api.ExperimentType.HOLDBACK,
            'cell_2': api.ExperimentType.HOLDBACK,
        },
        cell_count=2,
        min_r2=0.8,
    )
    # Candidate 0: both cells pass (0.9, 0.85 >= 0.8).
    # Candidate 1: cell 1 passes (0.95), cell 2 fails (0.75 < 0.8)
    # -> candidate fails.
    # Candidate 2: both cells fail (0.7, 0.6 < 0.8) -> candidate fails.
    scored_candidates = design.ScoredCandidates(
        candidates=jnp.array([[0, 0, 1, 2], [0, 1, 2, 0], [1, 2, 0, 0]]),
        mde_abs=jnp.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
        mde_pct=jnp.array([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]]),
        p_values=jnp.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]),
        r2_scores=jnp.array([[0.9, 0.85], [0.95, 0.75], [0.7, 0.6]]),
        observed_conversions=jnp.zeros((3, 2, 5)),
        counterfactual_conversions=jnp.zeros((3, 2, 5)),
    )

    filtered_results = design._filter_results_by_min_r2(
        scored_candidates, design_config
    )

    self.assertLen(filtered_results.candidates, 1)
    np.testing.assert_array_equal(
        filtered_results.candidates, scored_candidates.candidates[:1]
    )
    np.testing.assert_array_equal(
        filtered_results.r2_scores, scored_candidates.r2_scores[:1]
    )

  def test_filter_results_by_min_r2_all_fail(self):
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        min_r2=0.8,
    )
    scored_candidates = design.ScoredCandidates(
        candidates=jnp.array([[0, 0, 1, 1]]),
        mde_abs=jnp.array([1.0])[:, None],
        mde_pct=jnp.array([0.1])[:, None],
        p_values=jnp.array([0.5])[:, None],
        r2_scores=jnp.array([0.7])[:, None],  # Fails (r2 < min_r2)
        observed_conversions=jnp.zeros((1, 5))[:, None, :],
        counterfactual_conversions=jnp.zeros((1, 5))[:, None, :],
    )

    with self.assertRaisesRegex(
        ValueError,
        r'No designs passed the min R2 check \(r2 >= 0.8\) \(cell_1: 0'
        r' passed\)\.',
    ):
      design._filter_results_by_min_r2(scored_candidates, design_config)

  def test_filter_results_by_min_r2_multicell_fail(self):
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types={
            'cell_1': api.ExperimentType.HOLDBACK,
            'cell_2': api.ExperimentType.HOLDBACK,
        },
        cell_count=2,
        min_r2=0.8,
    )
    scored_candidates = design.ScoredCandidates(
        candidates=jnp.array([[0, 0, 1, 1], [0, 1, 0, 1]]),
        mde_abs=jnp.array([[1.0, 1.0], [1.0, 1.0]]),
        mde_pct=jnp.array([[0.1, 0.1], [0.1, 0.1]]),
        p_values=jnp.array([[0.5, 0.5], [0.5, 0.5]]),
        r2_scores=jnp.array([
            [0.9, 0.7],
            [0.9, 0.6],
        ]),
        observed_conversions=jnp.zeros((2, 2, 5)),
        counterfactual_conversions=jnp.zeros((2, 2, 5)),
    )

    with self.assertRaisesRegex(
        ValueError,
        r'No designs passed the min R2 check \(r2 >= 0.8\) \(cell_1: 2 passed,'
        r' cell_2: 0 passed\)\.',
    ):
      design._filter_results_by_min_r2(scored_candidates, design_config)

  def test_design_json_serialization(self):
    constraints = api.Constraints(
        budget_constraint=api.Budget(budget=1000.0),
        excluded_dates={
            pd.Timestamp('2024-01-01'),
            pd.Timestamp('2024-01-02'),
        },
        max_conversions_percent=0.5,
    )
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types={
            'cell_1': api.ExperimentType.HOLDBACK,
            'cell_2': api.ExperimentType.GO_DARK,
        },
        alpha=0.05,
    )
    original_design = api.Design(
        designs={
            'cell_1': api.PerCellDesign(
                treatment_geos={'G1', 'G2'},
                minimum_detectable_effect=0.1,
                design_implied_cpic=100.0,
                p_value=0.5,
                budget=1000.0,
                counterfactual_conversions=pd.DataFrame({'cf': [1, 2]}),
            )
        },
        control_geos={'G3', 'G4'},
        excluded_geos={'G5'},
        design_config=design_config,
        constraints=constraints,
        geo_stratum_labels=jnp.array([0, 1, 0, 1, 2]),
        data=pd.DataFrame({
            api.DATE: [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-01-02')],
            api.LOCATION: ['G1', 'G2'],
            api.CONVERSIONS: [100.0, 110.0],
            api.SPEND: [50.0, 55.0],
        }),
    )

    json_str = original_design.export_to_json()
    loaded_design = api.Design.load_from_json(json_str)

    self.assertEqual(loaded_design.design_config, original_design.design_config)
    self.assertEqual(loaded_design.constraints, original_design.constraints)
    self.assertEqual(
        loaded_design.designs['cell_1'].treatment_geos,
        original_design.designs['cell_1'].treatment_geos,
    )
    self.assertEqual(loaded_design.control_geos, original_design.control_geos)
    self.assertEqual(loaded_design.excluded_geos, original_design.excluded_geos)
    self.assertEqual(
        loaded_design.designs['cell_1'].minimum_detectable_effect,
        original_design.designs['cell_1'].minimum_detectable_effect,
    )
    self.assertEqual(
        loaded_design.designs['cell_1'].p_value,
        original_design.designs['cell_1'].p_value,
    )
    self.assertEqual(
        loaded_design.designs['cell_1'].budget,
        original_design.designs['cell_1'].budget,
    )
    self.assertEqual(
        loaded_design.designs['cell_1'].design_implied_cpic,
        original_design.designs['cell_1'].design_implied_cpic,
    )

    np.testing.assert_array_equal(
        loaded_design.geo_stratum_labels, original_design.geo_stratum_labels
    )
    pd.testing.assert_frame_equal(loaded_design.data, original_design.data)
    self.assertIsNone(
        loaded_design.designs['cell_1'].counterfactual_conversions
    )

  def test_concat_design_reports(self):
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
    )
    constraints = api.Constraints()

    d1_id = 'd1'
    d1 = api.Design(
        designs={
            'cell_1': api.PerCellDesign(
                treatment_geos={'geo_1'},
                minimum_detectable_effect=0.8,
                design_implied_cpic=1.25,
                p_value=0.5,
                budget=1000.0,
            )
        },
        control_geos={'geo_2'},
        excluded_geos=set(),
        design_config=design_config,
        constraints=constraints,
    )
    ds1_metrics = pd.DataFrame([{
        'design_id': d1_id,
        'cell': 'cell_1',
        'mde': 0.8,
        'design_methodology': 'RANDOM-TBR',
    }])
    ds1 = api.DesignSet(
        designs={d1_id: d1},
        design_metrics=ds1_metrics,
    )

    d2_id = 'd2'
    d2 = api.Design(
        designs={
            'cell_1': api.PerCellDesign(
                treatment_geos={'geo_3'},
                minimum_detectable_effect=0.9,
                design_implied_cpic=1.11,
                p_value=0.5,
                budget=1000.0,
            )
        },
        control_geos={'geo_4'},
        excluded_geos=set(),
        design_config=design_config,
        constraints=constraints,
    )
    ds2_metrics = pd.DataFrame([{
        'design_id': d2_id,
        'cell': 'cell_1',
        'mde': 0.9,
        'design_methodology': 'RANDOM-TBR',
    }])
    ds2 = api.DesignSet(
        designs={d2_id: d2},
        design_metrics=ds2_metrics,
    )

    # Concatenate and keep top 1.
    result = design.concat_design_reports([ds1, ds2], design_output_count=1)

    self.assertLen(result.designs, 1)
    self.assertIn(d1_id, result.designs)
    self.assertEqual(result.design_metrics.iloc[0]['design_id'], d1_id)
    self.assertEqual(result.design_metrics.iloc[0]['mde'], 0.8)
    self.assertEqual(
        result.design_metrics.iloc[0]['design_methodology'], 'RANDOM-TBR'
    )

  def test_concat_design_reports_carries_quality_check_result(self):
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
    )
    constraints = api.Constraints()
    ds1_metrics = pd.DataFrame([{
        'design_id': 'd1',
        'cell': 'cell_1',
        'mde': 0.8,
        'design_methodology': 'RANDOM-TBR',
    }])
    q_result = api.QualityCheckResult(
        quality_check_config=api.QualityCheckConfig(),
        quality_metrics=pd.DataFrame(),
        outlier_geos={'geo_out'},
    )
    d1 = api.Design(
        designs={
            'cell_1': api.PerCellDesign(
                treatment_geos={'geo_1'},
                minimum_detectable_effect=0.8,
                design_implied_cpic=1.25,
                p_value=0.5,
                budget=1000.0,
            )
        },
        control_geos={'geo_2'},
        excluded_geos=set(),
        design_config=design_config,
        constraints=constraints,
        quality_check_result=q_result,
    )
    d2 = api.Design(
        designs={
            'cell_1': api.PerCellDesign(
                treatment_geos={'geo_1'},
                minimum_detectable_effect=0.8,
                design_implied_cpic=1.25,
                p_value=0.5,
                budget=1000.0,
            )
        },
        control_geos={'geo_2'},
        excluded_geos=set(),
        design_config=design_config,
        constraints=constraints,
        quality_check_result=None,
    )
    ds1 = api.DesignSet(
        designs={'d1': d1},
        design_metrics=ds1_metrics,
    )
    ds2_metrics = pd.DataFrame([{
        'design_id': 'd2',
        'cell': 'cell_1',
        'mde': 0.8,
        'design_methodology': 'RANDOM-TBR',
    }])
    ds2 = api.DesignSet(
        designs={'d2': d2},
        design_metrics=ds2_metrics,
    )
    result = design.concat_design_reports([ds2, ds1])
    self.assertEqual(result.designs['d1'].quality_check_result, q_result)
    self.assertIsNone(result.designs['d2'].quality_check_result)

  def test_compare_designs(self):
    data = pd.DataFrame()
    config1 = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        seed=42,
    )
    config2 = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        seed=43,
    )
    requirements = [(config1, api.Constraints()), (config2, api.Constraints())]

    d1_id = 'd1'
    d1 = api.Design(
        designs={
            'cell_1': api.PerCellDesign(
                treatment_geos={'geo_1'},
                minimum_detectable_effect=0.8,
                design_implied_cpic=1.25,
                p_value=0.5,
                budget=1000.0,
            )
        },
        control_geos={'geo_2'},
        excluded_geos=set(),
    )
    ds1_metrics = pd.DataFrame([{
        'design_id': d1_id,
        'cell': 'cell_1',
        'mde': 0.8,
        'design_methodology': 'RANDOM-TBR',
    }])
    ds1 = api.DesignSet(
        designs={d1_id: d1},
        design_metrics=ds1_metrics,
    )

    d2_id = 'd2'
    d2 = api.Design(
        designs={
            'cell_1': api.PerCellDesign(
                treatment_geos={'geo_3'},
                minimum_detectable_effect=0.7,
                design_implied_cpic=1.43,
                p_value=0.5,
                budget=1000.0,
            )
        },
        control_geos={'geo_4'},
        excluded_geos=set(),
    )
    ds2_metrics = pd.DataFrame([{
        'design_id': d2_id,
        'cell': 'cell_1',
        'mde': 0.7,
        'design_methodology': 'RANDOM-TBR',
    }])
    ds2 = api.DesignSet(
        designs={d2_id: d2},
        design_metrics=ds2_metrics,
    )

    with absltest.mock.patch.object(
        design, 'run_design', side_effect=[ds1, ds2]
    ) as mock_design:
      result = design.compare_designs(data, requirements, design_output_count=2)

    self.assertEqual(mock_design.call_count, 2)
    self.assertIsInstance(result, api.DesignSet)
    self.assertLen(result.designs, 2)
    self.assertLen(result.design_metrics, 2)
    # Check that they are sorted by mde (0.7 < 0.8).
    self.assertEqual(result.design_metrics.iloc[0]['design_id'], d2_id)
    self.assertEqual(result.design_metrics.iloc[0]['mde'], 0.7)
    self.assertEqual(result.design_metrics.iloc[1]['design_id'], d1_id)
    self.assertEqual(result.design_metrics.iloc[1]['mde'], 0.8)

  def test_compare_designs_skips_no_valid_candidates_error(self):
    config1 = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
    )
    config2 = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        geo_assignment_rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
    )
    ds2 = api.DesignSet(
        designs={
            'd2': api.Design(
                designs={
                    'cell_1': api.PerCellDesign(
                        treatment_geos={'geo_3'},
                        minimum_detectable_effect=0.7,
                        design_implied_cpic=1.43,
                        p_value=0.5,
                        budget=1000.0,
                    )
                },
                control_geos={'geo_4'},
                excluded_geos=set(),
            )
        },
        design_metrics=pd.DataFrame([{
            'design_id': 'd2',
            'cell': 'cell_1',
            'mde': 0.7,
            'design_methodology': 'STRATIFIED_SAMPLING-TBR',
        }]),
    )

    with (
        mock.patch.object(
            design,
            'run_design',
            side_effect=[api.NoValidCandidatesError('aa failed'), ds2],
        ) as mock_run,
        self.assertLogs(level='WARNING') as logs,
    ):
      result = design.compare_designs(
          pd.DataFrame(),
          [(config1, api.Constraints()), (config2, api.Constraints())],
      )

    self.assertEqual(mock_run.call_count, 2)
    self.assertEqual(list(result.designs), ['d2'])
    self.assertTrue(
        any(
            'Config 0 (RANDOM-TBR)' in msg and 'aa failed' in msg
            for msg in logs.output
        ),
        logs.output,
    )

  def test_compare_designs_all_no_valid_candidates_raises(self):
    requirements = [
        (
            api.DesignConfig(
                experiment_duration=datetime.timedelta(days=5),
                geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
            ),
            api.Constraints(),
        ),
        (
            api.DesignConfig(
                experiment_duration=datetime.timedelta(days=5),
                geo_assignment_rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
            ),
            api.Constraints(),
        ),
    ]
    with mock.patch.object(
        design,
        'run_design',
        side_effect=[
            api.NoValidCandidatesError('r2 failed'),
            api.NoValidCandidatesError('aa failed'),
        ],
    ):
      with self.assertRaisesRegex(
          api.NoValidCandidatesError,
          r'Config 0 \(RANDOM-TBR\): r2 failed; '
          r'Config 1 \(STRATIFIED_SAMPLING-TBR\): aa failed',
      ):
        design.compare_designs(pd.DataFrame(), requirements)

  def test_compare_designs_propagates_other_value_error(self):
    config = api.DesignConfig(experiment_duration=datetime.timedelta(days=5))
    with mock.patch.object(
        design,
        'run_design',
        side_effect=ValueError('Data validation failed: bad input'),
    ) as mock_run:
      with self.assertRaisesRegex(
          ValueError, 'Data validation failed: bad input'
      ) as ctx:
        design.compare_designs(
            pd.DataFrame(),
            [(config, api.Constraints()), (config, api.Constraints())],
        )

    self.assertIs(type(ctx.exception), ValueError)
    self.assertEqual(mock_run.call_count, 1)

  def test_compare_designs_empty_requirements_raises_value_error(self):
    with self.assertRaisesRegex(
        ValueError, 'No design sets to concatenate.'
    ) as ctx:
      design.compare_designs(pd.DataFrame(), [])
    self.assertIs(type(ctx.exception), ValueError)

  def test_filters_raise_no_valid_candidates_error(self):
    config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5), alpha=0.1, min_r2=0.8
    )

    def _scored(p_value: float, r2: float) -> design.ScoredCandidates:
      return design.ScoredCandidates(
          candidates=jnp.array([[0, 0, 1, 1]]),
          mde_abs=jnp.array([[1.0]]),
          mde_pct=jnp.array([[0.1]]),
          p_values=jnp.array([[p_value]]),
          r2_scores=jnp.array([[r2]]),
          observed_conversions=jnp.zeros((1, 1, 5)),
          counterfactual_conversions=jnp.zeros((1, 1, 5)),
      )

    with self.assertRaisesRegex(
        api.NoValidCandidatesError, 'No designs passed the A/A test'
    ):
      design._filter_results_by_aa_test(_scored(0.05, 0.9), config)
    with self.assertRaisesRegex(
        api.NoValidCandidatesError, 'No designs passed the min R2 check'
    ):
      design._filter_results_by_min_r2(_scored(0.5, 0.7), config)

  def test_run_and_compare_designs_no_valid_candidates_error(self):
    data = pd.DataFrame([
        {
            api.DATE: date,
            api.LOCATION: f'geo_{i}',
            api.CONVERSIONS: 100.0 + (date.day % 7) * 5.0,
        }
        for date, i in itertools.product(
            pd.date_range(start='2023-01-01', periods=10), range(6)
        )
    ])
    random_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        seed=42,
    )
    strat_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        geo_assignment_rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
        num_strata=2,
        n_candidates=5,
        max_candidate_generation_retries=1,
        seed=42,
    )
    single_candidate = api.Constraints(
        max_conversions_percent=0.4,
        included_control_geos={f'geo_{i}' for i in range(2, 6)},
    )
    cases = [
        (random_config, single_candidate, 'At least 2 distinct valid'),
        (
            random_config,
            api.Constraints(max_conversions_percent=0.3),
            'minimum treatment geos per cell',
        ),
        (
            strat_config,
            api.Constraints(
                max_conversions_percent=0.4,
                included_control_geos={f'geo_{i}' for i in range(1, 6)},
            ),
            'Could not find enough valid candidates',
        ),
    ]
    for cfg, constraints, pattern in cases:
      with self.subTest(pattern=pattern):
        with self.assertRaisesRegex(api.NoValidCandidatesError, pattern):
          design.run_design(data, cfg, constraints)

    result = design.compare_designs(
        data,
        [
            (random_config, single_candidate),
            (random_config, api.Constraints(max_conversions_percent=0.4)),
        ],
    )
    self.assertNotEmpty(result.designs)

  @parameterized.named_parameters(
      dict(
          testcase_name='holdback',
          experiment_types=api.ExperimentType.HOLDBACK,
          budget_constraint=None,
          has_spend=True,
          expected_budget=0.1 * 100 * 1.0,  # mde_pct * volume * cpic
      ),
      dict(
          testcase_name='go_dark_no_constraints',
          experiment_types=api.ExperimentType.GO_DARK,
          budget_constraint=None,
          has_spend=True,
          expected_budget=-50.0,  # treatment_geo_cost * -1.0
      ),
      dict(
          testcase_name='heavy_up_ignore_absolute_budget',
          experiment_types=api.ExperimentType.HEAVY_UP,
          budget_constraint={'cell_1': api.Budget(budget=1000.0)},
          has_spend=True,
          expected_budget=50.0,
      ),
      dict(
          testcase_name='go_dark_budget_percent',
          experiment_types=api.ExperimentType.GO_DARK,
          budget_constraint=api.Budget(budget_pct=-0.5),
          has_spend=True,
          expected_budget=50.0 * -0.5,
      ),
      dict(
          testcase_name='go_dark_missing_spend',
          experiment_types=api.ExperimentType.GO_DARK,
          budget_constraint=None,
          has_spend=False,
          expected_budget=0.0,
      ),
  )
  def test_get_design_summary_budget(
      self,
      experiment_types,
      budget_constraint,
      has_spend,
      expected_budget,
  ):
    data = pd.DataFrame({
        api.DATE: [pd.Timestamp('2023-01-01')],
        api.LOCATION: ['geo_1'],
        api.CONVERSIONS: [10.0],
    })
    # The expanded dimensions are required because we are dealing with a single
    # cell and the code is vectorized to handle multicell.
    scored_candidates = design.ScoredCandidates(
        # 2 control, 2 treated geos.
        candidates=jnp.array([[0, 0, 1, 1]]),
        mde_abs=jnp.array([10.0])[:, None],
        mde_pct=jnp.array([0.1])[:, None],
        p_values=jnp.array([0.5])[:, None],
        r2_scores=jnp.array([0.9])[:, None],
        observed_conversions=jnp.zeros((1, 1))[:, None, :],
        counterfactual_conversions=jnp.zeros((1, 1))[:, None, :],
    )
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=experiment_types,
        cost_per_incremental_conversion=1.0,
        design_output_count=1,
    )
    constraints = api.Constraints(budget_constraint=budget_constraint)
    geos = ['geo_1', 'geo_2', 'geo_3', 'geo_4']
    geo_stratum_labels = jnp.array([0, 0, 1, 1])

    # 2 treated geos (geo_3 and geo_4) with 50 conversions and 25 spend each.
    # Total treated volume = 100, total treated spend = 50.
    estimation_eval = jnp.array([[0, 0, 50, 50]])
    if has_spend:
      estimation_eval_spend = {api.CELL_1: jnp.array([[0, 0, 25, 25]])}
    else:
      estimation_eval_spend = {api.CELL_1: jnp.zeros((1, 4))}

    processed_data = design.ProcessedData(
        selection_train=jnp.array([]),
        selection_eval=jnp.array([]),
        estimation_train=jnp.array([]),
        estimation_eval=estimation_eval,
        training_period=[],
        filtered_data=data,
        estimation_eval_spend=estimation_eval_spend,
    )

    # Normalize constraints before passing to _get_design_summary.
    # design_config.experiment_types is already normalized to a dict on init.
    assert isinstance(design_config.experiment_types, dict)
    constraints.normalize(design_config.experiment_types)

    result = design._get_design_summary(
        scored_candidates,
        design_config,
        constraints,
        set(constraints.excluded_geos),
        set(constraints.excluded_dates),
        geos,
        geo_stratum_labels,
        processed_data,
        data=data,
    )

    self.assertLen(result.designs, 1)
    design_id = result.design_metrics.iloc[0]['design_id']
    design_obj = result.designs[design_id]
    self.assertEqual(result.design_metrics.iloc[0]['cell'], 'cell_1')
    self.assertIn('cell_1', design_obj.designs)
    self.assertAlmostEqual(
        design_obj.designs['cell_1'].minimum_detectable_effect, 0.1
    )
    self.assertAlmostEqual(design_obj.designs['cell_1'].p_value, 0.5)
    self.assertIn('design_methodology', result.design_metrics.columns)
    self.assertEqual(
        result.design_metrics.iloc[0]['design_methodology'],
        'STRATIFIED_SAMPLING-TBR',
    )
    self.assertAlmostEqual(
        result.design_metrics.iloc[0]['budget'], expected_budget, places=5
    )

  def test_get_design_summary_multicell(self):
    # 2 cells, candidate 0 has mask [0, 0, 1, 2]
    # (geo_1, geo_2 control; geo_3 cell_1; geo_4 cell_2).
    scored_candidates = design.ScoredCandidates(
        candidates=jnp.array([[0, 0, 1, 2]]),
        mde_abs=jnp.array([[10.0, 20.0]]),
        mde_pct=jnp.array([[0.1, 0.2]]),
        p_values=jnp.array([[0.5, 0.6]]),
        r2_scores=jnp.array([[0.9, 0.8]]),
        observed_conversions=jnp.zeros((1, 2, 1)),
        counterfactual_conversions=jnp.zeros((1, 2, 1)),
    )
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types={
            'cell_1': api.ExperimentType.HOLDBACK,
            'cell_2': api.ExperimentType.GO_DARK,
        },
        cost_per_incremental_conversion={'cell_1': 10.0},
        design_output_count=1,
    )
    constraints = api.Constraints(
        # For holdback cell_1, use this budget or calculated budget.
        budget_constraint={'cell_1': api.Budget(budget=1000.0)},
    )
    geos = ['geo_1', 'geo_2', 'geo_3', 'geo_4']
    geo_stratum_labels = jnp.array([0, 0, 1, 1])
    data = pd.DataFrame({
        api.DATE: [pd.Timestamp('2023-01-01')],
        api.LOCATION: ['geo_1'],
        api.CONVERSIONS: [10.0],
    })

    # geo_3 is cell_1 (idx 2) with conversion volume 50.
    # geo_4 is cell_2 (idx 3) with conversion volume 50.
    estimation_eval = jnp.array([[0, 0, 50, 50]])
    # spend data for cell_2 is 25 for geo_4 (idx 3).
    estimation_eval_spend = {'cell_2': jnp.array([[0, 0, 0, 25.0]])}

    processed_data = design.ProcessedData(
        selection_train=jnp.array([]),
        selection_eval=jnp.array([]),
        estimation_train=jnp.array([]),
        estimation_eval=estimation_eval,
        training_period=[],
        filtered_data=data,
        estimation_eval_spend=estimation_eval_spend,
    )

    result = design._get_design_summary(
        scored_candidates,
        design_config,
        constraints,
        set(constraints.excluded_geos),
        set(constraints.excluded_dates),
        geos,
        geo_stratum_labels,
        processed_data,
        data=data,
    )

    self.assertLen(result.designs, 1)
    design_id = result.design_metrics.iloc[0]['design_id']
    design_obj = result.designs[design_id]

    self.assertIn('cell_1', design_obj.designs)
    self.assertIn('cell_2', design_obj.designs)

    # Verify cell_1 PerCellDesign.
    cell1_design = design_obj.designs['cell_1']
    self.assertEqual(cell1_design.treatment_geos, {'geo_3'})
    self.assertAlmostEqual(
        cell1_design.minimum_detectable_effect, 0.1, places=5
    )
    self.assertAlmostEqual(cell1_design.p_value, 0.5, places=5)
    # budget for cell_1: mde_pct * volume * cpic = 0.1 * 50 * 10.0 = 50.0
    self.assertAlmostEqual(cell1_design.budget, 50.0, places=5)
    # design_implied_cpic for cell_1:
    # budget / (mde_pct * volume) = 50 / (0.1 * 50) = 10.0
    self.assertAlmostEqual(cell1_design.design_implied_cpic, 10.0, places=5)

    # Verify cell_2 PerCellDesign.
    cell2_design = design_obj.designs['cell_2']
    self.assertEqual(cell2_design.treatment_geos, {'geo_4'})
    self.assertAlmostEqual(
        cell2_design.minimum_detectable_effect, 0.2, places=5
    )
    self.assertAlmostEqual(cell2_design.p_value, 0.6, places=5)
    # budget for cell_2: defaults to treatment_geo_cost = -25.0
    self.assertAlmostEqual(cell2_design.budget, -25.0, places=5)
    # design_implied_cpic for cell_2:
    # abs(budget / (mde_pct * volume)) = abs(-25 / (0.2 * 50)) = 2.5
    self.assertAlmostEqual(cell2_design.design_implied_cpic, 2.5, places=5)

    # Verify control geos.
    self.assertEqual(design_obj.control_geos, {'geo_1', 'geo_2'})

    # Verify metrics list DataFrame.
    self.assertLen(result.design_metrics, 2)
    cell1_metrics = result.design_metrics[
        result.design_metrics['cell'] == 'cell_1'
    ].iloc[0]
    self.assertAlmostEqual(cell1_metrics['mde'], 0.1, places=5)
    self.assertAlmostEqual(cell1_metrics['p_value (AA)'], 0.5, places=5)
    self.assertAlmostEqual(cell1_metrics['r2'], 0.9, places=5)
    self.assertAlmostEqual(cell1_metrics['mde_abs'], 5.0, places=5)
    self.assertAlmostEqual(cell1_metrics['budget'], 50.0, places=5)
    self.assertAlmostEqual(cell1_metrics['design_implied_cpic'], 10.0, places=5)
    self.assertEqual(cell1_metrics['treatment_geo_count'], 1)

    cell2_metrics = result.design_metrics[
        result.design_metrics['cell'] == 'cell_2'
    ].iloc[0]
    self.assertAlmostEqual(cell2_metrics['mde'], 0.2, places=5)
    self.assertAlmostEqual(cell2_metrics['p_value (AA)'], 0.6, places=5)
    self.assertAlmostEqual(cell2_metrics['r2'], 0.8, places=5)
    self.assertAlmostEqual(cell2_metrics['mde_abs'], 10.0, places=5)
    self.assertAlmostEqual(cell2_metrics['budget'], -25.0, places=5)
    self.assertAlmostEqual(cell2_metrics['design_implied_cpic'], 2.5, places=5)
    self.assertEqual(cell2_metrics['treatment_geo_count'], 1)

  def test_run_design_populates_data_field(self):
    dates = pd.date_range(start='2023-01-01', periods=10)
    locations = [f'geo_{i}' for i in range(6)]
    data_list = []
    for d, l in itertools.product(dates, locations):
      data_list.append({
          api.DATE: d,
          api.LOCATION: l,
          api.CONVERSIONS: float((d - dates[0]).days + 1) * 10.0,
      })
    data = pd.DataFrame(data_list)
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=2),
        experiment_types=api.ExperimentType.HOLDBACK,
        n_candidates=5,
    )
    constraints = api.Constraints(
        max_conversions_percent=0.4,
        budget_constraint=api.Budget(budget=1000.0),
    )

    result = design.run_design(data, design_config, constraints)

    for _, design_obj in result.designs.items():
      pd.testing.assert_frame_equal(design_obj.data, data)

  def test_get_design_summary_populates_data_field(self):
    # The expanded dimensions are required because we are dealing with a single
    # cell and the code is vectorized to handle multicell.
    scored_candidates = design.ScoredCandidates(
        candidates=jnp.array([[0, 0, 1, 1]]),
        mde_abs=jnp.array([10.0])[:, None],
        mde_pct=jnp.array([0.1])[:, None],
        p_values=jnp.array([0.5])[:, None],
        r2_scores=jnp.array([0.9])[:, None],
        observed_conversions=jnp.zeros((1, 1))[:, None, :],
        counterfactual_conversions=jnp.zeros((1, 1))[:, None, :],
    )
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        design_output_count=1,
    )
    constraints = api.Constraints()
    geos = ['geo_1', 'geo_2', 'geo_3', 'geo_4']
    geo_stratum_labels = jnp.array([0, 0, 1, 1])
    data = pd.DataFrame({
        api.DATE: [pd.Timestamp('2023-01-01')],
        api.LOCATION: ['geo_1'],
        api.CONVERSIONS: [10.0],
    })

    processed_data = design.ProcessedData(
        selection_train=jnp.array([]),
        selection_eval=jnp.array([]),
        estimation_train=jnp.array([]),
        estimation_eval=jnp.array([[0, 0, 50, 50]]),
        training_period=[],
        filtered_data=data,
        estimation_eval_spend={api.CELL_1: jnp.zeros((1, 4))},
    )

    result = design._get_design_summary(
        scored_candidates,
        design_config,
        constraints,
        set(constraints.excluded_geos),
        set(constraints.excluded_dates),
        geos,
        geo_stratum_labels,
        processed_data,
        data=data,
    )

    for _, design_obj in result.designs.items():
      pd.testing.assert_frame_equal(design_obj.data, data)

  def test_get_design_summary_budget_exceeded_warning(self):
    # Candidate exceeds budget for HOLDBACK cell.
    scored_candidates = design.ScoredCandidates(
        candidates=jnp.array([[0, 0, 1, 1]]),
        mde_abs=jnp.array([10.0])[:, None],
        mde_pct=jnp.array([0.1])[:, None],
        p_values=jnp.array([0.5])[:, None],
        r2_scores=jnp.array([0.9])[:, None],
        observed_conversions=jnp.zeros((1, 1))[:, None, :],
        counterfactual_conversions=jnp.zeros((1, 1))[:, None, :],
    )
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        cost_per_incremental_conversion=10.0,
        design_output_count=1,
    )
    # Required budget = 0.1 * 100 * 10.0 = 100.0.
    # Provided budget = 50.0.
    constraints = api.Constraints(
        budget_constraint={'cell_1': api.Budget(budget=50.0)}
    )
    geos = ['geo_1', 'geo_2', 'geo_3', 'geo_4']
    geo_stratum_labels = jnp.array([0, 0, 1, 1])
    data = pd.DataFrame({
        api.DATE: [pd.Timestamp('2023-01-01')],
        api.LOCATION: ['geo_1'],
        api.CONVERSIONS: [10.0],
    })

    processed_data = design.ProcessedData(
        selection_train=jnp.array([]),
        selection_eval=jnp.array([]),
        estimation_train=jnp.array([]),
        estimation_eval=jnp.array([[0, 0, 50, 50]]),
        training_period=[],
        filtered_data=data,
        estimation_eval_spend={api.CELL_1: jnp.zeros((1, 4))},
    )

    constraints.normalize(design_config.experiment_types)  # pyrefly: ignore[bad-argument-type]

    with absltest.mock.patch.object(logging, 'warning') as mock_warning:
      design._get_design_summary(
          scored_candidates,
          design_config,
          constraints,
          set(constraints.excluded_geos),
          set(constraints.excluded_dates),
          geos,
          geo_stratum_labels,
          processed_data,
          data=data,
      )
      # Check if warning was logged with correct arguments.
      # We don't know the uuid design_id exactly, so we check for sub-strings
      # or use any() to find the call.
      warning_found = False
      for call in mock_warning.call_args_list:
        args = call[0]
        # args[0] is the format string.
        # args[1] is design_id (uuid)
        # args[2] is cell_name ('cell_1')
        # args[3] is required_budget (~100.0)
        # args[4] is provided_budget (50.0)
        if (
            'required budget (%.2f) exceeds provided budget (%.2f)' in args[0]
            and args[2] == 'cell_1'
            and abs(args[3] - 100.0) < 1e-4
            and abs(args[4] - 50.0) < 1e-4
        ):
          warning_found = True
          break
      self.assertTrue(
          warning_found, f'Actual calls: {mock_warning.call_args_list}'
      )

  def test_prepare_data_multicell_spend(self):
    dates = pd.date_range(start='2023-01-01', periods=10)
    locations = ['geo_1', 'geo_2', 'geo_3', 'geo_4']
    data_list = []
    for d, l in itertools.product(dates, locations):
      data_list.append({
          api.DATE: d,
          api.LOCATION: l,
          api.CONVERSIONS: 10.0,
          'spend_cell_1': 5.0,
          'spend_cell_2': 15.0,
      })
    data = pd.DataFrame(data_list)
    constraints = api.Constraints()

    processed_data = design.prepare_data(
        data=data,
        experiment_duration=datetime.timedelta(days=2),
        constraints=constraints,
    )

    self.assertIsInstance(processed_data.selection_train_spend, dict)
    self.assertIsInstance(processed_data.estimation_eval_spend, dict)
    self.assertIn('cell_1', processed_data.selection_train_spend)
    self.assertIn('cell_2', processed_data.selection_train_spend)
    self.assertIn('cell_1', processed_data.estimation_eval_spend)
    self.assertIn('cell_2', processed_data.estimation_eval_spend)

    # Check shapes.
    # t2_start_idx = n_dates - experiment_duration = 10 - 2 = 8.
    # t1_start_idx = t2_start_idx - experiment_duration = 8 - 2 = 6.
    # t0_spend: first 6 dates. estimation_eval: last 2 dates.
    self.assertEqual(
        processed_data.selection_train_spend['cell_1'].shape, (6, 4)
    )
    self.assertEqual(
        processed_data.estimation_eval_spend['cell_1'].shape, (2, 4)
    )

  def test_prepare_data_single_cell_spend(self):
    dates = pd.date_range(start='2023-01-01', periods=10)
    locations = ['geo_1', 'geo_2', 'geo_3', 'geo_4']
    data_list = []
    for d, l in itertools.product(dates, locations):
      data_list.append({
          api.DATE: d,
          api.LOCATION: l,
          api.CONVERSIONS: 10.0,
          api.SPEND: 5.0,
      })
    data = pd.DataFrame(data_list)
    constraints = api.Constraints()

    processed_data = design.prepare_data(
        data=data,
        experiment_duration=datetime.timedelta(days=2),
        constraints=constraints,
    )

    self.assertIsInstance(processed_data.selection_train_spend, dict)
    self.assertIsInstance(processed_data.estimation_eval_spend, dict)
    self.assertIn(api.CELL_1, processed_data.selection_train_spend)
    self.assertIn(api.CELL_1, processed_data.estimation_eval_spend)
    self.assertEqual(
        processed_data.selection_train_spend[api.CELL_1].shape,
        (6, 4),
    )
    self.assertEqual(
        processed_data.estimation_eval_spend[api.CELL_1].shape,
        (2, 4),
    )

  def test_rank_and_filter_metrics(self):
    # Test case with multiple cell columns to check grouping & sorting
    metrics = pd.DataFrame([
        {'design_id': 'd1', 'cell': 'cell_2', 'mde': 0.04},
        {'design_id': 'd1', 'cell': 'cell_1', 'mde': 0.02},
        {'design_id': 'd2', 'cell': 'cell_2', 'mde': 0.05},
        {'design_id': 'd2', 'cell': 'cell_1', 'mde': 0.01},
        {'design_id': 'd3', 'cell': 'cell_1', 'mde': 0.10},
    ])

    # limit = 2 means we keep d1 (max_mde 0.04) and d2 (max_mde 0.05) and drop
    # d3 (max_mde 0.10)
    top_metrics, top_design_ids = design._rank_and_filter_metrics(
        metrics, limit=2
    )

    # Assert top design IDs are sorted by max_mde (d1 first, then d2)
    self.assertEqual(list(top_design_ids), ['d1', 'd2'])

    # Assert top_metrics is sorted by design_id (d1, then d2) and cell (cell_1,
    # then cell_2)
    self.assertEqual(top_metrics.iloc[0]['design_id'], 'd1')
    self.assertEqual(top_metrics.iloc[0]['cell'], 'cell_1')
    self.assertEqual(top_metrics.iloc[0]['mde'], 0.02)

    self.assertEqual(top_metrics.iloc[1]['design_id'], 'd1')
    self.assertEqual(top_metrics.iloc[1]['cell'], 'cell_2')
    self.assertEqual(top_metrics.iloc[1]['mde'], 0.04)

    self.assertEqual(top_metrics.iloc[2]['design_id'], 'd2')
    self.assertEqual(top_metrics.iloc[2]['cell'], 'cell_1')
    self.assertEqual(top_metrics.iloc[2]['mde'], 0.01)

    self.assertEqual(top_metrics.iloc[3]['design_id'], 'd2')
    self.assertEqual(top_metrics.iloc[3]['cell'], 'cell_2')
    self.assertEqual(top_metrics.iloc[3]['mde'], 0.05)

  def test_run_design_does_not_mutate_input_constraints(self):
    dates = pd.date_range(start='2023-01-01', periods=10)
    locations = [f'geo_{i}' for i in range(1, 11)]
    data_list = []
    # Make geo_1 have 0 conversions to trigger data quality outlier geos
    for d, l in itertools.product(dates, locations):
      conversions = (
          0.0 if l == 'geo_1' else float((d - dates[0]).days + 1) * 10.0
      )
      data_list.append({
          api.DATE: d,
          api.LOCATION: l,
          api.CONVERSIONS: conversions,
          api.SPEND: 1.0,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=3),
        experiment_types=api.ExperimentType.HOLDBACK,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        n_candidates=10,
        n_ranked_candidates=5,
        design_output_count=1,
        seed=42,
    )
    constraints = api.Constraints(
        excluded_geos={'geo_2'},
        excluded_dates={pd.Timestamp('2023-01-02')},
    )

    result = design.run_design(data, design_config, constraints)

    # Assert that the caller's constraints object is unmodified
    self.assertEqual(constraints.excluded_geos, {'geo_2'})
    self.assertEqual(constraints.excluded_dates, {pd.Timestamp('2023-01-02')})

    # Assert that Design.constraints exists and is unmodified
    design_obj = next(iter(result.designs.values()))
    self.assertIsNotNone(design_obj.constraints)
    assert design_obj.constraints is not None
    self.assertEqual(design_obj.constraints.excluded_geos, {'geo_2'})
    self.assertEqual(
        design_obj.constraints.excluded_dates, {pd.Timestamp('2023-01-02')}
    )

    # Assert that Design.excluded_geos contains both manual and outlier geos
    self.assertEqual(design_obj.excluded_geos, {'geo_1', 'geo_2'})

  def _get_simple_design_inputs(
      self,
      methodology,
      geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
  ):
    dates = pd.date_range(start='2023-01-01', periods=30)
    locations = [f'geo_{i}' for i in range(20)]
    data = pd.DataFrame([
        {
            api.DATE: date,
            api.LOCATION: loc,
            api.CONVERSIONS: 100.0 + (date.day % 7) * 5.0,
        }
        for date, loc in itertools.product(dates, locations)
    ])
    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(days=5),
        experiment_types=api.ExperimentType.HOLDBACK,
        methodology=methodology,
        geo_assignment_rule=geo_assignment_rule,
        n_candidates=10,
        n_ranked_candidates=5,
        design_output_count=2,
        seed=42,
    )
    return data, design_config

  def test_run_design_unregistered_methodology_fails_fast(self):
    data, design_config = self._get_simple_design_inputs(api.Methodology.SDID)

    with mock.patch.object(
        generate_candidates, 'get_random_candidates', autospec=True
    ) as mock_get_random_candidates:
      with self.assertRaisesRegex(
          ValueError, r'Unsupported methodology: Methodology\.SDID'
      ):
        design.run_design(data, design_config, api.Constraints())

    mock_get_random_candidates.assert_not_called()

  @parameterized.named_parameters(
      dict(
          testcase_name='random',
          geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
          candidates_fn_name='get_random_candidates',
      ),
      dict(
          testcase_name='stratified_sampling',
          geo_assignment_rule=api.GeoAssignmentRule.STRATIFIED_SAMPLING,
          candidates_fn_name='get_stratified_sampling_candidates',
      ),
  )
  def test_run_design_dispatches_to_registered_methodology(
      self, geo_assignment_rule, candidates_fn_name
  ):
    data, design_config = self._get_simple_design_inputs(
        api.Methodology.TBR, geo_assignment_rule
    )
    methodology = registry.get_methodology(api.Methodology.TBR)

    with (
        mock.patch.object(
            methodology, 'get_r2', wraps=methodology.get_r2
        ) as mock_get_r2,
        mock.patch.object(
            methodology, 'get_mde', wraps=methodology.get_mde
        ) as mock_get_mde,
        mock.patch.object(
            generate_candidates,
            candidates_fn_name,
            wraps=getattr(generate_candidates, candidates_fn_name),
        ) as mock_get_candidates,
    ):
      result = design.run_design(data, design_config, api.Constraints())

    self.assertNotEmpty(result.designs)
    mock_get_r2.assert_called_once()
    mock_get_mde.assert_called_once()
    mock_get_candidates.assert_called_once()
    self.assertIs(
        mock_get_candidates.call_args.kwargs['methodology'], methodology
    )

  def test_prepare_data_weekly_slicing(self):
    dates = pd.date_range(start='2023-01-01', periods=20, freq='7D')
    locations = ['geo_1', 'geo_2', 'geo_3', 'geo_4']
    data_list = []
    for week_idx, d in enumerate(dates):
      for loc in locations:
        data_list.append({
            api.DATE: d,
            api.LOCATION: loc,
            api.CONVERSIONS: 100.0 + float(week_idx),
            api.SPEND: 25.0,
        })
    data = pd.DataFrame(data_list)
    constraints = api.Constraints()

    processed_data = design.prepare_data(
        data=data,
        experiment_duration=datetime.timedelta(weeks=4),
        constraints=constraints,
        time_granularity=api.TimeGranularity.WEEKLY,
    )

    self.assertEqual(processed_data.selection_train.shape, (12, 4))
    self.assertEqual(processed_data.selection_eval.shape, (4, 4))
    self.assertEqual(processed_data.estimation_train.shape, (16, 4))
    self.assertEqual(processed_data.estimation_eval.shape, (4, 4))
    self.assertEqual(processed_data.training_period, list(dates[:12]))
    np.testing.assert_allclose(
        processed_data.selection_eval[0], np.full(4, 112.0)
    )
    np.testing.assert_allclose(
        processed_data.estimation_eval[0], np.full(4, 116.0)
    )
    self.assertEqual(
        processed_data.selection_train_spend[api.CELL_1].shape, (12, 4)
    )
    self.assertEqual(
        processed_data.estimation_eval_spend[api.CELL_1].shape, (4, 4)
    )

  def test_run_design_weekly_data(self):
    dates = pd.date_range(start='2023-01-01', periods=20, freq='7D')
    locations = [f'geo_{i}' for i in range(20)]
    data_list = []
    for date, loc in itertools.product(dates, locations):
      week_idx = (date - dates[0]).days // 7
      spend = 10.0 if week_idx >= 16 else 10.0 + float(week_idx % 5) * 2.0
      data_list.append({
          api.DATE: date,
          api.LOCATION: loc,
          api.CONVERSIONS: 100.0 + float(week_idx % 5) * 10.0,
          api.SPEND: spend,
      })
    data = pd.DataFrame(data_list)

    design_config = api.DesignConfig(
        experiment_duration=datetime.timedelta(weeks=4),
        time_granularity=api.TimeGranularity.WEEKLY,
        experiment_types=api.ExperimentType.HEAVY_UP,
        geo_assignment_rule=api.GeoAssignmentRule.RANDOM,
        n_candidates=10,
        n_ranked_candidates=5,
        design_output_count=1,
        seed=42,
    )
    constraints = api.Constraints()

    result = design.run_design(data, design_config, constraints)

    self.assertNotEmpty(result.designs)
    design_obj = next(iter(result.designs.values()))
    n_treated = len(design_obj.designs[api.CELL_1].treatment_geos)
    # Each geo has 10.0 spend per week over 4 weeks = 40.0 per treated geo.
    expected_budget = float(n_treated) * 40.0
    self.assertAlmostEqual(
        float(result.design_metrics.iloc[0]['budget']),
        expected_budget,
        places=4,
    )


if __name__ == '__main__':
  absltest.main()
