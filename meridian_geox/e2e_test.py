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

"""End-to-end tests for GeoX design and analysis."""

import datetime
import math
import os
from absl.testing import absltest
import meridian_geox
import pandas as pd


class SingleCellE2ETest(absltest.TestCase):

  def _get_data_path(self, filename: str) -> str:
    return os.path.join(
        os.path.dirname(__file__),
        'data',
        filename,
    )

  def test_single_cell_stratified_sampling_holdback_design(self):
    # 1. Load design data.
    design_data = pd.read_csv(
        self._get_data_path('example_design_data_single_cell.csv'),
        sep=None,
        engine='python',
    )
    design_data['date'] = pd.to_datetime(design_data['date'])
    design_data['location'] = design_data['location'].astype(str)

    # 2. Run single cell experiment design.
    design_config = meridian_geox.DesignConfig(
        experiment_duration=datetime.timedelta(days=30),
        experiment_types=meridian_geox.ExperimentType.HOLDBACK,
        methodology=meridian_geox.Methodology.TBR,
        geo_assignment_rule=meridian_geox.GeoAssignmentRule.STRATIFIED_SAMPLING,
        cost_per_incremental_conversion=1,
        cell_count=1,
        design_output_count=5,
        n_candidates=1000,
    )

    constraints = meridian_geox.Constraints(
        excluded_geos={'105'},
        budget_constraint=meridian_geox.Budget(budget=500000),
        max_conversions_percent=0.3,
    )
    design_set = meridian_geox.run_design(
        design_data, design_config, constraints
    )

    self.assertNotEmpty(design_set.designs)
    design_id = design_set.design_metrics.design_id.iloc[0]
    selected_design = design_set.designs[design_id]

    self.assertNotEmpty(selected_design.control_geos)
    self.assertNotEmpty(selected_design.designs['cell_1'].treatment_geos)
    # Check union of treatment, control, and excluded equals input geos.
    input_geos = set(design_data['location'].unique())
    design_geos = set(selected_design.control_geos)
    design_geos.update(selected_design.designs['cell_1'].treatment_geos)
    if selected_design.excluded_geos:
      design_geos.update(selected_design.excluded_geos)
    self.assertEqual(input_geos, design_geos)

    cell_design = selected_design.designs['cell_1']
    self.assertGreater(cell_design.minimum_detectable_effect, 0.0)
    self.assertLess(cell_design.minimum_detectable_effect, 1.0)
    self.assertGreaterEqual(cell_design.p_value, 0.0)
    self.assertLessEqual(cell_design.p_value, 1.0)

    treatment_conversion_pct = design_set.design_metrics.iloc[0][
        'treatment_conversions_pct'
    ]
    self.assertGreater(treatment_conversion_pct, 0.0)
    self.assertLess(treatment_conversion_pct, 100.0)

  def test_single_cell_stratified_sampling_holdback_design_with_outliers(self):
    # 1. Load design data.
    design_data = pd.read_csv(
        self._get_data_path('example_design_data_single_cell.csv'),
        sep=None,
        engine='python',
    )
    design_data['date'] = pd.to_datetime(design_data['date'])
    design_data['location'] = design_data['location'].astype(str)

    # Inject data quality issues to simulate outliers/invalid geos.
    outlier_geo = '10'
    outlier_date = pd.to_datetime('2020-01-15')

    design_data.loc[design_data['location'] == outlier_geo, 'conversions'] = 0.0
    if 'spend' in design_data.columns:
      design_data.loc[design_data['location'] == outlier_geo, 'spend'] = 100.0

    design_data.loc[
        design_data['date'] == outlier_date, 'conversions'
    ] *= 99999.0

    # 2. Run single cell experiment design.
    design_config = meridian_geox.DesignConfig(
        experiment_duration=datetime.timedelta(days=30),
        experiment_types=meridian_geox.ExperimentType.HOLDBACK,
        methodology=meridian_geox.Methodology.TBR,
        geo_assignment_rule=meridian_geox.GeoAssignmentRule.STRATIFIED_SAMPLING,
        cost_per_incremental_conversion=1,
        cell_count=1,
        design_output_count=5,
        n_candidates=1000,
    )

    constraints = meridian_geox.Constraints(
        excluded_geos={'105'},
        budget_constraint=meridian_geox.Budget(budget=500000),
        max_conversions_percent=0.3,
    )
    design_set = meridian_geox.run_design(
        design_data, design_config, constraints
    )

    self.assertNotEmpty(design_set.designs)
    design_id = design_set.design_metrics.design_id.iloc[0]
    selected_design = design_set.designs[design_id]

    self.assertNotEmpty(selected_design.control_geos)
    self.assertNotEmpty(selected_design.designs['cell_1'].treatment_geos)

    # Check union of treatment, control, and excluded equals input geos.
    input_geos = set(design_data['location'].unique())
    design_geos = set(selected_design.control_geos)
    design_geos.update(selected_design.designs['cell_1'].treatment_geos)
    if selected_design.excluded_geos:
      design_geos.update(selected_design.excluded_geos)
    self.assertEqual(input_geos, design_geos)

    # Validate that quality checks automatically excluded the bad data.
    self.assertIsNotNone(selected_design.quality_check_result)
    self.assertIn(
        outlier_geo, selected_design.quality_check_result.outlier_geos
    )
    self.assertIn(
        outlier_date, selected_design.quality_check_result.outlier_dates
    )

    self.assertIn(outlier_geo, selected_design.excluded_geos)
    self.assertIn(outlier_date, selected_design.excluded_dates)

    cell_design = selected_design.designs['cell_1']
    self.assertGreater(cell_design.minimum_detectable_effect, 0.0)
    self.assertLess(cell_design.minimum_detectable_effect, 1.0)
    self.assertGreaterEqual(cell_design.p_value, 0.0)
    self.assertLessEqual(cell_design.p_value, 1.0)

    treatment_conversion_pct = design_set.design_metrics.iloc[0][
        'treatment_conversions_pct'
    ]
    self.assertGreater(treatment_conversion_pct, 0.0)
    self.assertLess(treatment_conversion_pct, 100.0)

  def test_single_cell_random_holdback_design(self):
    # 1. Load design data.
    design_data = pd.read_csv(
        self._get_data_path('example_design_data_single_cell.csv'),
        sep=None,
        engine='python',
    )
    design_data['date'] = pd.to_datetime(design_data['date'])
    design_data['location'] = design_data['location'].astype(str)

    # 2. Run single cell experiment design.
    design_config = meridian_geox.DesignConfig(
        experiment_duration=datetime.timedelta(days=30),
        experiment_types=meridian_geox.ExperimentType.HOLDBACK,
        methodology=meridian_geox.Methodology.TBR,
        geo_assignment_rule=meridian_geox.GeoAssignmentRule.RANDOM,
        cost_per_incremental_conversion=1,
        cell_count=1,
        design_output_count=5,
        n_candidates=1000,
    )

    constraints = meridian_geox.Constraints(
        excluded_geos={'105'},
        budget_constraint=meridian_geox.Budget(budget=500000),
        max_conversions_percent=0.3,
    )
    design_set = meridian_geox.run_design(
        design_data, design_config, constraints
    )

    self.assertNotEmpty(design_set.designs)
    design_id = design_set.design_metrics.design_id.iloc[0]
    selected_design = design_set.designs[design_id]

    self.assertNotEmpty(selected_design.control_geos)
    self.assertNotEmpty(selected_design.designs['cell_1'].treatment_geos)

    input_geos = set(design_data['location'].unique())
    design_geos = set(selected_design.control_geos)
    design_geos.update(selected_design.designs['cell_1'].treatment_geos)
    if selected_design.excluded_geos:
      design_geos.update(selected_design.excluded_geos)
    self.assertEqual(input_geos, design_geos)

    cell_design = selected_design.designs['cell_1']
    self.assertGreater(cell_design.minimum_detectable_effect, 0.0)
    self.assertLess(cell_design.minimum_detectable_effect, 1.0)
    self.assertGreaterEqual(cell_design.p_value, 0.0)
    self.assertLessEqual(cell_design.p_value, 1.0)

    treatment_conversion_pct = design_set.design_metrics.iloc[0][
        'treatment_conversions_pct'
    ]
    self.assertGreater(treatment_conversion_pct, 0.0)
    self.assertLess(treatment_conversion_pct, 100.0)

  def test_single_cell_stratified_sampling_holdback_analysis(self):
    # 1. Load analysis data.
    analysis_data = pd.read_csv(
        self._get_data_path('example_analysis_data_single_cell_holdback.csv'),
        sep=None,
        engine='python',
    )
    analysis_data['date'] = pd.to_datetime(analysis_data['date'])
    analysis_data['location'] = analysis_data['location'].astype(str)

    # 2. Load design from pre-saved JSON.
    json_path = self._get_data_path(
        'example_design_stratified_sampling_holdback.json'
    )
    with open(json_path, 'r') as f:
      selected_design = meridian_geox.Design.load_from_json(f.read())

    # 3. Run single cell experiment analysis.
    analysis_config = meridian_geox.AnalysisConfig(
        design=selected_design,
        analysis_start_date=pd.to_datetime('2020-04-01'),
        analysis_end_date=pd.to_datetime('2020-04-30'),
    )

    analysis_result = meridian_geox.analyze(analysis_data, analysis_config)
    self.assertIn('cell_1', analysis_result.results)

    metrics = analysis_result.results['cell_1']
    self.assertIsNotNone(metrics.lift.point_estimate)
    self.assertGreaterEqual(metrics.lift.p_value, 0.0)
    self.assertLessEqual(metrics.lift.p_value, 1.0)
    self.assertIsNotNone(metrics.percent_lift.point_estimate)

  def test_single_cell_stratified_sampling_holdback_analysis_with_outliers(
      self,
  ):
    # 1. Load analysis data.
    analysis_data = pd.read_csv(
        self._get_data_path('example_analysis_data_single_cell_holdback.csv'),
        sep=None,
        engine='python',
    )
    analysis_data['date'] = pd.to_datetime(analysis_data['date'])
    analysis_data['location'] = analysis_data['location'].astype(str)

    # Inject data quality issues to simulate outliers.
    outlier_date = pd.to_datetime('2020-01-15')

    analysis_data.loc[
        analysis_data['date'] == outlier_date, 'conversions'
    ] *= 99999.0

    # 2. Load design from pre-saved JSON.
    json_path = self._get_data_path(
        'example_design_stratified_sampling_holdback.json'
    )
    with open(json_path, 'r') as f:
      selected_design = meridian_geox.Design.load_from_json(f.read())

    # 3. Run single cell experiment analysis.
    analysis_config = meridian_geox.AnalysisConfig(
        design=selected_design,
        analysis_start_date=pd.to_datetime('2020-04-01'),
        analysis_end_date=pd.to_datetime('2020-04-30'),
    )

    analysis_result = meridian_geox.analyze(analysis_data, analysis_config)
    self.assertIn('cell_1', analysis_result.results)

    # Validate that quality checks automatically excluded the bad data.
    self.assertIsNotNone(analysis_result.quality_check_result)
    self.assertIn(
        outlier_date, analysis_result.quality_check_result.outlier_dates
    )

    self.assertIn(outlier_date, analysis_result.excluded_dates)

    metrics = analysis_result.results['cell_1']
    self.assertIsNotNone(metrics.lift.point_estimate)
    self.assertGreaterEqual(metrics.lift.p_value, 0.0)
    self.assertLessEqual(metrics.lift.p_value, 1.0)
    self.assertIsNotNone(metrics.percent_lift.point_estimate)

  def test_stratified_holdback_design_and_analysis_with_outliers(self):
    # 1. Load design data.
    design_data = pd.read_csv(
        self._get_data_path('example_design_data_single_cell.csv'),
        sep=None,
        engine='python',
    )
    design_data['date'] = pd.to_datetime(design_data['date'])
    design_data['location'] = design_data['location'].astype(str)

    # Load analysis data.
    analysis_data = pd.read_csv(
        self._get_data_path('example_analysis_data_single_cell_holdback.csv'),
        sep=None,
        engine='python',
    )
    analysis_data['date'] = pd.to_datetime(analysis_data['date'])
    analysis_data['location'] = analysis_data['location'].astype(str)

    # Inject data quality issues to simulate outliers/invalid geos for design.
    outlier_geo = '10'
    outlier_date = pd.to_datetime('2020-01-15')

    design_data.loc[design_data['location'] == outlier_geo, 'conversions'] = 0.0
    if 'spend' in design_data.columns:
      design_data.loc[design_data['location'] == outlier_geo, 'spend'] = 100.0

    design_data.loc[
        design_data['date'] == outlier_date, 'conversions'
    ] *= 99999.0

    # 2. Run single cell experiment design.
    design_config = meridian_geox.DesignConfig(
        experiment_duration=datetime.timedelta(days=30),
        experiment_types=meridian_geox.ExperimentType.HOLDBACK,
        methodology=meridian_geox.Methodology.TBR,
        geo_assignment_rule=meridian_geox.GeoAssignmentRule.STRATIFIED_SAMPLING,
        cost_per_incremental_conversion=1,
        cell_count=1,
        design_output_count=5,
        n_candidates=500,
    )

    constraints = meridian_geox.Constraints(
        excluded_geos={'105'},
        budget_constraint=meridian_geox.Budget(budget=500000),
        max_conversions_percent=0.3,
    )
    design_set = meridian_geox.run_design(
        design_data, design_config, constraints
    )

    design_id = design_set.design_metrics.design_id.iloc[0]
    selected_design = design_set.designs[design_id]

    # 3. Serialize and deserialize
    design_json = selected_design.export_to_json()
    loaded_design = meridian_geox.Design.load_from_json(design_json)

    # Validate that quality checks automatically excluded the bad data in
    # design.
    self.assertIn(outlier_geo, loaded_design.excluded_geos)
    self.assertIn(outlier_date, loaded_design.excluded_dates)

    analysis_data.loc[
        analysis_data['date'] == outlier_date, 'conversions'
    ] *= 99999.0

    # 5. Run single cell experiment analysis.
    analysis_config = meridian_geox.AnalysisConfig(
        design=loaded_design,
        analysis_start_date=pd.to_datetime('2020-04-01'),
        analysis_end_date=pd.to_datetime('2020-04-30'),
    )

    analysis_result = meridian_geox.analyze(analysis_data, analysis_config)
    self.assertIn('cell_1', analysis_result.results)

    self.assertIsNotNone(analysis_result.quality_check_result)
    self.assertIn(
        outlier_date, analysis_result.quality_check_result.outlier_dates
    )

    self.assertIn(outlier_geo, analysis_result.excluded_geos)
    self.assertIn(outlier_date, analysis_result.excluded_dates)

    metrics = analysis_result.results['cell_1']
    self.assertIsNotNone(metrics.lift.point_estimate)
    self.assertGreaterEqual(metrics.lift.p_value, 0.0)
    self.assertLessEqual(metrics.lift.p_value, 1.0)
    self.assertIsNotNone(metrics.percent_lift.point_estimate)

  def test_single_cell_weekly_design_and_analysis(self):
    dates = pd.date_range('2023-01-01', periods=20, freq='7D')
    geos = [f'G{i}' for i in range(1, 21)]
    rows = []
    for week_index, date in enumerate(dates):
      for geo_index, geo in enumerate(geos):
        scale = 1.0 + 0.05 * geo_index
        noise = math.sin(1.7 * geo_index + 2.3 * week_index)
        conversions = (
            scale * (200.0 + 15.0 * (week_index % 4) + 3.0 * week_index)
            + 2.0 * noise
        )
        spend = (
            scale * (40.0 + 3.0 * (week_index % 4) + 0.5 * week_index)
            + 0.4 * noise
        )
        rows.append({
            'date': date,
            'location': geo,
            'conversions': conversions,
            'spend': spend,
        })
    full_data = pd.DataFrame(rows)
    design_data = full_data[full_data['date'] < dates[16]].copy()

    design_config = meridian_geox.DesignConfig(
        experiment_duration=datetime.timedelta(weeks=4),
        time_granularity=meridian_geox.TimeGranularity.WEEKLY,
        experiment_types=meridian_geox.ExperimentType.HOLDBACK,
        methodology=meridian_geox.Methodology.TBR,
        geo_assignment_rule=meridian_geox.GeoAssignmentRule.STRATIFIED_SAMPLING,
        cost_per_incremental_conversion=1.0,
        cell_count=1,
        design_output_count=3,
        n_candidates=200,
        n_ranked_candidates=20,
    )
    constraints = meridian_geox.Constraints(
        budget_constraint=meridian_geox.Budget(budget=500000.0),
        max_conversions_percent=0.4,
    )
    design_set = meridian_geox.run_design(
        design_data, design_config, constraints
    )
    self.assertNotEmpty(design_set.designs)

    design_id = design_set.design_metrics.design_id.iloc[0]
    selected_design = design_set.designs[design_id]
    self.assertIsNotNone(selected_design.quality_check_result)
    assert selected_design.quality_check_result is not None
    self.assertTrue(selected_design.quality_check_result.quality_metrics.empty)

    loaded_design = meridian_geox.Design.load_from_json(
        selected_design.export_to_json()
    )
    self.assertIsNotNone(loaded_design.design_config)
    assert loaded_design.design_config is not None
    self.assertEqual(
        loaded_design.design_config.time_granularity,
        meridian_geox.TimeGranularity.WEEKLY,
    )

    treated_geos = loaded_design.designs['cell_1'].treatment_geos
    control_geos = loaded_design.control_geos
    analysis_data = full_data.copy()
    is_test_treated = (analysis_data['date'] >= dates[16]) & (
        analysis_data['location'].isin(treated_geos)
    )
    is_test_control = (analysis_data['date'] >= dates[16]) & (
        analysis_data['location'].isin(control_geos)
    )
    analysis_data.loc[is_test_treated, 'conversions'] += 50.0
    analysis_data.loc[is_test_control, 'spend'] = 0.0

    analysis_config = meridian_geox.AnalysisConfig(
        design=loaded_design,
        analysis_start_date=dates[16],
        analysis_end_date=dates[19],
        n_placebo_candidates=200,
        n_top_placebos=50,
    )
    analysis_result = meridian_geox.analyze(analysis_data, analysis_config)
    self.assertIsNotNone(analysis_result.quality_check_result)
    assert analysis_result.quality_check_result is not None
    self.assertTrue(analysis_result.quality_check_result.quality_metrics.empty)
    self.assertIn('cell_1', analysis_result.results)
    metrics = analysis_result.results['cell_1']
    self.assertGreater(metrics.lift.point_estimate, 0.0)
    self.assertTrue(math.isfinite(metrics.lift.lower_bound))
    self.assertTrue(math.isfinite(metrics.lift.upper_bound))
    self.assertTrue(math.isfinite(metrics.lift.standard_deviation))
    self.assertGreaterEqual(metrics.lift.p_value, 0.0)
    self.assertLessEqual(metrics.lift.p_value, 1.0)
    self.assertIsNotNone(metrics.icpd)
    assert metrics.icpd is not None
    self.assertTrue(math.isfinite(metrics.icpd.point_estimate))
    self.assertGreater(metrics.icpd.point_estimate, 0.0)
    self.assertLen(metrics.counterfactual_conversions, 20)
    self.assertLen(metrics.cumulative_lift, 4)


class MulticellE2ETest(absltest.TestCase):

  def _get_data_path(self, filename: str) -> str:
    return os.path.join(
        os.path.dirname(__file__),
        'data',
        filename,
    )

  def test_multicell_stratified_sampling_design_go_dark_heavy_up(self):
    design_data = pd.read_csv(
        self._get_data_path(
            'example_design_data_multi_cell_go_dark_heavy_up.csv'
        ),
        sep=None,
        engine='python',
    )
    design_data['date'] = pd.to_datetime(design_data['date'])
    design_data['location'] = design_data['location'].astype(str)

    design_config = meridian_geox.DesignConfig(
        experiment_duration=datetime.timedelta(days=30),
        experiment_types={
            'cell_1': meridian_geox.ExperimentType.GO_DARK,
            'cell_2': meridian_geox.ExperimentType.HEAVY_UP,
        },
        methodology=meridian_geox.Methodology.TBR,
        geo_assignment_rule=meridian_geox.GeoAssignmentRule.STRATIFIED_SAMPLING,
        cell_count=2,
        design_output_count=5,
        n_candidates=1000,
    )

    constraints = meridian_geox.Constraints(
        excluded_geos={'105'},
        budget_constraint={
            'cell_1': meridian_geox.Budget(budget_pct=-1.0),
            'cell_2': meridian_geox.Budget(budget_pct=1.0),
        },
        max_conversions_percent=0.3,
    )
    design_set = meridian_geox.run_design(
        design_data, design_config, constraints
    )

    self.assertNotEmpty(design_set.designs)
    design_id = design_set.design_metrics.design_id.iloc[0]
    selected_design = design_set.designs[design_id]

    self.assertNotEmpty(selected_design.control_geos)
    input_geos = set(design_data['location'].unique())
    design_geos = set(selected_design.control_geos)
    design_geos.update(selected_design.designs['cell_1'].treatment_geos)
    design_geos.update(selected_design.designs['cell_2'].treatment_geos)
    if selected_design.excluded_geos:
      design_geos.update(selected_design.excluded_geos)
    self.assertEqual(input_geos, design_geos)

    for cell_key in ['cell_1', 'cell_2']:
      cell = selected_design.designs[cell_key]
      self.assertNotEmpty(cell.treatment_geos)
      self.assertGreater(cell.minimum_detectable_effect, 0.0)
      self.assertGreaterEqual(cell.p_value, 0.0)
      self.assertLessEqual(cell.p_value, 1.0)

      cell_metrics = design_set.design_metrics[
          (design_set.design_metrics['design_id'] == design_id)
          & (design_set.design_metrics['cell'] == cell_key)
      ]
      treatment_conversion_pct = cell_metrics['treatment_conversions_pct'].iloc[
          0
      ]
      self.assertGreater(treatment_conversion_pct, 0.0)
      self.assertLess(treatment_conversion_pct, 100.0)

  def test_multicell_stratified_sampling_analysis_go_dark_heavy_up(self):
    analysis_data = pd.read_csv(
        self._get_data_path(
            'example_analysis_data_multi_cell_go_dark_heavy_up.csv'
        ),
        sep=None,
        engine='python',
    )
    analysis_data['date'] = pd.to_datetime(analysis_data['date'])
    analysis_data['location'] = analysis_data['location'].astype(str)

    json_path = self._get_data_path(
        'example_multicell_design_stratified_sampling_go_dark_heavy_up.json'
    )
    with open(json_path, 'r') as f:
      selected_design = meridian_geox.Design.load_from_json(f.read())

    analysis_config = meridian_geox.AnalysisConfig(
        design=selected_design,
        analysis_start_date=pd.to_datetime('2020-04-01'),
        analysis_end_date=pd.to_datetime('2020-04-30'),
    )

    analysis_result = meridian_geox.analyze(analysis_data, analysis_config)
    self.assertIn('cell_1', analysis_result.results)
    self.assertIn('cell_2', analysis_result.results)

    for cell_key in ['cell_1', 'cell_2']:
      metrics = analysis_result.results[cell_key]
      self.assertIsNotNone(metrics.lift.point_estimate)
      self.assertGreaterEqual(metrics.lift.p_value, 0.0)
      self.assertLessEqual(metrics.lift.p_value, 1.0)
      self.assertIsNotNone(metrics.percent_lift.point_estimate)
      if metrics.icpd is None or metrics.descriptive_metrics is None:
        self.fail(f'Missing spend metrics for {cell_key}.')
      self.assertTrue(math.isfinite(metrics.icpd.point_estimate))
      self.assertGreater(metrics.icpd.point_estimate, 0.0)
      bau_spend = metrics.descriptive_metrics.estimated_bau_spend
      if bau_spend is None:
        self.fail(f'Missing estimated_bau_spend for {cell_key}.')
      self.assertTrue(math.isfinite(bau_spend))
      self.assertGreater(bau_spend, 300000.0)

    self.assertTrue(
        (analysis_data['spend_cell_1'] == analysis_data['spend_cell_2']).all()
    )
    is_test = analysis_data['date'] >= pd.to_datetime('2020-04-01')
    pre_spend = analysis_data[~is_test].groupby('location')['spend_cell_1']
    test_spend = analysis_data[is_test].groupby('location')['spend_cell_1']
    pre_mean = pre_spend.mean()
    test_mean = test_spend.mean()
    ctrl = sorted(selected_design.control_geos)
    ctrl_trend = float(test_mean.loc[ctrl].sum() / pre_mean.loc[ctrl].sum())
    self.assertGreater(ctrl_trend, 0.0)
    cell_1_geos = sorted(selected_design.designs['cell_1'].treatment_geos)
    self.assertTrue((test_mean.loc[cell_1_geos] == 0.0).all())
    cell_2_geos = sorted(selected_design.designs['cell_2'].treatment_geos)
    self.assertTrue(
        (
            test_mean.loc[cell_2_geos] > pre_mean.loc[cell_2_geos] * ctrl_trend
        ).all()
    )
    cell_2_ratio = float(
        test_mean.loc[cell_2_geos].sum()
        / (pre_mean.loc[cell_2_geos].sum() * ctrl_trend)
    )
    self.assertAlmostEqual(cell_2_ratio, 2.0, delta=0.1)

  def test_multicell_weekly_design_and_analysis(self):
    dates = pd.date_range('2023-01-01', periods=20, freq='7D')
    geos = [f'G{i}' for i in range(1, 25)]
    rows = []
    for week_index, date in enumerate(dates):
      for geo_index, geo in enumerate(geos):
        scale = 1.0 + 0.04 * geo_index
        noise = math.sin(1.7 * geo_index + 2.3 * week_index)
        conversions = (
            scale * (300.0 + 20.0 * (week_index % 4) + 4.0 * week_index)
            + 2.0 * noise
        )
        spend_cell_1 = (
            scale * (50.0 + 4.0 * (week_index % 4) + 0.8 * week_index)
            + 0.4 * noise
        )
        spend_cell_2 = (
            scale * (60.0 + 5.0 * (week_index % 4) + 1.0 * week_index)
            + 0.5 * noise
        )
        rows.append({
            'date': date,
            'location': geo,
            'conversions': conversions,
            'spend_cell_1': spend_cell_1,
            'spend_cell_2': spend_cell_2,
        })
    full_data = pd.DataFrame(rows)
    design_data = full_data[full_data['date'] < dates[16]].copy()

    design_config = meridian_geox.DesignConfig(
        experiment_duration=datetime.timedelta(weeks=4),
        experiment_types={
            'cell_1': meridian_geox.ExperimentType.GO_DARK,
            'cell_2': meridian_geox.ExperimentType.HEAVY_UP,
        },
        methodology=meridian_geox.Methodology.TBR,
        geo_assignment_rule=meridian_geox.GeoAssignmentRule.STRATIFIED_SAMPLING,
        cell_count=2,
        design_output_count=3,
        n_candidates=200,
        n_ranked_candidates=20,
        time_granularity=meridian_geox.TimeGranularity.WEEKLY,
    )
    constraints = meridian_geox.Constraints(
        budget_constraint={
            'cell_1': meridian_geox.Budget(budget_pct=-1.0),
            'cell_2': meridian_geox.Budget(budget_pct=1.0),
        },
        max_conversions_percent=0.3,
    )
    design_set = meridian_geox.run_design(
        design_data, design_config, constraints
    )
    self.assertNotEmpty(design_set.designs)

    design_id = design_set.design_metrics.design_id.iloc[0]
    selected_design = design_set.designs[design_id]
    self.assertIsNotNone(selected_design.quality_check_result)
    assert selected_design.quality_check_result is not None
    self.assertTrue(selected_design.quality_check_result.quality_metrics.empty)

    loaded_design = meridian_geox.Design.load_from_json(
        selected_design.export_to_json()
    )
    self.assertIsNotNone(loaded_design.design_config)
    assert loaded_design.design_config is not None
    self.assertEqual(
        loaded_design.design_config.time_granularity,
        meridian_geox.TimeGranularity.WEEKLY,
    )

    analysis_data = full_data.copy()
    is_test = analysis_data['date'] >= dates[16]
    cell_1_geos = loaded_design.designs['cell_1'].treatment_geos
    cell_2_geos = loaded_design.designs['cell_2'].treatment_geos
    analysis_data.loc[
        is_test & analysis_data['location'].isin(cell_1_geos), 'spend_cell_1'
    ] = 0.0
    analysis_data.loc[
        is_test & analysis_data['location'].isin(cell_1_geos), 'conversions'
    ] -= 50.0
    analysis_data.loc[
        is_test & analysis_data['location'].isin(cell_2_geos), 'spend_cell_2'
    ] *= 2.0
    analysis_data.loc[
        is_test & analysis_data['location'].isin(cell_2_geos), 'conversions'
    ] += 60.0

    analysis_config = meridian_geox.AnalysisConfig(
        design=loaded_design,
        analysis_start_date=dates[16],
        analysis_end_date=dates[19],
        n_placebo_candidates=200,
        n_top_placebos=50,
    )
    analysis_result = meridian_geox.analyze(analysis_data, analysis_config)
    self.assertIsNotNone(analysis_result.quality_check_result)
    assert analysis_result.quality_check_result is not None
    self.assertTrue(analysis_result.quality_check_result.quality_metrics.empty)
    self.assertIn('cell_1', analysis_result.results)
    self.assertIn('cell_2', analysis_result.results)
    for cell_key in ['cell_1', 'cell_2']:
      cell_metrics = analysis_result.results[cell_key]
      self.assertGreater(cell_metrics.lift.point_estimate, 0.0)
      self.assertTrue(math.isfinite(cell_metrics.lift.lower_bound))
      self.assertTrue(math.isfinite(cell_metrics.lift.upper_bound))
      self.assertTrue(math.isfinite(cell_metrics.lift.standard_deviation))
      self.assertGreaterEqual(cell_metrics.lift.p_value, 0.0)
      self.assertLessEqual(cell_metrics.lift.p_value, 1.0)
      self.assertIsNotNone(cell_metrics.icpd)
      assert cell_metrics.icpd is not None
      self.assertTrue(math.isfinite(cell_metrics.icpd.point_estimate))
      self.assertGreater(cell_metrics.icpd.point_estimate, 0.0)
      self.assertLen(cell_metrics.counterfactual_conversions, 20)
      self.assertLen(cell_metrics.cumulative_lift, 4)


if __name__ == '__main__':
  absltest.main()
