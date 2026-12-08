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

"""GeoX analysis library API."""

from collections.abc import Sequence
import copy
import dataclasses
import logging
import math
import re
from typing import Optional, cast

import jax
import jax.numpy as jnp
from matplotlib import ticker
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from meridian_geox import api
from meridian_geox import design
from meridian_geox import generate_candidates
from meridian_geox import util
from meridian_geox import validation
from meridian_geox.data_quality import data_quality
from meridian_geox.methodology import base
from meridian_geox.methodology import registry
# Also imported for its side effect of registering TbrMethodology.
from meridian_geox.methodology import tbr
import numpy as np
import pandas as pd
import seaborn as sns


@dataclasses.dataclass
class TimeSeries:
  """Time series arrays for analysis."""

  pretest: jnp.ndarray
  test: jnp.ndarray
  pretest_dates: pd.Index
  test_dates: pd.Index


@dataclasses.dataclass
class TreatmentMask:
  """Treatment mask and corresponding geo names."""

  mask: jnp.ndarray
  geos: list[str]


def _get_full_mask(
    treatment_mask: jnp.ndarray,
    placebo_mask: jnp.ndarray,
) -> jnp.ndarray:
  """Returns the full mask for a GeoX experiment."""
  mask = jnp.zeros_like(treatment_mask)
  control_indices = jnp.argwhere(treatment_mask == 0).reshape(-1)
  return mask.at[control_indices].set(placebo_mask)


def _prepare_data(
    data: pd.DataFrame,
    analysis_config: api.AnalysisConfig,
) -> pd.DataFrame:
  """Processes data for experiment analysis."""
  if analysis_config.design.excluded_geos:
    data = data[
        ~data[api.LOCATION].isin(list(analysis_config.design.excluded_geos))
    ]

  if analysis_config.excluded_dates:
    data = data[~data[api.DATE].isin(list(analysis_config.excluded_dates))]

  return data


def _get_time_series(
    data: pd.DataFrame,
    column: str,
    analysis_config: api.AnalysisConfig,
) -> TimeSeries:
  """Extracts pre-test and test time series for a given column."""
  pivoted_data = util.pivot_and_sort_data(data, column)
  if analysis_config.pretest_end_date is not None:
    pretest_data = pivoted_data[
        pivoted_data.index <= analysis_config.pretest_end_date
    ]
  else:
    pretest_data = pivoted_data[
        pivoted_data.index < analysis_config.analysis_start_date
    ]
  pretest = jnp.array(pretest_data.values)
  test_data = pivoted_data[
      (pivoted_data.index >= analysis_config.analysis_start_date)
      & (pivoted_data.index <= analysis_config.analysis_end_date)
  ]
  test = jnp.array(test_data.values)
  return TimeSeries(
      pretest=pretest,
      test=test,
      pretest_dates=pretest_data.index,
      test_dates=test_data.index,
  )


def _get_effective_constraints(design_obj: api.Design) -> api.Constraints:
  """Returns constraints combining original inputs and automated exclusions."""
  if design_obj.constraints is None:
    analysis_constraints = api.Constraints()
  else:
    analysis_constraints = copy.deepcopy(design_obj.constraints)
  if design_obj.excluded_geos:
    analysis_constraints.excluded_geos.update(design_obj.excluded_geos)
  if design_obj.excluded_dates:
    analysis_constraints.excluded_dates.update(design_obj.excluded_dates)
  return analysis_constraints


def _get_placebo_masks(
    design_obj: api.Design,
    treatment: TreatmentMask,
    design_config: api.DesignConfig,
    analysis_config: api.AnalysisConfig,
    key: jax.Array,
    methodology: base.CounterfactualMethodology,
) -> jnp.ndarray:
  """Generates placebo masks for a GeoX experiment.

  Args:
    design_obj: The experiment design.
    treatment: The treatment mask and treatment geo names.
    design_config: The design config used to generate placebo candidates.
    analysis_config: The analysis config.
    key: The JAX PRNG key.
    methodology: The counterfactual methodology used to rank placebo
      candidates by out-of-sample R-squared.

  Returns:
    (N_placebos, N_geos) Placebo masks.
  """
  # TODO: Forward `methodology` to the candidate generators below
  # so placebo candidate compatibility checks use the same methodology instance
  # once cl/1007828737 (which adds the `methodology` argument) is submitted.
  if design_obj.data is None:
    raise ValueError('Design data is required for placebo mask generation.')

  analysis_constraints = _get_effective_constraints(design_obj)

  placebo_data = design_obj.data[
      ~design_obj.data[api.LOCATION].isin(treatment.geos)
  ]
  processed_placebo_data = design.prepare_data(
      data=placebo_data,
      experiment_duration=design_config.experiment_duration,
      constraints=analysis_constraints,  # pyrefly: ignore[bad-argument-type]
      time_granularity=design_config.time_granularity,
  )

  if design_config.geo_assignment_rule == api.GeoAssignmentRule.RANDOM:
    placebo_masks_without_treatment_geos = (
        generate_candidates.get_random_candidates(
            filtered_data=processed_placebo_data.filtered_data,
            design_config=design_config,
            constraints=analysis_constraints,  # pyrefly: ignore[bad-argument-type]
            key=key,
            selection_train=processed_placebo_data.selection_train,
            selection_train_spend=processed_placebo_data.selection_train_spend,
        )
    )
  elif (
      design_config.geo_assignment_rule
      == api.GeoAssignmentRule.STRATIFIED_SAMPLING
  ):
    if design_obj.geo_stratum_labels is None:
      raise ValueError(
          'geo_stratum_labels is required for stratified sampling.'
      )
    placebo_masks_without_treatment_geos = (
        generate_candidates.get_stratified_sampling_candidates(
            selection_train=processed_placebo_data.selection_train,
            filtered_data=processed_placebo_data.filtered_data,
            design_config=design_config,
            constraints=analysis_constraints,  # pyrefly: ignore[bad-argument-type]
            geo_stratum_labels=design_obj.geo_stratum_labels[
                treatment.mask == 0
            ],
            key=key,
            selection_train_spend=processed_placebo_data.selection_train_spend,
        )
    )
  else:
    raise ValueError(
        f'Unsupported geo assignment rule: {design_config.geo_assignment_rule}'
    )

  experiment_types = _get_experiment_types(design_config)
  cell_ids = jnp.array(
      [util.cell_id_from_cell_name(cell) for cell in experiment_types.keys()]
  )

  # Compute R2 for all placebo candidates on T1
  r2_scores = methodology.get_r2(
      data_pre=processed_placebo_data.selection_train,
      data_val=processed_placebo_data.selection_eval,
      treatment_masks=placebo_masks_without_treatment_geos,
      cell_ids=cell_ids,
  )
  r2_scores_agg = jnp.min(r2_scores, axis=1)

  # Filter by R2 threshold
  error_message = (
      'Insufficient valid placebo candidates (found {count} distinct, required'
      ' at least {min_count_error}). Only placebo designs with '
      'an out-of-sample R-squared score >= {min_r2} are '
      'kept for analysis. This is usually caused by a small number of control '
      'geos, which limits the number of distinct placebo designs, or by '
      'heterogeneity and volatility among geos, such that the exchangeability '
      'assumption among geos is violated. Consider providing more stationary '
      "pre-test data or lowering the 'min_placebo_r2' threshold in your "
      'AnalysisConfig.'
  )

  warning_message = (
      'Low number of valid placebo candidates (found {count} distinct,'
      ' recommended at least {min_count_warning}). Only placebo designs with an'
      ' out-of-sample R-squared score >= {min_r2} were kept. This is usually'
      ' caused by a small number of control geos, which limits the number of'
      ' distinct placebo designs, or by heterogeneity and volatility among'
      ' geos. Confidence intervals and p-values may be less reliable as a'
      ' result. Consider providing more stationary pre-test data or lowering'
      " the 'min_placebo_r2' threshold in your AnalysisConfig."
  )

  valid_mask = util.filter_by_r2(
      r2_scores=r2_scores_agg,
      min_r2=analysis_config.min_placebo_r2,
      min_count_error=analysis_config.min_placebo_count_error,
      min_count_warning=analysis_config.min_placebo_count_warning,
      error_message=error_message,
      warning_message=warning_message,
  )

  valid_placebos = placebo_masks_without_treatment_geos[valid_mask]
  valid_r2 = r2_scores_agg[valid_mask]

  # Sort by R2 descending
  indices = jnp.argsort(valid_r2)[::-1]
  selected_subset = valid_placebos[indices[: analysis_config.n_top_placebos]]

  if analysis_config.use_absolute_placebo_statistics:
    n_placebo = selected_subset.shape[0]
    alpha = cast(float, analysis_config.alpha)
    # Finite bounds require ceil((1 - tail) * (J + 1)) <= J, i.e.,
    # J >= (1 - tail) / tail, with tail = alpha for two-sided and 2 * alpha for
    # one-sided bounds. The tolerance guards against float rounding.
    if analysis_config.test_type == api.TestType.TWO_SIDED:
      tail = alpha
    else:
      tail = 2.0 * alpha
    min_placebo_count = math.ceil((1.0 - tail) / tail - 1e-9)
    if n_placebo < min_placebo_count:
      logging.warning(
          'Number of placebos (%d) is below the minimum (%d) required for'
          ' finite confidence intervals at alpha=%s with'
          ' use_absolute_placebo_statistics=True. Confidence intervals are'
          ' unbounded. Consider a larger alpha or more valid placebos.',
          n_placebo,
          min_placebo_count,
          alpha,
      )

  return jax.vmap(_get_full_mask, in_axes=(None, 0))(
      treatment.mask, selected_subset
  )


def _prepare_design_config(
    analysis_config: api.AnalysisConfig,
) -> api.DesignConfig:
  """Prepares the design config for analysis."""
  if analysis_config.design.design_config is None:
    raise ValueError('Design config is required for analysis.')

  design_config = dataclasses.replace(
      analysis_config.design.design_config,
      n_candidates=analysis_config.n_placebo_candidates,
  )

  if analysis_config.alpha is None:
    analysis_config.alpha = design_config.alpha

  if analysis_config.test_type is None:
    analysis_config.test_type = design_config.test_type

  return design_config


def _get_experiment_types(
    design_config: api.DesignConfig,
) -> dict[str, api.ExperimentType]:
  """Extracts experiment types for analysis."""
  experiment_types = design_config.experiment_types
  if isinstance(experiment_types, api.ExperimentType):
    experiment_types = {api.CELL_1: experiment_types}

  return experiment_types


def _get_treatment_mask(
    data: pd.DataFrame,
    design_obj: api.Design,
) -> TreatmentMask:
  """Creates a treatment mask and returns treatment geo names."""
  geos = sorted(data[api.LOCATION].unique())
  geo_to_idx = {geo: i for i, geo in enumerate(geos)}
  treatment_mask = np.zeros(len(geos), dtype=np.float32)
  all_treatment_geos = set()

  for cell_name, per_cell_design in design_obj.designs.items():
    cell_id = util.cell_id_from_cell_name(cell_name)
    cell_geos = per_cell_design.treatment_geos
    all_treatment_geos.update(cell_geos)
    for geo in cell_geos:
      treatment_mask[geo_to_idx[geo]] = float(cell_id)

  treatment_geos = sorted(list(all_treatment_geos))
  return TreatmentMask(mask=jnp.array(treatment_mask), geos=treatment_geos)


def _get_estimated_bau_spend_holdback(
    treatment_mask: np.ndarray,
    control_mask: np.ndarray,
    pretest_conversions: jnp.ndarray,
    test_spend: jnp.ndarray,
) -> Optional[float]:
  """Computes estimated BAU spend for a HOLDBACK experiment."""
  treatment_pretest_conversions = jnp.sum(
      pretest_conversions[:, treatment_mask]
  )
  control_pretest_conversions = jnp.sum(pretest_conversions[:, control_mask])

  if treatment_pretest_conversions <= 0:
    return None

  treatment_test_spend = jnp.sum(test_spend[:, treatment_mask])
  control_predicted_spend = (
      control_pretest_conversions / treatment_pretest_conversions
  ) * treatment_test_spend

  estimated_bau_spend = treatment_test_spend + control_predicted_spend
  return float(estimated_bau_spend)


def _get_estimated_bau_spend_go_dark_or_heavy_up(
    treatment_mask: np.ndarray,
    control_mask: np.ndarray,
    test_spend: jnp.ndarray,
    result: Optional[base.MethodologyAnalysisResult] = None,
) -> Optional[float]:
  """Computes estimated BAU spend for a GO_DARK or HEAVY_UP experiment."""
  num_treatment_geos = jnp.sum(treatment_mask.astype(jnp.float32))
  num_control_geos = jnp.sum(control_mask.astype(jnp.float32))

  if num_treatment_geos == 0 or num_control_geos == 0:
    return None

  if result is None or result.counterfactual_spend is None:
    return None

  counterfactual_spend = cast(jnp.ndarray, result.counterfactual_spend)
  if jnp.sum(counterfactual_spend) <= 0:
    return None

  control_test_spend = jnp.sum(test_spend[:, control_mask])
  treatment_predicted_spend = jnp.sum(counterfactual_spend)
  return float(control_test_spend + treatment_predicted_spend)


def _get_estimated_bau_spend(
    analysis_config: api.AnalysisConfig,
    cell: str,
    geos: list[str],
    spend: dict[str, TimeSeries],
    conversions: TimeSeries,
    experiment_type: api.ExperimentType,
    result: Optional[base.MethodologyAnalysisResult] = None,
) -> Optional[float]:
  """Computes estimated BAU spend for a cell during the test period."""
  if cell not in spend:
    return None

  cell_spend = spend[cell]
  pretest_dates = cell_spend.pretest_dates
  test_dates = cell_spend.test_dates

  num_pretest_days = len(pretest_dates)
  num_test_days = len(test_dates)

  if num_pretest_days == 0 or num_test_days == 0:
    return None

  cell_design = analysis_config.design.designs.get(cell)
  if not cell_design or not cell_design.treatment_geos:
    return None
  treatment_mask = np.array([geo in cell_design.treatment_geos for geo in geos])
  control_mask = np.array(
      [geo in analysis_config.design.control_geos for geo in geos]
  )

  if experiment_type == api.ExperimentType.HOLDBACK:
    return _get_estimated_bau_spend_holdback(
        treatment_mask=treatment_mask,
        control_mask=control_mask,
        pretest_conversions=conversions.pretest,
        test_spend=cell_spend.test,
    )

  if experiment_type in (
      api.ExperimentType.GO_DARK,
      api.ExperimentType.HEAVY_UP,
  ):
    return _get_estimated_bau_spend_go_dark_or_heavy_up(
        treatment_mask=treatment_mask,
        control_mask=control_mask,
        test_spend=cell_spend.test,
        result=result,
    )

  return None


def _get_geo_spend(
    cell_spend: TimeSeries,
    cell_id: int,
    geos: Sequence[str],
    treatment_mask: jnp.ndarray,
) -> api.GeoSpend:
  """Returns observed and counterfactual daily spend per treatment geo.

  Args:
    cell_spend: Pre-test and test spend time series over all geos for the cell.
    cell_id: Numeric cell id in `treatment_mask`.
    geos: All geos in the order of the spend columns.
    treatment_mask: (N,) Group of each geo in the order of `geos`: 0.0 for
      control geos, the cell id for treatment geos. Passed to
      `tbr.compute_geo_counterfactual_spend` to identify the control geos whose
      mean spend predicts each treatment geo's counterfactual spend.

  Returns:
    Observed and counterfactual date x treatment-geo spend DataFrames.
  """
  geo_idx = np.flatnonzero(np.asarray(treatment_mask) == cell_id)
  treatment_geos = [geos[int(i)] for i in geo_idx]
  dates = cell_spend.pretest_dates.append(cell_spend.test_dates)
  # TODO: Support non-TBR counterfactual spends to handle
  # calibration with other Meridian GeoX methodologies.
  counterfactual_test = tbr.compute_geo_counterfactual_spend(
      cell_spend.pretest, cell_spend.test, treatment_mask
  )
  observed = np.concatenate([cell_spend.pretest, cell_spend.test])[:, geo_idx]
  counterfactual = np.concatenate([cell_spend.pretest, counterfactual_test])[
      :, geo_idx
  ]
  return api.GeoSpend(
      observed=pd.DataFrame(observed, index=dates, columns=treatment_geos),
      counterfactual=pd.DataFrame(
          counterfactual, index=dates, columns=treatment_geos
      ),
  )


def _get_analysis_summary(
    methodology_results: dict[str, base.MethodologyAnalysisResult],
    pretest_dates: pd.Index,
    test_dates: pd.Index,
    analysis_config: api.AnalysisConfig,
    geos: list[str],
    spend: dict[str, TimeSeries],
    conversions: TimeSeries,
    experiment_types: dict[str, api.ExperimentType],
    treatment_mask: jnp.ndarray,
    quality_check_result: Optional[api.QualityCheckResult] = None,
) -> api.AnalysisResult:
  """Converts raw analysis results into an AnalysisResult object."""
  results = {}
  full_dates = pretest_dates.append(test_dates)

  for cell, methodology_result in methodology_results.items():
    cumulative_lift = pd.DataFrame(
        data=methodology_result.cumulative_lift_with_cis,
        index=test_dates,
        columns=['lift', 'lower_bound', 'upper_bound'],
    )

    cumulative_icpd = None
    if methodology_result.cumulative_icpd_with_cis is not None:
      cumulative_icpd = pd.DataFrame(
          data=methodology_result.cumulative_icpd_with_cis,
          index=test_dates,
          columns=['icpd', 'lower_bound', 'upper_bound'],
      )

    counterfactual_conversions = pd.DataFrame(
        data=methodology_result.counterfactual_conversions_with_cis,
        index=full_dates,
        columns=['observed', 'counterfactual', 'lower_bound', 'upper_bound'],
    )

    pointwise_difference = pd.DataFrame(
        data=methodology_result.pointwise_difference_with_cis,
        index=full_dates,
        columns=['difference', 'lower_bound', 'upper_bound'],
    )

    descriptive_metrics = api.DescriptiveMetrics(
        estimated_bau_spend=_get_estimated_bau_spend(
            analysis_config=analysis_config,
            cell=cell,
            geos=geos,
            spend=spend,
            conversions=conversions,
            experiment_type=experiment_types[cell],
            result=methodology_result,
        )
    )

    results[cell] = api.AnalysisMetrics(
        lift=methodology_result.lift,
        percent_lift=methodology_result.percent_lift,
        cumulative_lift=cumulative_lift,
        counterfactual_conversions=counterfactual_conversions,
        pointwise_difference=pointwise_difference,
        icpd=methodology_result.icpd,
        cumulative_icpd=cumulative_icpd,
        descriptive_metrics=descriptive_metrics,
    )

  geo_spend = {
      cell: _get_geo_spend(
          cell_spend=spend[cell],
          cell_id=util.cell_id_from_cell_name(cell),
          geos=geos,
          treatment_mask=treatment_mask,
      )
      for cell in methodology_results
      if cell in spend
  } or None

  excluded_geos = (
      set(analysis_config.design.excluded_geos)
      if analysis_config.design.excluded_geos
      else set()
  )

  excluded_dates = (
      set(analysis_config.excluded_dates)
      if analysis_config.excluded_dates
      else set()
  )
  if (
      quality_check_result is not None
      and quality_check_result.quality_check_config.exclude_outlier_dates
      and quality_check_result.outlier_dates
  ):
    excluded_dates.update(quality_check_result.outlier_dates)

  covariance = base.compute_pointwise_covariance(
      t_placebos=[
          r.signed_t_placebo_pointwise for r in methodology_results.values()
      ],
      scales=[r.t_placebo_scale for r in methodology_results.values()],
      use_absolute_placebo_statistics=(
          analysis_config.use_absolute_placebo_statistics
      ),
  )
  covariance_index = pd.MultiIndex.from_product(
      [list(methodology_results.keys()), test_dates], names=['cell', api.DATE]
  )
  pointwise_difference_covariance = pd.DataFrame(
      np.array(covariance), index=covariance_index, columns=covariance_index
  )

  return api.AnalysisResult(
      results=results,
      analysis_config=analysis_config,
      excluded_geos=excluded_geos,
      excluded_dates=excluded_dates,
      quality_check_result=quality_check_result,
      calibration_metrics=api.CalibrationMetrics(
          geo_spend=geo_spend,
          pointwise_difference_covariance=pointwise_difference_covariance,
      ),
  )


def analyze(
    data: pd.DataFrame,
    analysis_config: api.AnalysisConfig,
    # An option to enable and configure automatic data quality checks.
    data_quality_check_config: api.QualityCheckConfig = api.QualityCheckConfig(),
) -> api.AnalysisResult:
  """Analyzes a GeoX experiment."""

  data = data.copy()
  data.columns = data.columns.astype(str).str.lower()

  error_messages: list[str] = validation.validate_analysis_input(
      data, analysis_config
  )
  if error_messages:
    raise ValueError(f'Data validation failed: {error_messages}')

  # 1. Prepare configuration.
  design_config = _prepare_design_config(analysis_config)
  experiment_types = _get_experiment_types(design_config)
  # Resolve the counterfactual methodology up front so that unsupported
  # methodologies fail fast, before placebo generation.
  methodology = registry.get_methodology(design_config.methodology)

  # 2. Prepare data and masks.
  data = _prepare_data(data, analysis_config)
  treatment = _get_treatment_mask(data, analysis_config.design)

  # Run data quality checks.
  quality_result = data_quality.check_analysis_data_quality(
      data,
      analysis_config,
      data_quality_check_config,
  )

  # Filter out outlier dates identified in the quality check, if configured.
  if (
      quality_result.outlier_dates
      and data_quality_check_config.exclude_outlier_dates
  ):
    data = data[~data[api.DATE].isin(list(quality_result.outlier_dates))]

  # 3. Extract time series arrays.
  conversions = _get_time_series(data, api.CONVERSIONS, analysis_config)

  spend = {}
  if design_config.cell_count == 1:
    if api.SPEND in data.columns:
      spend[api.CELL_1] = _get_time_series(data, api.SPEND, analysis_config)
  elif design_config.cell_count > 1:
    for col in data.columns:
      if re.match(api.MULTICELL_SPEND_REGEX, col):
        cell_name = col[len('spend_') :]  # Removes "spend_" prefix.
        spend[cell_name] = _get_time_series(data, col, analysis_config)

  # 4. Generate placebo masks.
  # We use a key derived from the design config seed to ensure that placebo
  # mask generation is deterministic but distinct from the design phase.
  # We use a fold-in of a constant value to distinguish this key from others.
  # TODO: After refactoring to move placebo design generation to
  # the design phase, replace the constant fold-in with key splitting.
  analysis_key = jax.random.fold_in(jax.random.key(design_config.seed), 12345)
  placebo_masks = _get_placebo_masks(
      design_obj=analysis_config.design,
      treatment=treatment,
      design_config=design_config,
      analysis_config=analysis_config,
      key=analysis_key,
      methodology=methodology,
  )

  # 5. Run methodology analysis.
  methodology_results = {}
  spec = api.GRANULARITY_SPECS[design_config.time_granularity]
  n_experiment_periods = spec.to_periods(design_config.experiment_duration)
  pretest_train = conversions.pretest[:-n_experiment_periods]
  pretest_val = conversions.pretest[-n_experiment_periods:]

  for cell, experiment_type in experiment_types.items():
    methodology_results[cell] = methodology.analyze(
        pretest_train_conversions=pretest_train,
        pretest_val_conversions=pretest_val,
        test_conversions=conversions.test,
        treatment_mask=treatment.mask,
        placebo_masks=placebo_masks,
        alpha=analysis_config.alpha,  # pyrefly: ignore[bad-argument-type]
        experiment_type=experiment_type,
        test_type=analysis_config.test_type,  # pyrefly: ignore[bad-argument-type]
        treatment_cell_id=util.cell_id_from_cell_name(cell),
        pretest_spend=spend[cell].pretest if cell in spend else None,
        test_spend=spend[cell].test if cell in spend else None,
        use_absolute_placebo_statistics=(
            analysis_config.use_absolute_placebo_statistics
        ),
    )

  geos = sorted(data[api.LOCATION].unique())

  # 6. Package and return results.
  return _get_analysis_summary(
      methodology_results=methodology_results,
      pretest_dates=conversions.pretest_dates,
      test_dates=conversions.test_dates,
      analysis_config=analysis_config,
      geos=geos,
      spend=spend,
      conversions=conversions,
      experiment_types=experiment_types,
      treatment_mask=treatment.mask,
      quality_check_result=quality_result,
  )


def _fill_ci_band(
    ax: plt.Axes,
    index: pd.Index,
    low: pd.Series,
    high: pd.Series,
    y_min: float,
    y_max: float,
    buffer: float,
    color: str,
    label: str,
) -> None:
  """Fills a confidence band, drawing infinite bounds to the plot edges."""
  capped_low = np.where(low == -np.inf, y_min - buffer, low)
  capped_high = np.where(high == np.inf, y_max + buffer, high)
  ax.fill_between(
      index,
      capped_low,
      capped_high,
      where=(capped_low <= capped_high),
      alpha=0.25,
      color=color,
      label=label,
  )


def plot_analysis(analysis_result: api.AnalysisResult):
  """Visualizes the 4-plot suite with divided timelines."""
  sns.set_style('whitegrid')
  start_dt = analysis_result.analysis_config.analysis_start_date
  has_icpd = any(
      m.cumulative_icpd is not None for m in analysis_result.results.values()
  )
  n_rows = 3 + has_icpd

  cells = sorted(analysis_result.results.keys())
  color_b = 'tab:blue'
  color_g = 'tab:green'
  color_o = 'tab:orange'

  for cell_id in cells:
    _, axes = plt.subplots(
        n_rows,
        1,
        figsize=(15, 7 * n_rows),
        squeeze=False,
        constrained_layout=True,
        gridspec_kw={'hspace': 0.3},
    )

    metrics = analysis_result.results[cell_id]

    # 1. Initialize local min/max for Y-axis scaling for the current cell.
    local_min_cf, local_max_cf = np.inf, -np.inf
    local_min_pw, local_max_pw = np.inf, -np.inf
    local_min_l, local_max_l = np.inf, -np.inf
    local_min_i, local_max_i = np.inf, -np.inf

    # 2. Collect all finite values to determine local y-limits.
    # Observed vs. Counterfactual
    df_cf = metrics.counterfactual_conversions
    df_cf_test = df_cf[df_cf.index >= start_dt].copy()
    low_cf = df_cf_test['lower_bound']
    high_cf = df_cf_test['upper_bound']
    valid_obs = df_cf['observed'][np.isfinite(df_cf['observed'])]
    valid_cf = df_cf['counterfactual'][np.isfinite(df_cf['counterfactual'])]
    valid_low_cf = low_cf[np.isfinite(low_cf)]
    valid_high_cf = high_cf[np.isfinite(high_cf)]
    all_finite_cf = pd.concat(
        [valid_obs, valid_cf, valid_low_cf, valid_high_cf]
    )
    if not all_finite_cf.empty:
      local_min_cf = all_finite_cf.min()
      local_max_cf = all_finite_cf.max()

    # Pointwise Differences
    df_pw = metrics.pointwise_difference
    df_pw_test = df_pw[df_pw.index >= start_dt].copy()
    low_pw = df_pw_test['lower_bound']
    high_pw = df_pw_test['upper_bound']
    valid_diff = df_pw['difference'][np.isfinite(df_pw['difference'])]
    valid_low_pw = low_pw[np.isfinite(low_pw)]
    valid_high_pw = high_pw[np.isfinite(high_pw)]
    all_finite_pw = pd.concat([valid_diff, valid_low_pw, valid_high_pw])
    if not all_finite_pw.empty:
      local_min_pw = all_finite_pw.min()
      local_max_pw = all_finite_pw.max()

    # Cumulative Lift
    df_l_test = metrics.cumulative_lift[
        metrics.cumulative_lift.index >= start_dt
    ]
    low_l = df_l_test['lower_bound']
    high_l = df_l_test['upper_bound']
    valid_lift = df_l_test['lift'][np.isfinite(df_l_test['lift'])]
    valid_low_l = low_l[np.isfinite(low_l)]
    valid_high_l = high_l[np.isfinite(high_l)]
    all_finite_l = pd.concat([valid_lift, valid_low_l, valid_high_l])
    if not all_finite_l.empty:
      local_min_l = all_finite_l.min()
      local_max_l = all_finite_l.max()

    # Cumulative iCPD
    if has_icpd and metrics.cumulative_icpd is not None:
      df_i_test = metrics.cumulative_icpd[
          metrics.cumulative_icpd.index >= start_dt
      ]
      low_i = df_i_test['lower_bound']
      high_i = df_i_test['upper_bound']
      valid_icpd = df_i_test['icpd'][np.isfinite(df_i_test['icpd'])]
      valid_low_i = low_i[np.isfinite(low_i)]
      valid_high_i = high_i[np.isfinite(high_i)]
      all_finite_vals = pd.concat([valid_icpd, valid_low_i, valid_high_i])
      if not all_finite_vals.empty:
        local_min_i = all_finite_vals.min()
        local_max_i = all_finite_vals.max()

    # 3. Calculate and Set Y-limits.
    def calculate_ylim(local_min, local_max):
      if local_min == np.inf:  # No finite data found
        return 0, 1, 0.15
      y_range = local_max - local_min
      buffer = max(1, y_range * 0.15)
      y_min_final = local_min - buffer
      y_max_final = local_max + buffer
      return y_min_final, y_max_final, buffer

    y_min_cf_final, y_max_cf_final, buffer_cf = calculate_ylim(
        local_min_cf, local_max_cf
    )
    axes[0, 0].set_ylim(y_min_cf_final, y_max_cf_final)

    y_min_pw_final, y_max_pw_final, buffer_pw = calculate_ylim(
        local_min_pw, local_max_pw
    )
    axes[1, 0].set_ylim(y_min_pw_final, y_max_pw_final)

    y_min_l_final, y_max_l_final, buffer_l = calculate_ylim(
        local_min_l, local_max_l
    )
    axes[2, 0].set_ylim(y_min_l_final, y_max_l_final)

    y_min_i_final, y_max_i_final, buffer_i = calculate_ylim(
        local_min_i, local_max_i
    )
    if has_icpd:
      axes[3, 0].set_ylim(y_min_i_final, y_max_i_final)

    # --- Plot 1: Observed vs. Counterfactual (Full Timeline) ---
    ax_diag = axes[0, 0]
    df_cf = metrics.counterfactual_conversions
    ax_diag.plot(
        df_cf.index,
        df_cf['observed'],
        label=f'Observed conversions of {cell_id}',
        color=color_b,
        linewidth=2.5,
    )
    ax_diag.plot(
        df_cf.index,
        df_cf['counterfactual'],
        label=f'Counterfactual conversions of {cell_id}',
        color=color_g,
        linewidth=2.5,
    )
    df_cf_test = df_cf[df_cf.index >= start_dt].copy()
    _fill_ci_band(
        ax_diag,
        df_cf_test.index,
        df_cf_test['lower_bound'],
        df_cf_test['upper_bound'],
        y_min_cf_final,
        y_max_cf_final,
        buffer_cf,
        color_g,
        f'Confidence interval on counterfactual conversions of {cell_id}',
    )

    # --- Plot 2: Pointwise Differences (Full Timeline) ---
    ax_pw = axes[1, 0]
    df_pw = metrics.pointwise_difference
    ax_pw.plot(
        df_pw.index,
        df_pw['difference'],
        label=f'Pointwise difference of {cell_id}',
        color=color_o,
        linewidth=2.5,
    )
    df_pw_test = df_pw[df_pw.index >= start_dt].copy()
    _fill_ci_band(
        ax_pw,
        df_pw_test.index,
        df_pw_test['lower_bound'],
        df_pw_test['upper_bound'],
        y_min_pw_final,
        y_max_pw_final,
        buffer_pw,
        color_o,
        f'Confidence interval of {cell_id}',
    )

    # --- Plot 3: Cumulative Lift (Test Period Only) ---
    ax_l = axes[2, 0]
    df_l_test = metrics.cumulative_lift[
        metrics.cumulative_lift.index >= start_dt
    ]
    ax_l.plot(
        df_l_test.index,
        df_l_test['lift'],
        label=f'Cumulative lift of {cell_id}',
        color=color_b,
        linewidth=2.5,
    )
    _fill_ci_band(
        ax_l,
        df_l_test.index,
        df_l_test['lower_bound'],
        df_l_test['upper_bound'],
        y_min_l_final,
        y_max_l_final,
        buffer_l,
        color_b,
        f'Confidence interval of {cell_id}',
    )

    # --- Plot 4: Cumulative iCPD (Test Period Only) ---
    if has_icpd and metrics.cumulative_icpd is not None:
      ax_i = axes[3, 0]
      df_i_test = metrics.cumulative_icpd[
          metrics.cumulative_icpd.index >= start_dt
      ]
      ax_i.plot(
          df_i_test.index,
          df_i_test['icpd'],
          label=f'Cumulative iCPD of {cell_id}',
          color=color_b,
          linewidth=2.5,
      )
      _fill_ci_band(
          ax_i,
          df_i_test.index,
          df_i_test['lower_bound'],
          df_i_test['upper_bound'],
          y_min_i_final,
          y_max_i_final,
          buffer_i,
          color_b,
          f'Confidence interval of {cell_id}',
      )

    # Final Layout Formatting with Divider
    pretest_end_date = analysis_result.analysis_config.pretest_end_date
    for j, ax in enumerate(axes.flatten()):
      ax.axvline(
          start_dt,
          color='grey',
          linestyle='--',
          linewidth=1.5,
          alpha=0.8,
          label='Test start date',
      )  # Period Divider

      # Add pretest end line for the first two plots if it is set.
      if pretest_end_date is not None and j < 2:
        ax.axvline(
            pretest_end_date,
            color='grey',
            linestyle='-',
            linewidth=1.5,
            alpha=0.8,
            label='Pretest end date',
        )

      # Deduplicate labels in the legend
      handles, labels = ax.get_legend_handles_labels()
      unique_labels = {}
      for handle, label in zip(handles, labels):
        unique_labels[label] = handle
      ax.legend(
          unique_labels.values(),
          unique_labels.keys(),
          bbox_to_anchor=(1.02, 1),
          loc='upper left',
          frameon=False,
      )
      ax.grid(
          True,
          which='major',
          axis='both',
          linestyle=':',
          alpha=0.6,
          linewidth=0.8,
      )
      ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
      ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7, prune='both'))

    # Set Ordered Titles and Labels
    axes[0, 0].set_title(
        f'Observed vs. Counterfactual total conversions ({cell_id})',
        fontsize=14,
    )
    axes[0, 0].set_ylabel('Total conversions')
    axes[1, 0].set_title(
        f'Pointwise differences time series ({cell_id})', fontsize=14
    )
    axes[1, 0].set_ylabel('Pointwise differences')
    axes[2, 0].set_title(
        f'Cumulative lift time series ({cell_id})', fontsize=14
    )
    axes[2, 0].set_ylabel('Cumulative incremental conversions')
    if has_icpd:
      axes[3, 0].set_title(
          f'Cumulative iCPD time series ({cell_id})', fontsize=14
      )
      axes[3, 0].set_ylabel('Cumulative iCPD')

  plt.show()
