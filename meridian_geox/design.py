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

"""GeoX design library API."""

import copy
import dataclasses
import datetime
import logging
import re
from typing import Any, Callable, Optional
import uuid

import jax
import jax.numpy as jnp
from matplotlib import ticker
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from meridian_geox import api
from meridian_geox import generate_candidates
from meridian_geox import util
from meridian_geox import validation
from meridian_geox.data_quality import data_quality
from meridian_geox.methodology import registry
# Imported for its side effect of registering TbrMethodology with the registry.
from meridian_geox.methodology import tbr  # pylint: disable=unused-import
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns


@dataclasses.dataclass
class ProcessedData:
  """Processed data for experiment design."""

  selection_train: api.JnpArray
  selection_eval: api.JnpArray
  estimation_train: api.JnpArray
  estimation_eval: api.JnpArray
  # Training period to generate candidates.
  training_period: list[api.Timestamp]
  # Filtered data used for design.
  filtered_data: pd.DataFrame
  # Spend data for slope check, keyed by cell name.
  selection_train_spend: dict[str, api.JnpArray] = dataclasses.field(
      default_factory=dict
  )
  # Evaluation spend data for budget calculation, keyed by cell name.
  estimation_eval_spend: dict[str, api.JnpArray] = dataclasses.field(
      default_factory=dict
  )


@dataclasses.dataclass
class ScoredCandidates:
  """Scored candidates for experiment design.

  Attributes:
    candidates: (n_candidates, geos) Geo assignment for each candidate.
    mde_abs: (n_candidates, k_cells) Absolute MDE for each candidate.
    mde_pct: (n_candidates, k_cells) Relative MDE (percentage) for each
      candidate.
    p_values: (n_candidates, k_cells) The AA p-value for each candidate.
    r2_scores: (n_candidates, k_cells) The out of sample R2 score for each
      candidate.
    observed_conversions: (n_candidates, k_cells, n_dates) Observed conversions
      for each candidate.
    counterfactual_conversions: (n_candidates, k_cells, n_dates) Counterfactual
      conversions for each candidate.
  """

  candidates: jnp.ndarray
  mde_abs: jnp.ndarray
  mde_pct: jnp.ndarray
  p_values: jnp.ndarray
  r2_scores: jnp.ndarray
  observed_conversions: jnp.ndarray
  counterfactual_conversions: jnp.ndarray


def _filter_by_constraints(
    data: pd.DataFrame,
    constraints: Optional[api.Constraints],
) -> pd.DataFrame:
  """Filters data by excluding geos and dates specified in constraints."""
  if constraints is None:
    return data
  filtered_data = data.copy()
  if constraints.excluded_geos:
    filtered_data = filtered_data[
        ~filtered_data[api.LOCATION].isin(list(constraints.excluded_geos))
    ]
  if constraints.excluded_dates:
    filtered_data = filtered_data[
        ~filtered_data[api.DATE].isin(list(constraints.excluded_dates))
    ]
  return filtered_data


def _prepare_design_constraints(
    constraints: api.Constraints,
    quality_result: api.QualityCheckResult,
    quality_config: api.QualityCheckConfig,
) -> api.Constraints:
  """Helper to get a copy of constraints updated with outlier exclusions."""
  augmented_constraints = copy.deepcopy(constraints)
  if quality_result.outlier_geos and quality_config.exclude_geos_no_response:
    augmented_constraints.excluded_geos.update(quality_result.outlier_geos)
  if quality_result.outlier_dates and quality_config.exclude_outlier_dates:
    augmented_constraints.excluded_dates.update(quality_result.outlier_dates)
  return augmented_constraints


def prepare_data(
    data: pd.DataFrame,
    experiment_duration: datetime.timedelta,
    constraints: api.Constraints,
    time_granularity: api.TimeGranularity = api.TimeGranularity.DAILY,
) -> ProcessedData:
  """Processes data for experiment design."""
  data = _filter_by_constraints(data, constraints)

  # T0: Training period (for selecting designs).
  # T1: Validation period (for selecting designs).
  # T2: Estimation period (for calculating MDE).
  # For selection phase, we train on T0 and eval on T1.
  # For estimation phase, we train on T0 + T1 and eval on T2.
  pivoted_data = util.pivot_and_sort_data(data, api.CONVERSIONS)

  n_dates = len(pivoted_data)

  spec = api.GRANULARITY_SPECS[time_granularity]
  n_experiment_periods = spec.to_periods(experiment_duration)
  t2_start_idx = n_dates - n_experiment_periods
  t1_start_idx = t2_start_idx - n_experiment_periods

  t0_data = pivoted_data.iloc[:t1_start_idx]
  t1_data = pivoted_data.iloc[t1_start_idx:t2_start_idx]
  t2_data = pivoted_data.iloc[t2_start_idx:]

  estimation_train_data = pivoted_data.iloc[:t2_start_idx]

  selection_train_spend = {}
  estimation_eval_spend = {}
  if api.SPEND in data.columns:
    pivoted_spend = util.pivot_and_sort_data(data, api.SPEND)
    t0_spend = pivoted_spend.iloc[:t1_start_idx]
    t2_spend = pivoted_spend.iloc[t2_start_idx:]
    selection_train_spend[api.CELL_1] = jnp.array(t0_spend.values)
    estimation_eval_spend[api.CELL_1] = jnp.array(t2_spend.values)
  elif any(re.match(api.MULTICELL_SPEND_REGEX, col) for col in data.columns):
    for col in data.columns:
      if re.match(api.MULTICELL_SPEND_REGEX, col):
        cell_name = col[6:]  # Removes "spend_" prefix.
        pivoted_spend = util.pivot_and_sort_data(data, col)
        t0_spend = pivoted_spend.iloc[:t1_start_idx]
        t2_spend = pivoted_spend.iloc[t2_start_idx:]
        selection_train_spend[cell_name] = jnp.array(t0_spend.values)
        estimation_eval_spend[cell_name] = jnp.array(t2_spend.values)

  return ProcessedData(
      selection_train=jnp.array(t0_data.values),
      selection_eval=jnp.array(t1_data.values),
      estimation_train=jnp.array(estimation_train_data.values),
      estimation_eval=jnp.array(t2_data.values),
      training_period=t0_data.index.tolist(),
      filtered_data=data,
      selection_train_spend=selection_train_spend,
      estimation_eval_spend=estimation_eval_spend,
  )


@dataclasses.dataclass
class MdeParams:
  """Parameters for MDE calculation."""

  top_candidates: jnp.ndarray
  z_score_sum: float
  top_indices: jnp.ndarray


def _get_params_for_mde_calculation(
    design_config: api.DesignConfig,
    r2_scores: jnp.ndarray,
    candidates: jnp.ndarray,
) -> MdeParams:
  """Prepares parameters for MDE calculation."""
  # 1. Select top candidates based on out of sample R2.

  # For multicell, we select the minimum R2 score across cells for each
  # candidate.
  r2_scores = jnp.min(r2_scores, axis=1)
  sorted_indices = jnp.argsort(r2_scores)[::-1]
  n_top = min(design_config.n_ranked_candidates, len(r2_scores))
  top_indices = sorted_indices[:n_top]
  top_candidates = candidates[top_indices]

  # 2. Calculate Z-score sum for MDE calculation.
  if design_config.test_type == api.TestType.TWO_SIDED:
    z_alpha = stats.norm.ppf(1 - design_config.alpha / 2)
  else:
    z_alpha = stats.norm.ppf(1 - design_config.alpha)

  z_power = stats.norm.ppf(design_config.power)
  z_score_sum = z_alpha + z_power

  return MdeParams(
      top_candidates=top_candidates,
      z_score_sum=z_score_sum,
      top_indices=top_indices,
  )


def _filter_results_by_aa_test(
    scored_candidates: ScoredCandidates,
    design_config: api.DesignConfig,
) -> ScoredCandidates:
  """Filters designs based on AA test results."""
  is_valid_aa = (
      jnp.min(scored_candidates.p_values, axis=1) >= design_config.alpha
  )

  n_passing = int(jnp.sum(is_valid_aa))

  if n_passing == 0:
    raise api.NoValidCandidatesError(
        'No designs passed the A/A test (p >= alpha).'
    )

  if n_passing < design_config.design_output_count:
    logging.warning(
        'Only %d designs passed the A/A test. Returning all of them.',
        n_passing,
    )

  return ScoredCandidates(
      candidates=scored_candidates.candidates[is_valid_aa],
      mde_abs=scored_candidates.mde_abs[is_valid_aa],
      mde_pct=scored_candidates.mde_pct[is_valid_aa],
      p_values=scored_candidates.p_values[is_valid_aa],
      r2_scores=scored_candidates.r2_scores[is_valid_aa],
      observed_conversions=scored_candidates.observed_conversions[is_valid_aa],
      counterfactual_conversions=scored_candidates.counterfactual_conversions[
          is_valid_aa
      ],
  )


def _filter_results_by_min_r2(
    scored_candidates: ScoredCandidates,
    design_config: api.DesignConfig,
) -> ScoredCandidates:
  """Filters designs based on minimum R2 score."""
  experiment_types = design_config.experiment_types
  cell_names = (
      list(experiment_types.keys())
      if isinstance(experiment_types, dict)
      else None
  )

  is_valid_r2 = util.filter_by_r2(
      r2_scores=scored_candidates.r2_scores,
      min_r2=design_config.min_r2,
      min_count_error=1,
      min_count_warning=design_config.design_output_count,
      error_message=(
          'No designs passed the min R2 check (r2 >= {min_r2}){cell_details}.'
      ),
      warning_message=(
          'Only {count} designs passed the min R2 check{cell_details}.'
          ' Returning all of them.'
      ),
      cell_names=cell_names,
      error_cls=api.NoValidCandidatesError,
  )

  return ScoredCandidates(
      candidates=scored_candidates.candidates[is_valid_r2],
      mde_abs=scored_candidates.mde_abs[is_valid_r2],
      mde_pct=scored_candidates.mde_pct[is_valid_r2],
      p_values=scored_candidates.p_values[is_valid_r2],
      r2_scores=scored_candidates.r2_scores[is_valid_r2],
      observed_conversions=scored_candidates.observed_conversions[is_valid_r2],
      counterfactual_conversions=scored_candidates.counterfactual_conversions[
          is_valid_r2
      ],
  )


def _rank_and_filter_metrics(
    metrics: pd.DataFrame, limit: int
) -> tuple[pd.DataFrame, pd.Series]:
  """Ranks design candidates by max_mde and returns top candidates.

  Args:
    metrics: A DataFrame containing design metrics, including 'design_id',
      'cell', and 'mde' columns.
    limit: The maximum number of designs to return.

  Returns:
    A tuple containing:
      - The sorted, filtered metrics DataFrame.
      - A Series containing the top design IDs in order of ranking.
  """
  # Rank by max_mde across cells.
  max_mde_df = (
      metrics.groupby('design_id')['mde'].max().reset_index(name='max_mde')
  )
  top_design_ids = max_mde_df.sort_values(by='max_mde').head(limit)['design_id']
  filtered_metrics = metrics[metrics['design_id'].isin(top_design_ids)].copy()

  filtered_metrics['design_id'] = pd.Categorical(
      filtered_metrics['design_id'], categories=top_design_ids, ordered=True
  )
  top_metrics = filtered_metrics.sort_values(
      by=['design_id', 'cell']
  ).reset_index(drop=True)
  return top_metrics, top_design_ids


def _get_design_summary(
    scored_candidates: ScoredCandidates,
    design_config: api.DesignConfig,
    constraints: api.Constraints,
    excluded_geos: set[str],
    excluded_dates: set[pd.Timestamp],
    geos: list[str],
    geo_stratum_labels: jnp.ndarray,
    processed_data: ProcessedData,
    data: pd.DataFrame,
    quality_check_result: Optional[api.QualityCheckResult] = None,
) -> api.DesignSet:
  """Converts the results to a DesignSet."""
  designs = {}
  metrics_list = []

  # Convert JAX arrays to NumPy.
  top_candidates_np = np.array(scored_candidates.candidates)
  mde_pct_np = np.array(scored_candidates.mde_pct)
  p_values_np = np.array(scored_candidates.p_values)
  r2_scores_np = np.array(scored_candidates.r2_scores)
  observed_conversions_np = np.array(scored_candidates.observed_conversions)
  counterfactual_conversions_np = np.array(
      scored_candidates.counterfactual_conversions
  )
  estimation_eval_np = np.array(processed_data.estimation_eval)
  estimation_eval_spend_np_dict = {
      cell: np.array(spend)
      for cell, spend in processed_data.estimation_eval_spend.items()
  }
  total_conversion_volume = float(np.sum(estimation_eval_np))

  # Get full dates for plotting.
  pivoted_data = util.pivot_and_sort_data(
      processed_data.filtered_data, api.CONVERSIONS
  )
  full_dates = pivoted_data.index

  # Rely on centralized normalization performed at the start of run_design.
  # We use type hints to satisfy Pytype since they were normalized earlier in
  # DesignConfig validation or Constraints.normalize().
  experiment_types: dict[str, api.ExperimentType] = (
      design_config.experiment_types  # type: ignore
  )
  # After normalization, budget_constraint is guaranteed to be a dict.
  budget_constraints: dict[str, api.Budget] = (
      constraints.budget_constraint or {}  # type: ignore
  )
  cpics: dict[str, float] = (
      design_config.cost_per_incremental_conversion  # type: ignore
  )

  for i in range(len(top_candidates_np)):
    design_id = str(uuid.uuid4())
    cell_designs = {}

    mask = top_candidates_np[i]
    control_geos = set()

    # Identify control geos (mask == 0).
    control_indices = np.where(mask == 0)[0]
    for idx in control_indices:
      control_geos.add(geos[idx])

    for cell_name, experiment_type in experiment_types.items():
      # Treatment cells are indexed starting from 1, so we need to subtract 1
      # to get the correct index for the metrics array.
      metrics_cell_index = util.cell_id_from_cell_name(cell_name) - 1
      treatment_indices = np.where(
          mask == util.cell_id_from_cell_name(cell_name)
      )[0]
      treatment_geos = {geos[idx] for idx in treatment_indices}

      treatment_conversion_volume = float(
          np.sum(estimation_eval_np[:, treatment_indices])
      )
      mde_pct = float(mde_pct_np[i][metrics_cell_index])
      total_mde_abs = mde_pct * treatment_conversion_volume

      # Calculate budget.
      # 1. For GO_DARK and HEAVY_UP:
      #    - If constraints.budget_percent is set, use
      #      treatment_geo_cost * budget_percent.
      #    - Otherwise, use treatment_geo_cost.
      # 2. For HOLDBACK:
      #    - Use MDE * treatment_conversion_volume * CPIC.
      budget_constraint = budget_constraints.get(cell_name)
      if util.is_go_dark_or_heavy_up(experiment_type):
        default_pct = (
            -1.0 if experiment_type == api.ExperimentType.GO_DARK else 1.0
        )
        budget_percent = (
            budget_constraint.budget_pct
            if budget_constraint and budget_constraint.budget_pct is not None
            else default_pct
        )
        estimation_eval_spend_np = estimation_eval_spend_np_dict[cell_name]
        treatment_geo_cost = float(
            np.sum(estimation_eval_spend_np[:, treatment_indices])
        )
        required_budget = treatment_geo_cost * budget_percent
      else:
        # HOLDBACK
        # cpic is guaranteed to be set for HOLDBACK cells by validation.
        cpic = cpics[cell_name]
        required_budget = total_mde_abs * cpic

      design_implied_cpic = (
          abs(required_budget / total_mde_abs) if total_mde_abs > 0 else 0.0
      )

      cell_designs[cell_name] = api.PerCellDesign(
          treatment_geos=treatment_geos,
          minimum_detectable_effect=mde_pct,
          design_implied_cpic=design_implied_cpic,
          p_value=float(p_values_np[i][metrics_cell_index]),
          budget=float(required_budget),
          counterfactual_conversions=pd.DataFrame({
              'index': full_dates,
              'observed': observed_conversions_np[i][metrics_cell_index],
              'counterfactual': counterfactual_conversions_np[i][
                  metrics_cell_index
              ],
          }),
      )

      metrics_list.append({
          'design_id': design_id,
          'cell': cell_name,
          'design_methodology': (
              f'{design_config.geo_assignment_rule.name}-'
              f'{design_config.methodology.name}'
          ),
          'r2': r2_scores_np[i][metrics_cell_index],
          'mde': mde_pct,
          'mde_abs': total_mde_abs,
          'p_value (AA)': p_values_np[i][metrics_cell_index],
          'budget': required_budget,
          'design_implied_cpic': design_implied_cpic,
          'treatment_conversions_pct': (
              (treatment_conversion_volume / total_conversion_volume) * 100
              if total_conversion_volume > 0
              else 0.0
          ),
          'treatment_geo_count': len(treatment_geos),
      })

    design_obj = api.Design(
        designs=cell_designs,
        control_geos=control_geos,
        excluded_geos=excluded_geos,
        excluded_dates=excluded_dates,
        design_config=design_config,
        constraints=constraints,
        quality_check_result=quality_check_result,
        geo_stratum_labels=geo_stratum_labels,
        data=data,
    )
    designs[design_id] = design_obj

  design_metrics = pd.DataFrame(metrics_list)

  design_metrics, top_design_ids = _rank_and_filter_metrics(
      design_metrics, design_config.design_output_count
  )
  designs = {design_id: designs[design_id] for design_id in top_design_ids}

  # Log warnings for returned candidates that exceed budget.
  for design_id, design_obj in designs.items():
    for cell_name, per_cell_design in design_obj.designs.items():
      if experiment_types.get(cell_name) == api.ExperimentType.HOLDBACK:
        provided_budget = budget_constraints.get(cell_name)
        if provided_budget and provided_budget.budget is not None:
          if per_cell_design.budget > provided_budget.budget:
            logging.warning(
                'Design %s: %s required budget (%.2f) exceeds provided '
                'budget (%.2f).',
                design_id,
                cell_name,
                per_cell_design.budget,
                provided_budget.budget,
            )

  return api.DesignSet(
      designs=designs,
      design_metrics=design_metrics,
  )


def run_design(
    data: pd.DataFrame,
    design_config: api.DesignConfig,
    constraints: api.Constraints,
    # An option to enable and configure automatic data quality checks.
    data_quality_check_config: api.QualityCheckConfig = (
        api.QualityCheckConfig()
    ),
    # A custom design scorer that allows power users to rank designs based on
    # their own criteria. API will be specified later.
    design_scorer: Optional[Callable[..., Any]] = None,
) -> api.DesignSet:
  """Designs GeoX experiments."""
  del design_scorer  # Unused in skeleton.

  # Resolve the counterfactual methodology up front so that unsupported
  # methodologies fail fast, before any expensive candidate generation.
  methodology = registry.get_methodology(design_config.methodology)

  # 1. Preprocess data.
  data = data.copy()
  data.columns = data.columns.astype(str).str.lower()

  # Normalization handles scalar-to-dict conversion in DesignConfig and
  # Constraints.
  # Make a deep copy to avoid mutating the user-supplied input constraints
  # object.
  normalized_constraints = copy.deepcopy(constraints)
  experiment_types: dict[str, api.ExperimentType] = (
      design_config.experiment_types  # type: ignore
  )
  normalized_constraints.normalize(experiment_types)

  error_messages: list[str] = validation.validate_design_input(
      data, design_config, normalized_constraints
  )
  if error_messages:
    raise ValueError(f'Data validation failed: {error_messages}')

  # Exclude geos and dates before data quality checks.
  filtered_data = _filter_by_constraints(data, normalized_constraints)

  # Run data quality checks.
  quality_result = data_quality.check_design_data_quality(
      filtered_data,
      design_config,
      data_quality_check_config,
  )

  augmented_constraints = _prepare_design_constraints(
      normalized_constraints, quality_result, data_quality_check_config
  )

  processed_data: ProcessedData = prepare_data(
      data,
      design_config.experiment_duration,
      augmented_constraints,
      time_granularity=design_config.time_granularity,
  )

  key = jax.random.PRNGKey(design_config.seed)
  candidates_key, _ = jax.random.split(key)

  # 2. Generate candidates.
  geo_stratum_labels = None
  if design_config.geo_assignment_rule == api.GeoAssignmentRule.RANDOM:
    candidates: jnp.ndarray = generate_candidates.get_random_candidates(
        filtered_data=processed_data.filtered_data,
        design_config=design_config,
        constraints=augmented_constraints,
        key=candidates_key,
        selection_train=processed_data.selection_train,
        selection_train_spend=processed_data.selection_train_spend,
        methodology=methodology,
        error_cls=api.NoValidCandidatesError,
    )
  elif (
      design_config.geo_assignment_rule
      == api.GeoAssignmentRule.STRATIFIED_SAMPLING
  ):
    cluster_key, sampling_key = jax.random.split(candidates_key)
    geo_stratum_labels = generate_candidates.cluster_geos(
        processed_data,
        design_config,
        cluster_key,
    ).labels
    candidates: jnp.ndarray = (
        generate_candidates.get_stratified_sampling_candidates(
            selection_train=processed_data.selection_train,
            filtered_data=processed_data.filtered_data,
            design_config=design_config,
            constraints=augmented_constraints,
            geo_stratum_labels=geo_stratum_labels,
            key=sampling_key,
            selection_train_spend=processed_data.selection_train_spend,
            methodology=methodology,
            error_cls=api.NoValidCandidatesError,
        )
    )
  else:
    raise ValueError(
        f'Unsupported geo assignment rule: {design_config.geo_assignment_rule}'
    )

  if len(candidates) < 2:
    raise api.NoValidCandidatesError(
        'At least 2 distinct valid candidates are needed to estimate the'
        f' minimum detectable effect, but found {len(candidates)}. Consider'
        ' relaxing constraints.'
    )

  # 3. Fast score based on out of sample R2 and select top X candidates for full
  # scoring.
  cell_ids = jnp.arange(1, design_config.cell_count + 1).astype(jnp.float32)
  r2_scores: jnp.ndarray = methodology.get_r2(
      processed_data.selection_train,
      processed_data.selection_eval,
      candidates,
      cell_ids,
  )

  # 4. Filter and score candidates.
  mde_params: MdeParams = _get_params_for_mde_calculation(
      design_config, r2_scores, candidates
  )
  geos = sorted(processed_data.filtered_data[api.LOCATION].unique())
  mde_results = methodology.get_mde(
      processed_data.estimation_train,
      processed_data.estimation_eval,
      mde_params.top_candidates,
      mde_params.z_score_sum,
      design_config.test_type,
      cell_ids=cell_ids,
  )

  # Filter by min R2 and AA test.
  scored_candidates = ScoredCandidates(
      candidates=mde_params.top_candidates,
      mde_abs=mde_results.mde_abs,
      mde_pct=mde_results.mde_pct,
      p_values=mde_results.p_value,
      r2_scores=r2_scores[mde_params.top_indices],
      observed_conversions=mde_results.observed_conversions,
      counterfactual_conversions=mde_results.counterfactual_conversions,
  )
  filtered_scored_candidates = _filter_results_by_min_r2(
      scored_candidates, design_config
  )
  filtered_scored_candidates = _filter_results_by_aa_test(
      filtered_scored_candidates, design_config
  )

  # 5. Post process and return.
  return _get_design_summary(
      filtered_scored_candidates,
      design_config,
      normalized_constraints,
      augmented_constraints.excluded_geos,
      augmented_constraints.excluded_dates,
      geos,
      geo_stratum_labels,  # pyrefly: ignore[bad-argument-type]
      processed_data,
      data,
      quality_check_result=quality_result,
  )


def compare_designs(
    data: pd.DataFrame,
    design_requirements: list[tuple[api.DesignConfig, api.Constraints]],
    design_output_count: int = 10,
) -> api.DesignSet:
  """Compares designs based on different design configurations.

  Configurations that raise `NoValidCandidatesError` are skipped with a warning
  so remaining configurations can still be compared. Other exceptions (such as
  input validation errors) are propagated.

  Args:
    data: Historical pretest data.
    design_requirements: `(design_config, constraints)` pairs to evaluate.
    design_output_count: Maximum number of top designs to return.

  Returns:
    A `DesignSet` containing the top designs across succeeding configurations,
    ranked by MDE.

  Raises:
    NoValidCandidatesError: If every configuration yields no valid design.
    ValueError: If `design_requirements` is empty or a configuration fails input
      validation.
  """
  design_sets = []
  failures = []
  for idx, (config, constraints) in enumerate(design_requirements):
    try:
      design_sets.append(run_design(data, config, constraints))
    except api.NoValidCandidatesError as err:
      label = f'{config.geo_assignment_rule.name}-{config.methodology.name}'
      logging.warning(
          'Config %d (%s) yielded no valid design: %s', idx, label, err
      )
      failures.append(f'Config {idx} ({label}): {err}')

  if not design_sets and failures:
    raise api.NoValidCandidatesError('; '.join(failures))

  return concat_design_reports(
      design_sets, design_output_count=design_output_count
  )


def concat_design_reports(
    design_sets: list[api.DesignSet], design_output_count: int = 10
) -> api.DesignSet:
  """Concatenates a list of design sets and return the top N designs."""
  unique_cell_counts = set()
  for ds in design_sets:
    if ds.designs:
      first_design = next(iter(ds.designs.values()))
      unique_cell_counts.add(len(first_design.designs))

  if len(unique_cell_counts) > 1:
    logging.warning(
        'Mixing designs with different cell counts.'
    )

  all_designs = {}
  all_metrics = []

  for ds in design_sets:
    all_designs.update(ds.designs)
    all_metrics.append(ds.design_metrics)

  if not all_metrics:
    raise ValueError('No design sets to concatenate.')

  combined_metrics = pd.concat(all_metrics, ignore_index=True)

  if combined_metrics.empty:
    raise ValueError('No design metrics to concatenate.')

  top_metrics, top_design_ids = _rank_and_filter_metrics(
      combined_metrics, design_output_count  # pyrefly: ignore[bad-argument-type]
  )
  top_designs = {
      design_id: all_designs[design_id] for design_id in top_design_ids
  }

  return api.DesignSet(
      designs=top_designs,
      design_metrics=top_metrics,
  )


def plot_design(design_to_plot: api.Design):
  """Visualizes pre-test alignment for all cells in separate plots."""
  sns.set_style('ticks')
  cells = sorted(design_to_plot.designs.keys())

  for cell_id in cells:
    plt.figure(figsize=(15, 7))
    ax = plt.gca()

    cell_design = design_to_plot.designs[cell_id]
    df = cell_design.counterfactual_conversions
    if df is None or df.empty:
      plt.close()
      continue

    # Plot Observed
    ax.plot(
        df['index'],
        df['observed'],
        label=f'Observed conversions of {cell_id}',
        color='tab:blue',
        linewidth=2.5,
    )

    # Plot Counterfactual
    ax.plot(
        df['index'],
        df['counterfactual'],
        label=f'Counterfactual conversions of {cell_id}',
        color='tab:green',
        linestyle='-',
        linewidth=2.5,
        alpha=0.8,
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

    ax.set_title(
        f'Observed vs Counterfactual total conversions ({cell_id})',
        fontsize=14,
        fontweight='bold',
    )
    ax.set_ylabel('Total conversions')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)

  plt.show()
