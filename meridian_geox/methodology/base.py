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

"""Base abstractions and result containers for GeoX methodologies."""

import abc
from collections.abc import Sequence
import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.scipy import stats
from meridian_geox import api
from meridian_geox.methodology import util as methodology_util
import numpy as np

_VAR_EPS = 1e-10
_SE_EPS = 1e-10
_BASELINE_EPS = 1e-9
_RMSE_EPS = 1e-9
_SPEND_EPS = 1e-9


@dataclasses.dataclass
class MdeResults:
  """Results of the MDE calculation.

  Attributes:
    mde_abs: (N_designs, k_cells) Absolute MDE.
    mde_pct: (N_designs, k_cells) Relative MDE (percentage).
    p_value: (N_designs, k_cells) The AA p-value.
    observed_conversions: (N_designs, k_cells, T) Observed conversions.
    counterfactual_conversions: (N_designs, k_cells, T) Counterfactual
      conversions.
  """

  mde_abs: jnp.ndarray
  mde_pct: jnp.ndarray
  p_value: jnp.ndarray
  observed_conversions: jnp.ndarray
  counterfactual_conversions: jnp.ndarray


jax.tree_util.register_pytree_node(
    MdeResults,
    lambda node: (
        (
            node.mde_abs,
            node.mde_pct,
            node.p_value,
            node.observed_conversions,
            node.counterfactual_conversions,
        ),
        None,
    ),
    lambda _, children: MdeResults(*children),
)


@dataclasses.dataclass
class IcpdResults:
  """Results of the ICPD calculation.

  Attributes:
    cumulative_icpd: (T,) Cumulative ICPD.
    lower_bound: (T,) Lower bound of the cumulative ICPD.
    upper_bound: (T,) Upper bound of the cumulative ICPD.
    cumulative_incremental_spend: (T,) Cumulative incremental spend.
    counterfactual_spend: (T,) Predicted counterfactual spend.
  """

  cumulative_icpd: jnp.ndarray
  lower_bound: jnp.ndarray
  upper_bound: jnp.ndarray
  cumulative_incremental_spend: jnp.ndarray
  counterfactual_spend: jnp.ndarray


jax.tree_util.register_pytree_node(
    IcpdResults,
    lambda node: (
        (
            node.cumulative_icpd,
            node.lower_bound,
            node.upper_bound,
            node.cumulative_incremental_spend,
            node.counterfactual_spend,
        ),
        None,
    ),
    lambda _, children: IcpdResults(*children),
)


@dataclasses.dataclass
class MethodologyAnalysisResult:
  """Results of a counterfactual methodology analysis.

  Attributes:
    lift: The incremental lift estimate.
    cumulative_lift_with_cis: (T, 3) Cumulative lift estimates with CIs.
    percent_lift: The relative lift estimate.
    icpd: The incremental cost per dollar estimate.
    cumulative_icpd_with_cis: (T, 3) Cumulative ICPD estimates with CIs.
    counterfactual_conversions_with_cis: (T, 4) Observed, counterfactual, and
      CIs.
    pointwise_difference_with_cis: (T, 3) Pointwise difference and CIs.
    counterfactual_spend: (T,) Predicted counterfactual spend.
    signed_t_placebo_pointwise: (J, T_test) Studentized placebo pointwise
      effects, signed like the reported lift.
    t_placebo_scale: Multiplier (n_treatment_geos * rmse) converting
      studentized placebo effects to total conversion units.
  """

  lift: api.Estimate
  cumulative_lift_with_cis: np.ndarray
  percent_lift: api.Estimate
  icpd: api.Estimate | None = None
  cumulative_icpd_with_cis: np.ndarray | None = None
  counterfactual_conversions_with_cis: np.ndarray = dataclasses.field(
      default_factory=lambda: np.array([])
  )
  pointwise_difference_with_cis: np.ndarray = dataclasses.field(
      default_factory=lambda: np.array([])
  )
  counterfactual_spend: np.ndarray | None = None
  signed_t_placebo_pointwise: np.ndarray = dataclasses.field(
      default_factory=lambda: np.array([])
  )
  t_placebo_scale: float = 0.0


def compute_binary_group_mean(
    data: jnp.ndarray,
    binary_mask: jnp.ndarray,
) -> jnp.ndarray:
  """Computes mean time series for a binary float32 geo mask.

  Args:
    data: (T, N_geos) Time series data.
    binary_mask: (N_geos,) Binary float32 mask (1.0 for included geos, 0.0
      otherwise).

  Returns:
    mean_ts: (T,) Average time series for the masked group.
  """
  binary_mask = binary_mask.astype(jnp.float32)
  n_geos = jnp.sum(binary_mask)
  return jnp.dot(data, binary_mask) / jnp.maximum(n_geos, 1.0)


@jax.jit
def compute_group_mean(
    data: jnp.ndarray,
    mask: jnp.ndarray,
    cell_id: float,
) -> jnp.ndarray:
  """Computes mean time series for a given cell.

  Args:
    data: (T, N_geos) Time series data.
    mask: (N_geos,) Treatment mask (0.0 for control, positive integer for
      treatment).
    cell_id: Cell ID.

  Returns:
    mean_ts: (T,) Average time series for the cell.
  """
  binary_mask = (mask == cell_id).astype(jnp.float32)
  return compute_binary_group_mean(data, binary_mask)


def _compute_validation_rmses(
    y_val: jnp.ndarray,
    y_pred_val: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Computes validation RMSE and regularized log-RMSE.

  Args:
    y_val: (T_val,) Observed validation time series.
    y_pred_val: (T_val,) Predicted validation time series.

  Returns:
    Tuple of (rmse, log_rmse).
  """
  rmse = jnp.sqrt(jnp.mean((y_val - y_pred_val) ** 2))
  scale_val = jnp.mean(jnp.abs(y_val))
  log_errors = methodology_util.compute_regularized_log_ratio(
      y_val, y_pred_val, scale=scale_val
  )
  log_rmse = jnp.sqrt(jnp.mean(log_errors**2))
  return rmse, log_rmse


def _compute_studentized_total_cis(
    geo_avg_effect: jnp.ndarray,
    rmse: jnp.ndarray,
    placebo_effects: jnp.ndarray,
    placebo_rmses: jnp.ndarray,
    n_treatment_geos: jnp.ndarray,
    sign: float,
    alpha: float,
    test_type: api.TestType,
    use_absolute_placebo_statistics: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Computes signed cell-total effects, CIs, and placebo t-statistics."""
  signed_geo_avg_effect = sign * geo_avg_effect
  signed_total_effect = n_treatment_geos * signed_geo_avg_effect
  signed_t_placebo = sign * (
      placebo_effects / jnp.maximum(placebo_rmses[:, None], _RMSE_EPS)
  )
  geo_avg_lower_cis, geo_avg_upper_cis = jax.vmap(
      methodology_util.compute_cis, in_axes=(0, None, 1, None, None, None)
  )(
      signed_geo_avg_effect,
      rmse,
      signed_t_placebo,
      alpha,
      test_type,
      use_absolute_placebo_statistics,
  )
  total_lower_cis = n_treatment_geos * geo_avg_lower_cis
  total_upper_cis = n_treatment_geos * geo_avg_upper_cis
  return (
      signed_total_effect,
      total_lower_cis,
      total_upper_cis,
      signed_t_placebo,
  )


class CounterfactualMethodology(abc.ABC):
  """Abstract base class for GeoX counterfactual methodologies.

  Subclasses implement `_fit_and_predict_single` (and optionally override
  `_fit_and_predict_batch`, `check_candidate_compatibility`, or `get_r2`). The
  base class defines the lifecycle interface for out-of-sample R-squared
  screening, simplified design-aware MDE calculation, and post-experiment
  studentized placebo inference.
  """

  @abc.abstractmethod
  def _fit_and_predict_single(
      self,
      data_train: jnp.ndarray,
      data_eval: jnp.ndarray,
      treatment_group_mask: jnp.ndarray,
      control_group_mask: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fits on `data_train` and predicts geo-average counterfactuals.

    Args:
      data_train: (T_train, N_geos) Training period time series.
      data_eval: (T_eval, N_geos) Evaluation period time series.
      treatment_group_mask: (N_geos,) Binary float32 mask (1.0 for treated geos
        in the target cell, 0.0 otherwise).
      control_group_mask: (N_geos,) Binary float32 mask (1.0 for valid control
        donor geos, 0.0 otherwise).

    Returns:
      Tuple of (y_train, y_pred_train, y_eval, y_pred_eval), each of shape
      (T_train,) or (T_eval,), representing the per-geo average time series for
      the treated group.
    """
    raise NotImplementedError()

  def _fit_and_predict_batch(
      self,
      data_train: jnp.ndarray,
      data_eval: jnp.ndarray,
      treatment_group_masks: jnp.ndarray,
      control_group_masks: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fits and predicts counterfactuals for a batch of masks.

    Defaults to `jax.vmap` over `_fit_and_predict_single`. Overrides must match
    it per row, handle `B == 0` and all-zero masks safely (no hang or `NaN`
    leak), and be `jax.jit`-compatible (`_compute_placebo_effects` calls this
    outside `jax.jit`).

    Args:
      data_train: (T_train, N_geos) training series.
      data_eval: (T_eval, N_geos) evaluation series.
      treatment_group_masks: (B, N_geos) binary float32 treated masks.
      control_group_masks: (B, N_geos) binary float32 control masks.

    Returns:
      (y_train, y_pred_train, y_eval, y_pred_eval) of shapes (B, T_train) and
      (B, T_eval).
    """
    return jax.vmap(self._fit_and_predict_single, in_axes=(None, None, 0, 0))(
        data_train, data_eval, treatment_group_masks, control_group_masks
    )

  def _fit_and_predict_cells(
      self,
      data_train: jnp.ndarray,
      data_eval: jnp.ndarray,
      treat_masks: jnp.ndarray,
      control_masks: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Flattens (N_designs, k_cells) masks into one batch fit and reshapes."""
    n_designs, k_cells, n_geos = treat_masks.shape
    t_train = data_train.shape[0]
    t_eval = data_eval.shape[0]
    flat_control_masks = jnp.broadcast_to(
        control_masks[:, None, :], treat_masks.shape
    ).reshape((n_designs * k_cells, n_geos))
    y_train, y_pred_train, y_eval, y_pred_eval = self._fit_and_predict_batch(
        data_train,
        data_eval,
        treat_masks.reshape((n_designs * k_cells, n_geos)),
        flat_control_masks,
    )
    return (
        y_train.reshape((n_designs, k_cells, t_train)),
        y_pred_train.reshape((n_designs, k_cells, t_train)),
        y_eval.reshape((n_designs, k_cells, t_eval)),
        y_pred_eval.reshape((n_designs, k_cells, t_eval)),
    )

  def check_candidate_compatibility(
      self,
      candidates: jnp.ndarray,
      conversion_data: jnp.ndarray,
      spend_data: jnp.ndarray,
      design_config: api.DesignConfig,
      cell_id: float,
  ) -> jnp.ndarray:
    """Checks if candidates satisfy methodology-specific compatibility criteria.

    Args:
      candidates: (N_designs, N_geos) Treatment masks.
      conversion_data: (T, N_geos) Conversion time series data.
      spend_data: (T, N_geos) Spend time series data.
      design_config: Study design configuration.
      cell_id: Cell ID for multicell designs.

    Returns:
      mask: (N_designs,) Boolean mask where True indicates the design passed.
    """
    del conversion_data, spend_data, design_config, cell_id
    return jnp.ones(candidates.shape[0], dtype=bool)

  @functools.partial(jax.jit, static_argnames=('self',))
  def get_r2(
      self,
      data_pre: jnp.ndarray,
      data_val: jnp.ndarray,
      treatment_masks: jnp.ndarray,
      cell_ids: jnp.ndarray,
  ) -> jnp.ndarray:
    """Calculates validation R-squared for a batch of designs.

    Args:
      data_pre: (T_pre, N_geos) Pre-period data.
      data_val: (T_val, N_geos) Validation-period data.
      treatment_masks: (N_designs, N_geos) Batch of treatment masks.
      cell_ids: (k_cells,) Cell IDs.

    Returns:
      r2_vals: (N_designs, k_cells) Out-of-sample R-squared on validation
        period.
    """
    treat_masks = (
        treatment_masks[:, None, :] == cell_ids[None, :, None]
    ).astype(jnp.float32)
    control_masks = (treatment_masks == 0.0).astype(jnp.float32)
    _, _, y_val, y_pred_val = self._fit_and_predict_cells(
        data_pre, data_val, treat_masks, control_masks
    )

    mse = jnp.mean(jnp.square(y_val - y_pred_val), axis=2)
    var_y = jnp.var(y_val, axis=2)
    safe_var_y = jnp.where(var_y > _VAR_EPS, var_y, 1.0)
    r2 = jnp.where(var_y > _VAR_EPS, 1.0 - (mse / safe_var_y), 0.0)

    n_control = jnp.sum(control_masks, axis=1, keepdims=True)
    n_treated = jnp.sum(treat_masks, axis=2)
    is_valid = (n_control > 0) & jnp.all(n_treated > 0, axis=1, keepdims=True)
    return jnp.where(is_valid, r2, jnp.nan)

  @functools.partial(jax.jit, static_argnames=('self', 'test_type'))
  def _get_mde(
      self,
      data_pre: jnp.ndarray,
      data_val: jnp.ndarray,
      treatment_masks: jnp.ndarray,
      z_score_sum: float,
      cell_ids: jnp.ndarray,
      test_type: api.TestType = api.TestType.TWO_SIDED,
  ) -> MdeResults:
    """Calculates MDE using simplified design-aware placebo method."""
    treat_masks = (
        treatment_masks[:, None, :] == cell_ids[None, :, None]
    ).astype(jnp.float32)
    control_masks = (treatment_masks == 0.0).astype(jnp.float32)
    y_pre, y_pred_pre, y_val, y_pred = self._fit_and_predict_cells(
        data_pre, data_val, treat_masks, control_masks
    )

    effects = jnp.mean(y_val - y_pred, axis=2)
    baselines = jnp.mean(y_val, axis=2)
    n_treated = jnp.sum(treat_masks, axis=2, keepdims=True)
    observed = n_treated * jnp.concatenate([y_pre, y_val], axis=2)
    counterfactual = n_treated * jnp.concatenate([y_pred_pre, y_pred], axis=2)

    se = jnp.std(effects, axis=0)
    mde_abs = jnp.broadcast_to(se * z_score_sum, effects.shape)
    safe_baselines = jnp.where(baselines > _BASELINE_EPS, baselines, 1.0)
    mde_pct = jnp.where(
        baselines > _BASELINE_EPS, mde_abs / safe_baselines, jnp.nan
    )

    z_scores = effects / jnp.maximum(se, _SE_EPS)
    if test_type == api.TestType.TWO_SIDED:
      p_value = 2.0 * (1.0 - stats.norm.cdf(jnp.abs(z_scores)))
    else:
      p_value = 1.0 - stats.norm.cdf(z_scores)
    p_value = jnp.where(se > _SE_EPS, p_value, 1.0)

    return MdeResults(
        mde_abs=mde_abs,
        mde_pct=mde_pct,
        p_value=p_value,
        observed_conversions=observed,
        counterfactual_conversions=counterfactual,
    )

  def get_mde(
      self,
      data_pre: jnp.ndarray,
      data_val: jnp.ndarray,
      treatment_masks: jnp.ndarray,
      z_score_sum: float,
      test_type: api.TestType = api.TestType.TWO_SIDED,
      cell_ids: jnp.ndarray | None = None,
  ) -> MdeResults:
    """Runs placebo check and calculates MDE for a batch of designs.

    Args:
      data_pre: (T_pre, N_geos) Pre-period data.
      data_val: (T_val, N_geos) Validation-period data.
      treatment_masks: (N_designs, N_geos) Batch of treatment masks.
      z_score_sum: Sum of z-scores for alpha and power.
      test_type: One-sided or two-sided statistical test.
      cell_ids: Optional (k_cells,) Cell IDs. Defaults to [1.0].

    Returns:
      MdeResults containing absolute/relative MDE, AA p-values, and time series.
    """
    if cell_ids is None:
      cell_ids = jnp.array([1.0])

    return self._get_mde(
        data_pre,
        data_val,
        treatment_masks,
        z_score_sum,
        cell_ids,
        test_type,
    )

  def _compute_placebo_effect_from_mask(
      self,
      data_pretest: jnp.ndarray,
      data_pretest_train: jnp.ndarray,
      data_pretest_val: jnp.ndarray,
      data_test: jnp.ndarray,
      mask: jnp.ndarray,
      p_mask: jnp.ndarray,
      treatment_cell_id: float,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Computes test effect and out-of-sample RMSE for a single placebo mask.

    Args:
      data_pretest: (T_pre, N_geos) Pre-period data.
      data_pretest_train: (T_pre_train, N_geos) Training pre-period data.
      data_pretest_val: (T_pre_val, N_geos) Validation pre-period data.
      data_test: (T_test, N_geos) Test-period data.
      mask: (N_geos,) Treatment mask (0.0 for control, positive integer cell ID
        for treatment).
      p_mask: (N_geos,) Placebo treatment mask (0.0 for control, positive
        integer cell ID for placebo treatment).
      treatment_cell_id: The Cell ID to use for the treated group.

    Returns:
      Placebo treatment response, Placebo predicted response, Placebo RMSE
      (out-of-sample), Placebo log RMSE (out-of-sample).
    """
    valid_control_mask = ((mask == 0.0) & (p_mask == 0.0)).astype(jnp.float32)
    p_treatment_mask = (p_mask == treatment_cell_id).astype(jnp.float32)

    # Part 1: Fit on training split to calculate out-of-sample validation RMSE.
    _, _, py_val, py_pred_val = self._fit_and_predict_single(
        data_pretest_train,
        data_pretest_val,
        p_treatment_mask,
        valid_control_mask,
    )
    p_rmse, p_log_rmse = _compute_validation_rmses(py_val, py_pred_val)

    # Part 2: Fit on combined pretest for the actual test prediction.
    _, _, py_test, py_pred = self._fit_and_predict_single(
        data_pretest,
        data_test,
        p_treatment_mask,
        valid_control_mask,
    )

    return py_test, py_pred, p_rmse, p_log_rmse

  def _compute_placebo_effects(
      self,
      data_pretest: jnp.ndarray,
      data_pretest_train: jnp.ndarray,
      data_pretest_val: jnp.ndarray,
      data_test: jnp.ndarray,
      mask: jnp.ndarray,
      placebo_masks: jnp.ndarray,
      treatment_cell_id: float,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Computes test effects and validation RMSEs across a batch of placebos."""
    valid_control_masks = (
        (mask[None, :] == 0.0) & (placebo_masks == 0.0)
    ).astype(jnp.float32)
    p_treatment_masks = (placebo_masks == treatment_cell_id).astype(jnp.float32)

    # Part 1: Fit on training split to calculate out-of-sample validation RMSE.
    _, _, py_val, py_pred_val = self._fit_and_predict_batch(
        data_pretest_train,
        data_pretest_val,
        p_treatment_masks,
        valid_control_masks,
    )
    p_rmse, p_log_rmse = jax.vmap(_compute_validation_rmses)(
        py_val, py_pred_val
    )

    # Part 2: Fit on combined pretest for the actual test prediction.
    _, _, py_test, py_pred = self._fit_and_predict_batch(
        data_pretest,
        data_test,
        p_treatment_masks,
        valid_control_masks,
    )
    return py_test, py_pred, p_rmse, p_log_rmse

  @functools.partial(jax.jit, static_argnames=('self',))
  def _compute_icpd(
      self,
      pretest_spend: jnp.ndarray,
      test_spend: jnp.ndarray,
      treatment_mask: jnp.ndarray,
      total_cumul_effect: jnp.ndarray,
      total_lower_cis: jnp.ndarray,
      total_upper_cis: jnp.ndarray,
      incremental_spend_sign: float,
      treatment_cell_id: float = 1.0,
  ) -> IcpdResults:
    """Computes ICPD metrics using JAX arrays.

    Args:
      pretest_spend: (T_pre, N_geos) Pre-period spend data.
      test_spend: (T_test, N_geos) Test-period spend data.
      treatment_mask: (N_geos,) Treatment assignment mask.
      total_cumul_effect: (T_test,) Sign-adjusted cell-total cumulative lift.
      total_lower_cis: (T_test,) Sign-adjusted cell-total cumulative lower CIs.
      total_upper_cis: (T_test,) Sign-adjusted cell-total cumulative upper CIs.
      incremental_spend_sign: -1.0 for GO_DARK experiments, 1.0 otherwise.
      treatment_cell_id: Target treatment cell ID.

    Returns:
      IcpdResults containing cumulative ICPD, CIs, incremental spend, and
      predicted counterfactual spend.
    """
    treat_mask = (treatment_mask == treatment_cell_id).astype(jnp.float32)
    control_mask = (treatment_mask == 0.0).astype(jnp.float32)
    _, _, y_spend_test, y_spend_pred = self._fit_and_predict_single(
        pretest_spend, test_spend, treat_mask, control_mask
    )
    n_treatment_geos = jnp.sum(treat_mask)

    incremental_spend = (
        incremental_spend_sign
        * n_treatment_geos
        * (y_spend_test - y_spend_pred)
    )
    cumulative_incremental_spend = jnp.cumsum(incremental_spend)

    is_positive_spend = cumulative_incremental_spend > _SPEND_EPS
    safe_spend = jnp.where(
        is_positive_spend, cumulative_incremental_spend, 1.0
    )
    cumulative_icpd = jnp.where(
        is_positive_spend, total_cumul_effect / safe_spend, jnp.nan
    )
    icpd_lower = jnp.where(
        is_positive_spend, total_lower_cis / safe_spend, jnp.nan
    )
    icpd_upper = jnp.where(
        is_positive_spend, total_upper_cis / safe_spend, jnp.nan
    )

    return IcpdResults(
        cumulative_icpd=cumulative_icpd,
        lower_bound=icpd_lower,
        upper_bound=icpd_upper,
        cumulative_incremental_spend=cumulative_incremental_spend,
        counterfactual_spend=y_spend_pred * n_treatment_geos,
    )

  def analyze(
      self,
      pretest_train_conversions: jnp.ndarray,
      pretest_val_conversions: jnp.ndarray,
      test_conversions: jnp.ndarray,
      treatment_mask: jnp.ndarray,
      placebo_masks: jnp.ndarray,
      alpha: float,
      experiment_type: api.ExperimentType,
      test_type: api.TestType = api.TestType.TWO_SIDED,
      treatment_cell_id: float = 1.0,
      pretest_spend: jnp.ndarray | None = None,
      test_spend: jnp.ndarray | None = None,
      use_absolute_placebo_statistics: bool = False,
  ) -> MethodologyAnalysisResult:
    """Generates analysis metrics for a GeoX experiment using JAX inputs.

    Args:
      pretest_train_conversions: (T_pre_train, N_geos) Training pre-period data.
      pretest_val_conversions: (T_pre_val, N_geos) Validation pre-period data.
      test_conversions: (T_test, N_geos) Test-period conversion data.
      treatment_mask: (N_geos,) Treatment assignment mask.
      placebo_masks: (N_placebos, N_geos) Placebo assignment masks.
      alpha: Significance level for confidence intervals.
      experiment_type: Experiment type (HOLDBACK, GO_DARK, HEAVY_UP).
      test_type: One-sided or two-sided statistical test.
      treatment_cell_id: Target treatment cell ID.
      pretest_spend: Optional (T_pre, N_geos) pre-period spend data.
      test_spend: Optional (T_test, N_geos) test-period spend data.
      use_absolute_placebo_statistics: Whether to use the absolute placebo
        t-statistics for inference.

    Returns:
      MethodologyAnalysisResult with lift, percent_lift, CIs, and optional iCPD.
    """
    treat_mask = (treatment_mask == treatment_cell_id).astype(jnp.float32)
    control_mask = (treatment_mask == 0.0).astype(jnp.float32)

    # Fit model on the training split and compute out-of-sample validation RMSE.
    _, _, py_val, py_pred_val = self._fit_and_predict_single(
        pretest_train_conversions,
        pretest_val_conversions,
        treat_mask,
        control_mask,
    )
    rmse, log_rmse = _compute_validation_rmses(py_val, py_pred_val)

    # Fit model on full pretest period for predicting on post-experiment data.
    pretest_conversions = jnp.concatenate(
        [pretest_train_conversions, pretest_val_conversions], axis=0
    )
    y_pretest, y_pred_pre, y_test, y_pred = self._fit_and_predict_single(
        pretest_conversions, test_conversions, treat_mask, control_mask
    )
    y_pred_cumul = jnp.cumsum(y_pred)
    y_test_cumul = jnp.cumsum(y_test)

    geo_avg_cumul_effect = y_test_cumul - y_pred_cumul
    n_treatment_geos = jnp.sum(treat_mask)
    total_y_test_cumul = n_treatment_geos * y_test_cumul
    total_y_pred_cumul = n_treatment_geos * y_pred_cumul

    (
        placebo_y_test,
        placebo_y_pred,
        placebo_rmses,
        placebo_log_rmses,
    ) = self._compute_placebo_effects(
        pretest_conversions,
        pretest_train_conversions,
        pretest_val_conversions,
        test_conversions,
        treatment_mask,
        placebo_masks,
        treatment_cell_id,
    )

    placebo_y_test_cumul = jnp.cumsum(placebo_y_test, axis=1)
    placebo_y_pred_cumul = jnp.cumsum(placebo_y_pred, axis=1)

    sign = -1.0 if experiment_type == api.ExperimentType.GO_DARK else 1.0
    (
        signed_total_cumul_effect,
        total_lower_cis,
        total_upper_cis,
        signed_t_placebo,
    ) = _compute_studentized_total_cis(
        geo_avg_effect=geo_avg_cumul_effect,
        rmse=rmse,
        placebo_effects=placebo_y_test_cumul - placebo_y_pred_cumul,
        placebo_rmses=placebo_rmses,
        n_treatment_geos=n_treatment_geos,
        sign=sign,
        alpha=alpha,
        test_type=test_type,
        use_absolute_placebo_statistics=use_absolute_placebo_statistics,
    )

    p_value = methodology_util.compute_studentized_p_value(
        sign * geo_avg_cumul_effect[-1],
        rmse,
        signed_t_placebo[:, -1],
        test_type,
        use_absolute_placebo_statistics=use_absolute_placebo_statistics,
    )
    lift_standard_deviation = n_treatment_geos * methodology_util.compute_se(
        rmse,
        signed_t_placebo[:, -1],
        use_absolute_placebo_statistics=use_absolute_placebo_statistics,
    )
    cumulative_lift_jax = jnp.stack(
        [signed_total_cumul_effect, total_lower_cis, total_upper_cis]
    ).T

    # Pointwise metrics.
    (
        signed_total_pointwise_effect,
        total_pointwise_lower_cis,
        total_pointwise_upper_cis,
        signed_t_placebo_pointwise,
    ) = _compute_studentized_total_cis(
        geo_avg_effect=y_test - y_pred,
        rmse=rmse,
        placebo_effects=placebo_y_test - placebo_y_pred,
        placebo_rmses=placebo_rmses,
        n_treatment_geos=n_treatment_geos,
        sign=sign,
        alpha=alpha,
        test_type=test_type,
        use_absolute_placebo_statistics=use_absolute_placebo_statistics,
    )

    total_y_test = n_treatment_geos * y_test
    total_y_pred = n_treatment_geos * y_pred
    if experiment_type != api.ExperimentType.GO_DARK:
      cf_lower = total_y_test - total_pointwise_upper_cis
      cf_upper = total_y_test - total_pointwise_lower_cis
    else:
      cf_lower = total_y_test + total_pointwise_lower_cis
      cf_upper = total_y_test + total_pointwise_upper_cis

    total_y_pretest = n_treatment_geos * y_pretest
    total_y_pred_pre = n_treatment_geos * y_pred_pre
    total_pretest_pointwise_effect = sign * (total_y_pretest - total_y_pred_pre)

    n_pre = y_pretest.shape[0]
    nan_cis_pre = jnp.full((n_pre,), jnp.nan)

    pointwise_difference_jax = jnp.concatenate([
        jnp.stack([
            total_pretest_pointwise_effect,
            nan_cis_pre,
            nan_cis_pre,
        ]).T,
        jnp.stack([
            signed_total_pointwise_effect,
            total_pointwise_lower_cis,
            total_pointwise_upper_cis,
        ]).T,
    ])
    counterfactual_conversions_jax = jnp.concatenate([
        jnp.stack([
            total_y_pretest,
            total_y_pred_pre,
            nan_cis_pre,
            nan_cis_pre,
        ]).T,
        jnp.stack([total_y_test, total_y_pred, cf_lower, cf_upper]).T,
    ])

    icpd_results = None
    icpd_standard_deviation = None
    cumulative_icpd_jax = None
    if pretest_spend is not None and test_spend is not None:
      icpd_results = self._compute_icpd(
          pretest_spend,
          test_spend,
          treatment_mask,
          signed_total_cumul_effect,
          total_lower_cis,
          total_upper_cis,
          sign,
          treatment_cell_id,
      )
      final_spend = icpd_results.cumulative_incremental_spend[-1]
      is_positive_final_spend = final_spend > _SPEND_EPS
      safe_final_spend = jnp.where(is_positive_final_spend, final_spend, 1.0)
      icpd_standard_deviation = jnp.where(
          is_positive_final_spend,
          lift_standard_deviation / safe_final_spend,
          jnp.nan,
      )
      cumulative_icpd_jax = jnp.stack([
          icpd_results.cumulative_icpd,
          icpd_results.lower_bound,
          icpd_results.upper_bound,
      ]).T

    # Materialize host scalars and NumPy arrays after all JAX ops are enqueued.
    percent_lift = methodology_util.get_percent_lift(
        total_y_test_cumul[-1],
        total_y_pred_cumul[-1],
        log_rmse,
        placebo_y_test_cumul[:, -1],
        placebo_y_pred_cumul[:, -1],
        placebo_log_rmses,
        alpha,
        experiment_type,
        test_type,
        use_absolute_placebo_statistics=use_absolute_placebo_statistics,
    )
    lift = api.Estimate(
        point_estimate=float(signed_total_cumul_effect[-1]),
        lower_bound=float(total_lower_cis[-1]),
        upper_bound=float(total_upper_cis[-1]),
        standard_deviation=float(lift_standard_deviation),
        p_value=float(p_value),
    )
    icpd = None
    cumulative_icpd_with_cis = None
    counterfactual_spend = None
    if (
        icpd_results is not None
        and icpd_standard_deviation is not None
        and cumulative_icpd_jax is not None
    ):
      icpd = api.Estimate(
          point_estimate=float(icpd_results.cumulative_icpd[-1]),
          lower_bound=float(icpd_results.lower_bound[-1]),
          upper_bound=float(icpd_results.upper_bound[-1]),
          standard_deviation=float(icpd_standard_deviation),
          p_value=float(p_value),
      )
      cumulative_icpd_with_cis = np.array(cumulative_icpd_jax)
      counterfactual_spend = np.array(icpd_results.counterfactual_spend)

    return MethodologyAnalysisResult(
        lift=lift,
        cumulative_lift_with_cis=np.array(cumulative_lift_jax),
        percent_lift=percent_lift,
        icpd=icpd,
        cumulative_icpd_with_cis=cumulative_icpd_with_cis,
        counterfactual_conversions_with_cis=np.array(
            counterfactual_conversions_jax
        ),
        pointwise_difference_with_cis=np.array(pointwise_difference_jax),
        counterfactual_spend=counterfactual_spend,
        signed_t_placebo_pointwise=np.array(signed_t_placebo_pointwise),
        t_placebo_scale=float(n_treatment_geos * rmse),
    )


def compute_pointwise_covariance(
    t_placebos: Sequence[jnp.ndarray | np.ndarray],
    scales: Sequence[float],
    use_absolute_placebo_statistics: bool = False,
) -> jnp.ndarray:
  """Computes the covariance of daily effects across cells and days.

  The studentized placebo pointwise effects of all cells, which share placebo
  assignments and control geos, are scaled to total conversion units and stacked
  so that their placebo covariance captures both autocorrelation within a cell
  and the shared-control correlation across cells. The diagonal equals the
  squared pointwise standard errors. The matrix is rank-deficient when there are
  fewer placebos than cells times days.

  Args:
    t_placebos: Per cell, (J, T) studentized placebo pointwise effects.
    scales: Per cell, the multiplier to total conversion units.
    use_absolute_placebo_statistics: If True, placebo effects are not centered,
      consistent with `compute_se`.

  Returns:
    (K * T, K * T) Covariance matrix, indexed by cell-major (cell, day) pairs.
  """
  effects = jnp.concatenate(
      [scale * t for t, scale in zip(t_placebos, scales)], axis=1
  )
  if not use_absolute_placebo_statistics:
    effects = effects - jnp.mean(effects, axis=0, keepdims=True)
  return effects.T @ effects / effects.shape[0]
