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

"""Batched JAX Frank-Wolfe solvers and noise estimators for SDID.

All solvers keep data matrices shared across the batch so they never
materialize `(B, T_pre, N)` intermediates.
"""

from collections.abc import Callable
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

_DENOM_EPS = 1e-12
_NOISE_VAR_FLOOR = 1e-10
_SHORT_SERIES_NOISE = 1e-4

_StepFn = Callable[
    [jnp.ndarray, jnp.ndarray, jnp.ndarray],
    tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
]


class FrankWolfeResult(NamedTuple):
  """Batched Frank-Wolfe solution and convergence diagnostics.

  Attributes:
    weights: (B, K) Fitted simplex weights (zeros on zero-control unit rows;
      uniform `1 / T_pre` on zero-control time rows).
    n_iter: (B,) Iterations executed per row (`int32`; 0 on zero-control rows).
    duality_gap: (B,) Duality gap at the iterate before the final update,
      bounding distance to the optimal objective (0.0 on zero-control rows).
  """

  weights: jnp.ndarray
  n_iter: jnp.ndarray
  duality_gap: jnp.ndarray


class UnitDiffStats(NamedTuple):
  """Per-geo first-difference summary statistics for pooled noise estimation.

  Attributes:
    means: (N,) Mean first difference per geo.
    variances: (N,) Population variance (`ddof=0`) of first differences per geo.
    has_diffs: Scalar bool indicating whether `T_pre >= 2`.
  """

  means: jnp.ndarray
  variances: jnp.ndarray
  has_diffs: jnp.ndarray


class UnitGram(NamedTuple):
  """Time-centered pre-period panel and regularized Gram matrix for unit QPs.

  Attributes:
    centered_pre: (T_pre, N) Time-centered normalized pre-period series `A`.
    hessian: (N, N) Shared `A^T A + T_pre * diag(zeta_omega^2)`.
  """

  centered_pre: jnp.ndarray
  hessian: jnp.ndarray


@jax.jit
def compute_unit_diff_stats(data_pre: jnp.ndarray) -> UnitDiffStats:
  """Computes per-geo first-difference means and variances (`ddof=0`)."""
  t_pre, n_geos = data_pre.shape
  if t_pre < 2:
    zeros = jnp.zeros((n_geos,), dtype=data_pre.dtype)
    return UnitDiffStats(
        means=zeros, variances=zeros, has_diffs=jnp.asarray(False)
    )
  diffs = data_pre[1:] - data_pre[:-1]
  means = jnp.mean(diffs, axis=0)
  variances = jnp.mean((diffs - means[None, :]) ** 2, axis=0)
  return UnitDiffStats(
      means=means, variances=variances, has_diffs=jnp.asarray(True)
  )


@jax.jit
def estimate_unit_noise_levels(data_pre: jnp.ndarray) -> jnp.ndarray:
  """Returns per-geo first-difference SD (`ddof=0`) of shape `(N,)`.

  Floored at `sqrt(1e-10)` when `T_pre >= 2`, or `1e-4` when `T_pre < 2`.
  """
  stats = compute_unit_diff_stats(data_pre)
  return jnp.where(
      stats.has_diffs,
      jnp.sqrt(jnp.maximum(stats.variances, _NOISE_VAR_FLOOR)),
      jnp.asarray(_SHORT_SERIES_NOISE, dtype=data_pre.dtype),
  )


@jax.jit
def estimate_pooled_noise_batch(
    diff_stats: UnitDiffStats,
    unit_masks: jnp.ndarray,
) -> jnp.ndarray:
  """Computes pooled control first-difference SD in `O(B * N)`.

  Uses Chan's within/between variance decomposition across active control geos.

  Args:
    diff_stats: Precomputed stats from `compute_unit_diff_stats`.
    unit_masks: (B, N) Binary control masks (1 for active control geos).

  Returns:
    (B,) Pooled SD (`ddof=0`), floored at `sqrt(1e-10)` (`1e-4` if `T_pre < 2`).
  """
  dtype = diff_stats.means.dtype
  masks = unit_masks.astype(dtype)
  n_co = jnp.maximum(jnp.sum(masks, axis=1), 1.0)
  pooled_mean = (masks @ diff_stats.means) / n_co
  within = (masks @ diff_stats.variances) / n_co
  between = (
      jnp.sum(
          masks * (diff_stats.means[None, :] - pooled_mean[:, None]) ** 2,
          axis=1,
      )
      / n_co
  )
  sigma = jnp.sqrt(jnp.maximum(within + between, _NOISE_VAR_FLOOR))
  return jnp.where(
      diff_stats.has_diffs,
      sigma,
      jnp.asarray(_SHORT_SERIES_NOISE, dtype=dtype),
  )


@jax.jit
def compute_unit_gram(
    data_pre: jnp.ndarray,
    zeta_omega: jnp.ndarray,
) -> UnitGram:
  """Builds the time-centered panel and shared regularized Gram matrix `H`.

  Args:
    data_pre: (T_pre, N) Normalized pre-period series.
    zeta_omega: (N,) Per-geo ridge scales (`eta_omega * s_j`).

  Returns:
    UnitGram with `centered_pre` `(T_pre, N)` and `hessian` `(N, N)` equal to
    `A^T A + T_pre * diag(zeta_omega^2)`.
  """
  t_pre = data_pre.shape[0]
  centered_pre = data_pre - jnp.mean(data_pre, axis=0, keepdims=True)
  ridge = t_pre * zeta_omega.astype(data_pre.dtype) ** 2
  hessian = jnp.dot(centered_pre.T, centered_pre) + jnp.diag(ridge)
  return UnitGram(centered_pre=centered_pre, hessian=hessian)


def _safe_fw_step_size(
    numerator: jnp.ndarray,
    denom: jnp.ndarray,
    active: jnp.ndarray,
) -> jnp.ndarray:
  """Returns clipped exact line-search step size, or 0 for inactive rows."""
  valid = denom > _DENOM_EPS
  safe_denom = jnp.where(valid, denom, 1.0)
  step = jnp.where(valid, numerator / safe_denom, 0.0)
  return jnp.where(active, jnp.clip(step, 0.0, 1.0), 0.0)


def _run_fw_loop(
    w_init: jnp.ndarray,
    aux_init: jnp.ndarray,
    step_fn: _StepFn,
    thresholds: jnp.ndarray,
    has_control: jnp.ndarray,
    max_iter: int,
    fw_tol: float,
) -> FrankWolfeResult:
  """Runs `fori_loop` when `fw_tol <= 0`, otherwise `while_loop`."""
  dtype = w_init.dtype
  zero = jnp.asarray(0.0, dtype=dtype)
  init_gap = jnp.where(has_control, jnp.asarray(jnp.inf, dtype=dtype), zero)

  if fw_tol <= 0.0:

    def fixed_body(_, state):
      weights, aux, _ = state
      return step_fn(weights, aux, has_control)

    weights, _, gap = jax.lax.fori_loop(
        0, max_iter, fixed_body, (w_init, aux_init, init_gap)
    )
    n_iter = jnp.where(has_control, jnp.int32(max_iter), jnp.int32(0))
    return FrankWolfeResult(
        weights=weights,
        n_iter=n_iter,
        duality_gap=jnp.where(has_control, gap, zero),
    )

  def cond_fun(state):
    step_idx, _, _, _, gap = state
    return (step_idx < max_iter) & jnp.any(has_control & (gap > thresholds))

  def while_body(state):
    step_idx, weights, aux, n_iter, prev_gap = state
    active = has_control & (prev_gap > thresholds)
    weights_next, aux_next, step_gap = step_fn(weights, aux, active)
    return (
        step_idx + 1,
        weights_next,
        aux_next,
        n_iter + active.astype(jnp.int32),
        jnp.where(active, step_gap, prev_gap),
    )

  init_state = (
      jnp.asarray(0, dtype=jnp.int32),
      w_init,
      aux_init,
      jnp.zeros((w_init.shape[0],), dtype=jnp.int32),
      init_gap,
  )
  _, weights, _, n_iter, gap = jax.lax.while_loop(
      cond_fun, while_body, init_state
  )
  return FrankWolfeResult(weights=weights, n_iter=n_iter, duality_gap=gap)


@functools.partial(jax.jit, static_argnames=('max_iter', 'fw_tol'))
def solve_unit_weights_batch(
    unit_gram: UnitGram,
    targets_pre: jnp.ndarray,
    unit_masks: jnp.ndarray,
    max_iter: int = 100,
    fw_tol: float = 0.0,
) -> FrankWolfeResult:
  """Solves batched SDID unit-weight QPs using a shared Gram matrix `H`.

  Concentrates out the intercept by time-centering and updates `H @ w`
  incrementally in `O(B * N)` per step.

  Args:
    unit_gram: Precomputed `(centered_pre, hessian)` from `compute_unit_gram`.
    targets_pre: (B, T_pre) Normalized treated average series per row.
    unit_masks: (B, N) Binary control masks (1 for active donor geos).
    max_iter: Maximum (or exact, when `fw_tol <= 0`) iterations.
    fw_tol: Relative duality-gap tolerance against the uniform-start objective.

  Returns:
    FrankWolfeResult with `weights` `(B, N)`, `n_iter` `(B,)`, and
    `duality_gap` `(B,)`.
  """
  centered_pre = unit_gram.centered_pre
  hessian = unit_gram.hessian
  dtype = hessian.dtype
  diag_h = jnp.diag(hessian)

  masks = unit_masks.astype(dtype)
  active_support = masks > 0.0
  n_co_raw = jnp.sum(masks, axis=1)
  has_control = n_co_raw > 0.0
  w_init = masks / jnp.where(has_control, n_co_raw, 1.0)[:, None]
  hw_init = jnp.dot(w_init, hessian)

  targets = targets_pre.astype(dtype)
  targets_centered = targets - jnp.mean(targets, axis=1, keepdims=True)
  linear_term = jnp.dot(targets_centered, centered_pre)
  obj_init = (
      jnp.sum(w_init * hw_init, axis=1)
      - 2.0 * jnp.sum(w_init * linear_term, axis=1)
      + jnp.sum(targets_centered**2, axis=1)
  )
  thresholds = jnp.asarray(fw_tol, dtype=dtype) * jnp.maximum(obj_init, 0.0)
  batch_idx = jnp.arange(masks.shape[0])
  pos_inf = jnp.asarray(jnp.inf, dtype=dtype)

  def step_fn(
      weights: jnp.ndarray,
      hw: jnp.ndarray,
      active: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    half_grad = hw - linear_term
    i_star = jnp.argmin(jnp.where(active_support, half_grad, pos_inf), axis=1)
    # Read the unmasked gradient so zero-control rows never emit inf.
    numerator = (
        jnp.sum(half_grad * weights, axis=1) - half_grad[batch_idx, i_star]
    )
    denom = (
        diag_h[i_star]
        - 2.0 * hw[batch_idx, i_star]
        + jnp.sum(weights * hw, axis=1)
    )
    step = _safe_fw_step_size(numerator, denom, active)
    weights_next = (1.0 - step[:, None]) * weights
    weights_next = weights_next.at[batch_idx, i_star].add(step)
    hw_next = (1.0 - step[:, None]) * hw + step[:, None] * hessian[i_star]
    return weights_next, hw_next, jnp.maximum(2.0 * numerator, 0.0)

  return _run_fw_loop(
      w_init, hw_init, step_fn, thresholds, has_control, max_iter, fw_tol
  )


@functools.partial(jax.jit, static_argnames=('max_iter', 'fw_tol'))
def solve_time_weights_batch(
    data_pre: jnp.ndarray,
    post_mean: jnp.ndarray,
    unit_masks: jnp.ndarray,
    zetas: jnp.ndarray,
    row_weights: jnp.ndarray,
    max_iter: int = 100,
    fw_tol: float = 0.0,
) -> FrankWolfeResult:
  """Solves batched SDID time-weight QPs using one batched GEMM per step.

  Minimizes `sum_j q_j (lam_0 + (Y_pre^T lam)_j - post_mean_j)^2 +
  N_co * zeta^2 * ||lam||^2` over the pre-period simplex, normalizing
  `row_weights` on active controls so `sum_j q_j = N_co`.

  Args:
    data_pre: (T_pre, N) Normalized pre-period series shared by the batch.
    post_mean: (N,) Normalized evaluation-period mean per geo.
    unit_masks: (B, N) Binary control masks (1 for active control geos).
    zetas: (B,) Pooled time-weight ridge scales (`eta_lambda * sigma_hat`).
    row_weights: (N,) Nonnegative per-geo weights (e.g. `1 / s_j^2`), normalized
      per row over active controls to sum to `N_co`.
    max_iter: Maximum (or exact, when `fw_tol <= 0`) iterations.
    fw_tol: Relative duality-gap tolerance against the uniform-start objective.

  Returns:
    FrankWolfeResult with `weights` `(B, T_pre)`, `n_iter` `(B,)`, and
    `duality_gap` `(B,)`.
  """
  dtype = data_pre.dtype
  t_pre = data_pre.shape[0]
  batch_size = unit_masks.shape[0]

  masks = unit_masks.astype(dtype)
  masked_weights = masks * row_weights.astype(dtype)[None, :]
  n_co_raw = jnp.sum(masks, axis=1)
  weight_sum = jnp.sum(masked_weights, axis=1)
  has_control = (n_co_raw > 0.0) & (weight_sum > 0.0)
  probs = masked_weights / jnp.where(has_control, weight_sum, 1.0)[:, None]
  q = probs * n_co_raw[:, None]
  etas = jnp.where(has_control, n_co_raw, 0.0) * zetas.astype(dtype) ** 2

  target = post_mean.astype(dtype)
  target_centered = target[None, :] - jnp.dot(probs, target)[:, None]
  data_pre_t = data_pre.T
  mean_pre = jnp.dot(probs, data_pre_t)

  pre_mean_by_unit = jnp.mean(data_pre, axis=0)
  ax_init = (
      pre_mean_by_unit[None, :] - jnp.dot(probs, pre_mean_by_unit)[:, None]
  )
  w_init = jnp.full((batch_size, t_pre), 1.0 / t_pre, dtype=dtype)
  obj_init = (
      jnp.sum(q * (ax_init - target_centered) ** 2, axis=1) + etas / t_pre
  )
  thresholds = jnp.asarray(fw_tol, dtype=dtype) * jnp.maximum(obj_init, 0.0)
  batch_idx = jnp.arange(batch_size)

  def step_fn(
      weights: jnp.ndarray,
      ax: jnp.ndarray,
      active: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    # Because sum_j q_err[:, j] == 0, centering data_pre cancels in the GEMM.
    q_err = q * (ax - target_centered)
    half_grad = jnp.dot(q_err, data_pre_t) + etas[:, None] * weights
    i_star = jnp.argmin(half_grad, axis=1)
    numerator = (
        jnp.sum(half_grad * weights, axis=1) - half_grad[batch_idx, i_star]
    )

    a_col = data_pre[i_star] - mean_pre[batch_idx, i_star][:, None]
    ad = a_col - ax
    d_sq = jnp.sum(weights**2, axis=1) - 2.0 * weights[batch_idx, i_star] + 1.0
    denom = jnp.sum(q * ad**2, axis=1) + etas * d_sq

    step = _safe_fw_step_size(numerator, denom, active)
    weights_next = (1.0 - step[:, None]) * weights
    weights_next = weights_next.at[batch_idx, i_star].add(step)
    ax_next = (1.0 - step[:, None]) * ax + step[:, None] * a_col
    return weights_next, ax_next, jnp.maximum(2.0 * numerator, 0.0)

  return _run_fw_loop(
      w_init, ax_init, step_fn, thresholds, has_control, max_iter, fw_tol
  )
