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

"""Tests for batched JAX Frank-Wolfe solvers and noise estimators."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from meridian_geox.methodology import frank_wolfe
import numpy as np
from scipy import optimize


def _unit_objective(
    data_pre: np.ndarray,
    target: np.ndarray,
    zeta_omega: np.ndarray,
    weights: np.ndarray,
    intercept: float,
) -> float:
  resid = intercept + data_pre @ weights - target
  t_pre = data_pre.shape[0]
  return float(np.sum(resid**2) + t_pre * np.sum((zeta_omega * weights) ** 2))


def _solve_unit_slsqp(
    data_pre: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    zeta_omega: np.ndarray,
) -> tuple[np.ndarray, float]:
  """Reference unit-weight QP with explicit intercept via SciPy SLSQP."""
  a = np.asarray(data_pre, dtype=np.float64)
  y = np.asarray(target, dtype=np.float64)
  z = np.asarray(zeta_omega, dtype=np.float64)
  m = np.asarray(mask, dtype=np.float64)
  t_pre, n_geos = a.shape
  ridge = t_pre * z**2

  def fun(params: np.ndarray) -> float:
    return _unit_objective(a, y, z, params[:n_geos], float(params[n_geos]))

  def jac(params: np.ndarray) -> np.ndarray:
    w, intercept = params[:n_geos], params[n_geos]
    resid = intercept + a @ w - y
    grad_w = 2.0 * (a.T @ resid + ridge * w)
    grad_0 = np.array([2.0 * np.sum(resid)])
    return np.concatenate([grad_w, grad_0])

  bounds: list[tuple[float | None, float | None]] = [
      (0.0, 1.0) if m[j] > 0.0 else (0.0, 0.0) for j in range(n_geos)
  ] + [(None, None)]
  w0 = m / np.sum(m)
  x0 = np.concatenate([w0, [np.mean(y - a @ w0)]])
  res = optimize.minimize(
      fun,
      x0,
      jac=jac,
      method='SLSQP',
      bounds=bounds,
      constraints={'type': 'eq', 'fun': lambda p: np.sum(p[:n_geos]) - 1.0},
      options={'ftol': 1e-13, 'maxiter': 2000},
  )
  assert res.success, res.message
  return res.x[:n_geos], float(res.fun)


def _normalized_q(mask: np.ndarray, row_weights: np.ndarray) -> np.ndarray:
  q = mask * row_weights
  return q * (np.sum(mask) / np.sum(q))


def _time_objective(
    data_pre: np.ndarray,
    post_mean: np.ndarray,
    q: np.ndarray,
    n_co: float,
    zeta: float,
    weights: np.ndarray,
    intercept: float,
) -> float:
  resid = intercept + data_pre.T @ weights - post_mean
  return float(np.sum(q * resid**2) + n_co * zeta**2 * np.sum(weights**2))


def _solve_time_slsqp(
    data_pre: np.ndarray,
    post_mean: np.ndarray,
    mask: np.ndarray,
    zeta: float,
    row_weights: np.ndarray,
) -> tuple[np.ndarray, float]:
  """Reference row-weighted time QP with explicit intercept via SciPy SLSQP."""
  a = np.asarray(data_pre, dtype=np.float64)
  y = np.asarray(post_mean, dtype=np.float64)
  m = np.asarray(mask, dtype=np.float64)
  rw = np.asarray(row_weights, dtype=np.float64)
  n_co = float(np.sum(m))
  q = _normalized_q(m, rw)
  eta = n_co * zeta**2
  t_pre = a.shape[0]

  def fun(params: np.ndarray) -> float:
    return _time_objective(a, y, q, n_co, zeta, params[:t_pre], params[t_pre])

  def jac(params: np.ndarray) -> np.ndarray:
    lam, intercept = params[:t_pre], params[t_pre]
    resid = intercept + a.T @ lam - y
    grad_lam = 2.0 * (a @ (q * resid) + eta * lam)
    grad_0 = np.array([2.0 * np.sum(q * resid)])
    return np.concatenate([grad_lam, grad_0])

  bounds = [(0.0, 1.0)] * t_pre + [(None, None)]
  lam0 = np.full(t_pre, 1.0 / t_pre)
  x0 = np.concatenate([lam0, [np.sum(q * (y - a.T @ lam0)) / n_co]])
  res = optimize.minimize(
      fun,
      x0,
      jac=jac,
      method='SLSQP',
      bounds=bounds,
      constraints={'type': 'eq', 'fun': lambda p: np.sum(p[:t_pre]) - 1.0},
      options={'ftol': 1e-13, 'maxiter': 2000},
  )
  assert res.success, res.message
  return res.x[:t_pre], float(res.fun)


class FrankWolfeTest(parameterized.TestCase):

  def test_estimate_unit_noise_levels_ddof0_and_floor(self):
    # Geo 0: diffs [1, 3, -1] (ddof=0 SD differs strongly from ddof=1).
    # Geo 1: constant series hits the sqrt(1e-10) = 1e-5 floor.
    # Geo 2: diffs [2, 2, 2] has nonzero mean and zero variance -> floor.
    data_pre = jnp.array(
        [[1.0, 5.0, 0.0], [2.0, 5.0, 2.0], [5.0, 5.0, 4.0], [4.0, 5.0, 6.0]],
        dtype=jnp.float32,
    )

    actual = frank_wolfe.estimate_unit_noise_levels(data_pre)

    self.assertEqual(actual.shape, (3,))
    expected_geo0 = np.std([1.0, 3.0, -1.0], ddof=0)
    np.testing.assert_allclose(
        actual, [expected_geo0, 1e-5, 1e-5], rtol=5e-5, atol=1e-7
    )

  @parameterized.named_parameters(('empty', 0), ('single_step', 1))
  def test_noise_short_series_returns_fallback(self, t_pre):
    data_pre = jnp.ones((t_pre, 3), dtype=jnp.float32)
    masks = jnp.array([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=jnp.float32)

    unit_noise = frank_wolfe.estimate_unit_noise_levels(data_pre)
    stats = frank_wolfe.compute_unit_diff_stats(data_pre)
    pooled_noise = frank_wolfe.estimate_pooled_noise_batch(stats, masks)

    self.assertEqual(unit_noise.shape, (3,))
    self.assertEqual(pooled_noise.shape, (2,))
    np.testing.assert_allclose(unit_noise, np.full(3, 1e-4), atol=1e-7)
    np.testing.assert_allclose(pooled_noise, np.full(2, 1e-4), atol=1e-7)

  def test_estimate_pooled_noise_batch_matches_numpy(self):
    # Geo 0 and geo 1 have distinct diff means so the between-geo term matters.
    # Geo 2 is constant (floor). Geo 3 is huge and masked out of row 0.
    data_pre = jnp.array(
        [
            [0.0, 0.0, 3.0, 0.0],
            [1.0, 5.0, 3.0, 100.0],
            [3.0, 11.0, 3.0, -50.0],
            [4.0, 15.0, 3.0, 200.0],
            [6.0, 21.0, 3.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    masks = jnp.array(
        [
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 1.0],
        ],
        dtype=jnp.float32,
    )

    stats = frank_wolfe.compute_unit_diff_stats(data_pre)
    actual = frank_wolfe.estimate_pooled_noise_batch(stats, masks)

    raw = np.asarray(data_pre)
    expected = [
        np.std(np.diff(raw[:, [0, 1]], axis=0), ddof=0),
        1e-5,
        1e-5,
        np.std(np.diff(raw[:, [0, 2, 3]], axis=0), ddof=0),
    ]
    self.assertEqual(actual.shape, (4,))
    np.testing.assert_allclose(
        stats.means, np.mean(np.diff(raw, axis=0), axis=0), atol=1e-6
    )
    np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=1e-7)

  def test_unit_weights_analytical_per_geo_ridge_and_intercept(self):
    # Row 0: centered columns [-1, 1] and [1, -1], target [0.2, -0.2],
    # T_pre = 2, zeta_omega = [0.5, 1.5, 0.0]. Minimizing 2*(0.8 - 2w)^2 +
    # 2*(0.25 w^2 + 2.25 (1 - w)^2) gives 26 w = 15.4 -> w_0 = 7.7 / 13.
    # Row 1: target [-5, 5] pushes the unconstrained step past 1.0 -> [1, 0, 0].
    # Level shifts verify intercept elimination; masked geo 2 stays zero.
    data_pre = jnp.array(
        [[4.0, 11.0, 99.2], [6.0, 9.0, 98.8]], dtype=jnp.float32
    )
    targets = jnp.array([[50.2, 49.8], [0.0, 10.0]], dtype=jnp.float32)
    masks = jnp.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=jnp.float32)
    zeta_omega = jnp.array([0.5, 1.5, 0.0], dtype=jnp.float32)

    gram = frank_wolfe.compute_unit_gram(data_pre, zeta_omega)
    result = frank_wolfe.solve_unit_weights_batch(
        gram, targets, masks, max_iter=2000
    )

    self.assertEqual(result.weights.shape, (2, 3))
    self.assertEqual(result.n_iter.shape, (2,))
    self.assertEqual(result.duality_gap.shape, (2,))
    expected_w0 = 7.7 / 13.0
    np.testing.assert_allclose(
        result.weights[0], [expected_w0, 1.0 - expected_w0, 0.0], atol=2e-3
    )
    np.testing.assert_allclose(result.weights[1], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_array_equal(result.weights[:, 2], [0.0, 0.0])
    np.testing.assert_array_equal(result.n_iter, [2000, 2000])

  @parameterized.named_parameters(
      # Unregularized FW drops zero-weight boundary vertices at O(1 / k).
      ('unregularized', 0.0, 1e-3, 5e-3),
      ('per_geo_ridge', 1.0, 1e-4, 2e-3),
  )
  def test_unit_weights_batch_matches_slsqp(
      self, eta_omega, obj_rtol, weight_atol
  ):
    data_key, target_key, noise_key = jax.random.split(jax.random.key(11), 3)
    data_pre = 1.0 + 0.15 * jax.random.normal(data_key, (16, 6))
    targets = 1.0 + 0.15 * jax.random.normal(target_key, (3, 16))
    masks = jnp.array(
        [
            [1, 1, 0, 1, 1, 0],
            [0, 1, 1, 1, 0, 1],
            [1, 0, 1, 1, 1, 1],
        ],
        dtype=jnp.float32,
    )
    unit_noise = jnp.exp(jax.random.normal(noise_key, (6,))) * 0.1
    zeta_omega = eta_omega * unit_noise

    gram = frank_wolfe.compute_unit_gram(data_pre, zeta_omega)
    result = frank_wolfe.solve_unit_weights_batch(
        gram, targets, masks, max_iter=4000
    )

    self.assertEqual(result.weights.shape, (3, 6))
    raw_pre = np.asarray(data_pre, dtype=np.float64)
    raw_zeta = np.asarray(zeta_omega, dtype=np.float64)
    for b in range(3):
      w_fw = np.asarray(result.weights[b], dtype=np.float64)
      raw_mask = np.asarray(masks[b], dtype=np.float64)
      raw_tgt = np.asarray(targets[b], dtype=np.float64)
      w_ref, obj_ref = _solve_unit_slsqp(raw_pre, raw_tgt, raw_mask, raw_zeta)
      intercept_fw = float(np.mean(raw_tgt - raw_pre @ w_fw))
      obj_fw = _unit_objective(raw_pre, raw_tgt, raw_zeta, w_fw, intercept_fw)

      np.testing.assert_allclose(np.sum(w_fw), 1.0, atol=5e-5)
      self.assertTrue(np.all(w_fw >= -1e-6))
      np.testing.assert_array_equal(w_fw[raw_mask == 0.0], 0.0)
      np.testing.assert_allclose(obj_fw, obj_ref, rtol=obj_rtol, atol=1e-5)
      self.assertLessEqual(
          obj_fw - obj_ref, float(result.duality_gap[b]) + 1e-4
      )
      np.testing.assert_allclose(w_fw, w_ref, atol=weight_atol)

  def test_time_weights_analytical_row_weighting_and_invariance(self):
    # Active geos have data_pre = [[0, 1], [1, 0]], post_mean = [0.2, 0.8],
    # row_weights = [1, 3] -> probs = [0.25, 0.75], q = [0.5, 1.5] (N_co = 2).
    # Centered residuals for lam = [w, 1 - w] are [1.2 - 1.5w, -0.4 + 0.5w],
    # giving q-weighted SSE 1.5 * (0.8 - w)^2. With zeta = 0.5 (eta = 0.5),
    # 3 * (w - 0.8) + 2w - 1 = 0 -> w = 0.68. Masked geo 2 must be ignored.
    data_pre = jnp.array([[0.0, 1.0, 99.0], [1.0, 0.0, -50.0]])
    post_mean = jnp.array([0.2, 0.8, 123.0])
    masks = jnp.array([[1.0, 1.0, 0.0]])
    zetas = jnp.array([0.5])
    row_weights = jnp.array([1.0, 3.0, 1e6])

    res = frank_wolfe.solve_time_weights_batch(
        data_pre, post_mean, masks, zetas, row_weights, max_iter=2000
    )
    res_scaled = frank_wolfe.solve_time_weights_batch(
        data_pre,
        post_mean + 25.0,
        masks,
        zetas,
        row_weights * 10.0,
        max_iter=2000,
    )

    self.assertEqual(res.weights.shape, (1, 2))
    np.testing.assert_allclose(res.weights[0], [0.68, 0.32], atol=2e-3)
    np.testing.assert_allclose(res_scaled.weights, res.weights, atol=5e-5)

  def test_time_weights_keeps_exact_uniform_optimum(self):
    # Centered uniform prediction is [-0.5, 0.5] != 0 and matches post_mean,
    # so the first step must keep [0.5, 0.5] with zero duality gap.
    data_pre = jnp.array([[0.0, 2.0], [2.0, 2.0]], dtype=jnp.float32)
    post_mean = jnp.array([1.0, 2.0], dtype=jnp.float32)
    masks = jnp.array([[1.0, 1.0]], dtype=jnp.float32)

    res = frank_wolfe.solve_time_weights_batch(
        data_pre,
        post_mean,
        masks,
        jnp.array([0.5], dtype=jnp.float32),
        jnp.ones(2, dtype=jnp.float32),
        max_iter=5,
        fw_tol=1e-6,
    )

    self.assertEqual(int(res.n_iter[0]), 1)
    np.testing.assert_allclose(res.weights[0], [0.5, 0.5], atol=1e-6)
    self.assertAlmostEqual(float(res.duality_gap[0]), 0.0, places=6)

  @parameterized.named_parameters(
      ('equal_weights', [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
      ('inverse_noise', [100.0, 25.0, 4.0, 1.0, 16.0, 0.25]),
  )
  def test_time_weights_batch_matches_slsqp(self, weights_list):
    pre_key, post_key = jax.random.split(jax.random.key(23), 2)
    data_pre = 1.0 + 0.15 * jax.random.normal(pre_key, (10, 6))
    post_mean = 1.0 + 0.15 * jax.random.normal(post_key, (6,))
    masks = jnp.array(
        [
            [1, 1, 0, 1, 1, 0],
            [0, 1, 1, 1, 0, 1],
            [1, 0, 1, 1, 1, 1],
        ],
        dtype=jnp.float32,
    )
    zetas = jnp.array([1e-3, 1e-2, 5e-4], dtype=jnp.float32)
    row_weights = jnp.array(weights_list, dtype=jnp.float32)

    result = frank_wolfe.solve_time_weights_batch(
        data_pre, post_mean, masks, zetas, row_weights, max_iter=5000
    )

    self.assertEqual(result.weights.shape, (3, 10))
    raw_pre = np.asarray(data_pre, dtype=np.float64)
    raw_post = np.asarray(post_mean, dtype=np.float64)
    raw_rw = np.asarray(row_weights, dtype=np.float64)
    for b in range(3):
      lam_fw = np.asarray(result.weights[b], dtype=np.float64)
      raw_mask = np.asarray(masks[b], dtype=np.float64)
      lam_ref, obj_ref = _solve_time_slsqp(
          raw_pre, raw_post, raw_mask, float(zetas[b]), raw_rw
      )
      n_co = float(np.sum(raw_mask))
      q = _normalized_q(raw_mask, raw_rw)
      intercept_fw = float(np.sum(q * (raw_post - raw_pre.T @ lam_fw)) / n_co)
      obj_fw = _time_objective(
          raw_pre, raw_post, q, n_co, float(zetas[b]), lam_fw, intercept_fw
      )

      np.testing.assert_allclose(np.sum(lam_fw), 1.0, atol=5e-5)
      self.assertTrue(np.all(lam_fw >= -1e-6))
      np.testing.assert_allclose(obj_fw, obj_ref, rtol=1e-4, atol=1e-5)
      np.testing.assert_allclose(lam_fw, lam_ref, atol=3e-3)

  @parameterized.named_parameters(('zero_tol', 0.0), ('negative_tol', -1.0))
  def test_nonpositive_fw_tol_runs_fixed_max_iter(self, fw_tol):
    # A single active control geo starts at the exact optimum (duality gap 0),
    # so only the fixed fori_loop reaches max_iter instead of stopping at 1.
    # Use T_pre = 4 so 1 / T_pre is exact in float32 (no FMA rounding drift).
    data_pre = jnp.array([[1.0, 2.0], [3.0, 4.0], [2.0, 5.0], [2.0, 1.0]])
    targets = jnp.array([[1.5, 2.5, 3.0, 2.0]])
    post_mean = jnp.array([2.0, 3.0])
    masks = jnp.array([[1.0, 0.0]])
    gram = frank_wolfe.compute_unit_gram(data_pre, jnp.array([0.2, 0.2]))

    unit_fixed = frank_wolfe.solve_unit_weights_batch(
        gram, targets, masks, max_iter=12, fw_tol=fw_tol
    )
    time_fixed = frank_wolfe.solve_time_weights_batch(
        data_pre, post_mean, masks, jnp.array([0.1]), jnp.ones(2),
        max_iter=12, fw_tol=fw_tol,
    )
    unit_early = frank_wolfe.solve_unit_weights_batch(
        gram, targets, masks, max_iter=12, fw_tol=1e-6
    )
    time_early = frank_wolfe.solve_time_weights_batch(
        data_pre, post_mean, masks, jnp.array([0.1]), jnp.ones(2),
        max_iter=12, fw_tol=1e-6,
    )

    self.assertEqual(int(unit_fixed.n_iter[0]), 12)
    self.assertEqual(int(time_fixed.n_iter[0]), 12)
    self.assertEqual(int(unit_early.n_iter[0]), 1)
    self.assertEqual(int(time_early.n_iter[0]), 1)
    np.testing.assert_allclose(unit_fixed.weights[0], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(time_fixed.weights[0], np.full(4, 0.25),
                               atol=1e-6)

  def test_early_stopping_freezes_converged_rows_and_gap_bounds_excess(self):
    pre_key, tgt_key, post_key = jax.random.split(jax.random.key(31), 3)
    data_pre = 1.0 + 0.2 * jax.random.normal(pre_key, (18, 6))
    targets = 1.0 + 0.2 * jax.random.normal(tgt_key, (2, 18))
    post_mean = 1.0 + 0.2 * jax.random.normal(post_key, (6,))
    # Row 0 has 1 control (stops at iter 1); row 1 needs multiple iterations.
    masks = jnp.array([[1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0]], jnp.float32)
    zeta_omega = jnp.full((6,), 0.3, dtype=jnp.float32)
    row_weights = jnp.array([4.0, 1.0, 2.0, 0.5, 1.5, 1.0], dtype=jnp.float32)
    gram = frank_wolfe.compute_unit_gram(data_pre, zeta_omega)

    unit_early = frank_wolfe.solve_unit_weights_batch(
        gram, targets, masks, max_iter=500, fw_tol=1e-2
    )
    time_early = frank_wolfe.solve_time_weights_batch(
        data_pre, post_mean, masks, jnp.array([0.05, 0.05]), row_weights,
        max_iter=500, fw_tol=1e-2,
    )

    self.assertEqual(int(unit_early.n_iter[0]), 1)
    self.assertGreater(int(unit_early.n_iter[1]), 1)
    self.assertLess(int(unit_early.n_iter[1]), 500)
    self.assertEqual(int(time_early.n_iter[0]), 1)
    self.assertGreater(int(time_early.n_iter[1]), 1)
    self.assertLess(int(time_early.n_iter[1]), 500)

    # Stopping respects fw_tol * obj_init, and coarse gap bounds f(w) - f(w*).
    raw_pre = np.asarray(data_pre, dtype=np.float64)
    raw_tgt = np.asarray(targets[1], dtype=np.float64)
    raw_zeta = np.asarray(zeta_omega, dtype=np.float64)
    raw_mask = np.asarray(masks[1], dtype=np.float64)
    w_unif = raw_mask / np.sum(raw_mask)
    unit_obj_init = _unit_objective(
        raw_pre, raw_tgt, raw_zeta, w_unif,
        float(np.mean(raw_tgt - raw_pre @ w_unif)),
    )
    self.assertEqual(float(unit_early.duality_gap[0]), 0.0)
    self.assertGreater(float(unit_early.duality_gap[1]), 0.0)
    self.assertLessEqual(float(unit_early.duality_gap[1]), 1e-2 * unit_obj_init)
    prev_unit = frank_wolfe.solve_unit_weights_batch(
        gram, targets[1:], masks[1:], max_iter=int(unit_early.n_iter[1]) - 1
    )
    self.assertGreater(float(prev_unit.duality_gap[0]), 1e-2 * unit_obj_init)

    coarse_unit = frank_wolfe.solve_unit_weights_batch(
        gram, targets[1:], masks[1:], max_iter=5
    )
    capped_unit = frank_wolfe.solve_unit_weights_batch(
        gram, targets[1:], masks[1:], max_iter=5, fw_tol=1e-12
    )
    self.assertEqual(int(capped_unit.n_iter[0]), 5)
    np.testing.assert_allclose(
        capped_unit.weights, coarse_unit.weights, atol=1e-6
    )
    _, obj_star = _solve_unit_slsqp(raw_pre, raw_tgt, raw_mask, raw_zeta)
    w_coarse = np.asarray(coarse_unit.weights[0], dtype=np.float64)
    obj_coarse = _unit_objective(
        raw_pre, raw_tgt, raw_zeta, w_coarse,
        float(np.mean(raw_tgt - raw_pre @ w_coarse)),
    )
    self.assertGreaterEqual(
        float(coarse_unit.duality_gap[0]), obj_coarse - obj_star - 1e-4
    )

    raw_post = np.asarray(post_mean, dtype=np.float64)
    raw_rw = np.asarray(row_weights, dtype=np.float64)
    n_co = float(np.sum(raw_mask))
    q = _normalized_q(raw_mask, raw_rw)
    lam_unif = np.full(raw_pre.shape[0], 1.0 / raw_pre.shape[0])
    time_obj_init = _time_objective(
        raw_pre, raw_post, q, n_co, 0.05, lam_unif,
        float(np.sum(q * (raw_post - raw_pre.T @ lam_unif)) / n_co),
    )
    self.assertEqual(float(time_early.duality_gap[0]), 0.0)
    self.assertLessEqual(float(time_early.duality_gap[1]), 1e-2 * time_obj_init)

    coarse_time = frank_wolfe.solve_time_weights_batch(
        data_pre, post_mean, masks[1:], jnp.array([0.05]), row_weights,
        max_iter=5,
    )
    _, t_obj_star = _solve_time_slsqp(raw_pre, raw_post, raw_mask, 0.05, raw_rw)
    lam_c = np.asarray(coarse_time.weights[0], dtype=np.float64)
    icpt = float(np.sum(q * (raw_post - raw_pre.T @ lam_c)) / n_co)
    t_obj_c = _time_objective(raw_pre, raw_post, q, n_co, 0.05, lam_c, icpt)
    self.assertGreaterEqual(
        float(coarse_time.duality_gap[0]), t_obj_c - t_obj_star - 1e-4
    )

  @parameterized.named_parameters(('fixed', 0.0), ('early_stop', 1e-2))
  def test_zero_control_rows_stay_finite_without_leakage(self, fw_tol):
    pre_key, tgt_key, post_key = jax.random.split(jax.random.key(41), 3)
    data_pre = 1.0 + 0.1 * jax.random.normal(pre_key, (8, 4))
    targets = 1.0 + 0.1 * jax.random.normal(tgt_key, (3, 8))
    post_mean = 1.0 + 0.1 * jax.random.normal(post_key, (4,))
    masks = jnp.array(
        [[1, 1, 0, 1], [0, 0, 0, 0], [0, 1, 1, 0]], dtype=jnp.float32
    )
    zeta_omega = jnp.full((4,), 0.2, dtype=jnp.float32)
    zetas = jnp.array([0.01, 0.01, 0.01], dtype=jnp.float32)
    row_weights = jnp.array([2.0, 1.0, 3.0, 0.5], dtype=jnp.float32)
    gram = frank_wolfe.compute_unit_gram(data_pre, zeta_omega)

    u_mixed = frank_wolfe.solve_unit_weights_batch(
        gram, targets, masks, max_iter=20, fw_tol=fw_tol
    )
    u_valid = frank_wolfe.solve_unit_weights_batch(
        gram, targets[::2], masks[::2], max_iter=20, fw_tol=fw_tol
    )
    np.testing.assert_array_equal(u_mixed.weights[1], np.zeros(4))
    self.assertEqual(int(u_mixed.n_iter[1]), 0)
    self.assertEqual(float(u_mixed.duality_gap[1]), 0.0)
    np.testing.assert_allclose(u_mixed.weights[::2], u_valid.weights, atol=1e-5)
    np.testing.assert_array_equal(u_mixed.n_iter[::2], u_valid.n_iter)

    t_mixed = frank_wolfe.solve_time_weights_batch(
        data_pre, post_mean, masks, zetas, row_weights,
        max_iter=20, fw_tol=fw_tol,
    )
    t_valid = frank_wolfe.solve_time_weights_batch(
        data_pre, post_mean, masks[::2], zetas[::2], row_weights,
        max_iter=20, fw_tol=fw_tol,
    )
    np.testing.assert_allclose(t_mixed.weights[1], np.full(8, 0.125), atol=1e-6)
    self.assertEqual(int(t_mixed.n_iter[1]), 0)
    self.assertEqual(float(t_mixed.duality_gap[1]), 0.0)
    np.testing.assert_allclose(t_mixed.weights[::2], t_valid.weights, atol=1e-5)
    np.testing.assert_array_equal(t_mixed.n_iter[::2], t_valid.n_iter)

    # All-zero-control batch (and zero active row weights for time weights).
    empty_masks = jnp.zeros((2, 4), dtype=jnp.float32)
    u_empty = frank_wolfe.solve_unit_weights_batch(
        gram, targets[:2], empty_masks, max_iter=20, fw_tol=fw_tol
    )
    t_zero_rw = frank_wolfe.solve_time_weights_batch(
        data_pre, post_mean, masks[:2], zetas[:2], jnp.zeros(4),
        max_iter=20, fw_tol=fw_tol,
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(u_empty.weights))))
    np.testing.assert_array_equal(u_empty.n_iter, [0, 0])
    np.testing.assert_array_equal(t_zero_rw.n_iter, [0, 0])
    np.testing.assert_array_equal(t_zero_rw.duality_gap, [0.0, 0.0])

  @parameterized.named_parameters(('fixed', 0.0), ('early_stop', 1e-2))
  def test_empty_batch_preserves_shapes(self, fw_tol):
    data_pre = jnp.ones((6, 4), dtype=jnp.float32)
    masks = jnp.empty((0, 4), dtype=jnp.float32)
    targets = jnp.empty((0, 6), dtype=jnp.float32)
    zetas = jnp.empty((0,), dtype=jnp.float32)

    stats = frank_wolfe.compute_unit_diff_stats(data_pre)
    pooled = frank_wolfe.estimate_pooled_noise_batch(stats, masks)
    gram = frank_wolfe.compute_unit_gram(data_pre, jnp.ones(4))
    u_res = frank_wolfe.solve_unit_weights_batch(
        gram, targets, masks, max_iter=10, fw_tol=fw_tol
    )
    t_res = frank_wolfe.solve_time_weights_batch(
        data_pre, jnp.ones(4), masks, zetas, jnp.ones(4),
        max_iter=10, fw_tol=fw_tol,
    )

    self.assertEqual(pooled.shape, (0,))
    self.assertEqual(u_res.weights.shape, (0, 4))
    self.assertEqual(u_res.n_iter.shape, (0,))
    self.assertEqual(u_res.duality_gap.shape, (0,))
    self.assertEqual(t_res.weights.shape, (0, 6))
    self.assertEqual(t_res.n_iter.shape, (0,))
    self.assertEqual(t_res.duality_gap.shape, (0,))


if __name__ == '__main__':
  absltest.main()
