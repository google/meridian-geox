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

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.scipy import stats
from meridian_geox import api
from meridian_geox.methodology import registry
from meridian_geox.methodology import tbr
import numpy as np
import pandas as pd

from absl.testing import absltest


class TbrTest(parameterized.TestCase):

  def test_fit_linear_regression(self):
    # y = 2 + 3x.
    x = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = 2.0 + 3.0 * x
    alpha, beta = tbr._fit_linear_regression(x, y)
    np.testing.assert_allclose(alpha, 2.0, rtol=5e-5, atol=5e-5)
    np.testing.assert_allclose(beta, 3.0, rtol=5e-5, atol=5e-5)

  def test_fit_linear_regression_constant_x(self):
    # x is constant. Denominator in slope calculation is 0.
    x = jnp.array([100.0, 100.0, 100.0])
    y = jnp.array([110.0, 120.0, 130.0])
    alpha, beta = tbr._fit_linear_regression(x, y)
    # Slope should be 0.0, intercept should be mean(y) = 120.0.
    np.testing.assert_allclose(beta, 0.0, rtol=5e-5, atol=5e-5)
    np.testing.assert_allclose(alpha, 120.0, rtol=5e-5, atol=5e-5)

  def test_compute_group_mean(self):
    # 2 time points, 4 geos.
    data = jnp.array([[10.0, 20.0, 30.0, 40.0], [15.0, 25.0, 35.0, 45.0]])
    # Geos 0 and 2 are treated (indices 0, 2).
    mask = jnp.array([1.0, 0.0, 1.0, 0.0])

    y_mean = tbr._compute_group_mean(data, mask, 1.0)
    x_mean = tbr._compute_group_mean(data, mask, 0.0)

    # Treated: (10+30)/2=20, (15+35)/2=25.
    expected_y_mean = jnp.array([20.0, 25.0])
    # Control: (20+40)/2=30, (25+45)/2=35.
    expected_x_mean = jnp.array([30.0, 35.0])

    np.testing.assert_allclose(y_mean, expected_y_mean, rtol=5e-5, atol=5e-5)
    np.testing.assert_allclose(x_mean, expected_x_mean, rtol=5e-5, atol=5e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name='two_treatment_geos',
          # Control mean x = [1, 2, 3, 4] (columns x - 1 and x + 1);
          # geo 0: 2 + 3x, geo 1: 1 + 0.5x.
          pretest_spend=[
              [5.0, 1.5, 0.0, 2.0], [8.0, 2.0, 1.0, 3.0],
              [11.0, 2.5, 2.0, 4.0], [14.0, 3.0, 3.0, 5.0],
          ],
          # Control mean x = [6, 7].
          test_spend=[[0.0, 0.0, 5.0, 7.0], [0.0, 0.0, 6.0, 8.0]],
          treatment_mask=[1.0, 1.0, 0.0, 0.0],
          # Control columns are fits of their own spend: x - 1 and x + 1.
          expected=[[20.0, 4.0, 5.0, 7.0], [23.0, 4.5, 6.0, 8.0]],
      ),
      dict(
          testcase_name='two_cells_share_the_control_mean',
          # Same geos as above, but geo 1 is in cell 2: the cell ids do not
          # matter, only which geos are control.
          pretest_spend=[
              [5.0, 1.5, 0.0, 2.0], [8.0, 2.0, 1.0, 3.0],
              [11.0, 2.5, 2.0, 4.0], [14.0, 3.0, 3.0, 5.0],
          ],
          test_spend=[[0.0, 0.0, 5.0, 7.0], [0.0, 0.0, 6.0, 8.0]],
          treatment_mask=[1.0, 2.0, 0.0, 0.0],
          expected=[[20.0, 4.0, 5.0, 7.0], [23.0, 4.5, 6.0, 8.0]],
      ),
      dict(
          testcase_name='negative_slope_is_clipped_to_the_pretest_mean',
          # Control mean x = [2, 3, 4, 5]; geo 0: 10 - x. Like the arm-level
          # TBR, a negative slope is clipped to 0, so the counterfactual is the
          # geo's mean pre-test spend, 6.5.
          pretest_spend=[
              [8.0, 0.0, 2.0, 4.0], [7.0, 1.0, 3.0, 5.0],
              [6.0, 2.0, 4.0, 6.0], [5.0, 3.0, 5.0, 7.0],
          ],
          # Control mean x = [6, 7].
          test_spend=[[0.0, 4.0, 6.0, 8.0], [0.0, 5.0, 7.0, 9.0]],
          treatment_mask=[1.0, 0.0, 0.0, 0.0],
          expected=[[6.5, 4.0, 6.0, 8.0], [6.5, 5.0, 7.0, 9.0]],
      ),
      dict(
          testcase_name='constant_control_mean_predicts_the_pretest_mean',
          # A constant regressor gives slope 0 and intercept mean(y), so the
          # counterfactual is the geo's mean pre-test spend whatever the test
          # control spend.
          pretest_spend=[[1.0, 5.0, 5.0], [2.0, 5.0, 5.0], [3.0, 5.0, 5.0]],
          test_spend=[[0.0, 5.0, 5.0], [0.0, 9.0, 9.0]],
          treatment_mask=[1.0, 0.0, 0.0],
          expected=[[2.0, 5.0, 5.0], [2.0, 5.0, 5.0]],
      ),
      dict(
          testcase_name='negative_prediction_is_clipped_to_zero',
          # Control mean x = [2, 3, 4, 5]; geo 0: 3x - 5 (positive slope 3,
          # negative intercept -5). On day 0 (x = 1), 3x - 5 = -2 is clipped to
          # 0; on day 1 (x = 3), 3x - 5 = 4 is unchanged.
          pretest_spend=[
              [1.0, 1.0, 3.0],
              [4.0, 2.0, 4.0],
              [7.0, 3.0, 5.0],
              [10.0, 4.0, 6.0],
          ],
          test_spend=[[0.0, 0.0, 2.0], [0.0, 2.0, 4.0]],  # x = [1, 3].
          treatment_mask=[1.0, 0.0, 0.0],
          expected=[[0.0, 0.0, 2.0], [4.0, 2.0, 4.0]],
      ),
  )
  def test_compute_geo_counterfactual_spend(
      self, pretest_spend, test_spend, treatment_mask, expected
  ):
    counterfactual = tbr.compute_geo_counterfactual_spend(
        jnp.array(pretest_spend),
        jnp.array(test_spend),
        jnp.array(treatment_mask),
    )

    self.assertEqual(counterfactual.shape, np.shape(expected))
    np.testing.assert_allclose(counterfactual, expected, rtol=5e-5, atol=5e-5)

  def test_compute_geo_counterfactual_spend_matches_least_squares(self):
    # Noisy data: each geo's prediction is its own OLS fit on the control mean,
    # with negative slopes and negative predictions clipped to 0.
    key_pre, key_test = jax.random.split(jax.random.key(1))
    pretest_spend = jax.random.uniform(
        key_pre, (30, 6), minval=1.0, maxval=10.0
    )
    test_spend = jax.random.uniform(key_test, (7, 6), minval=1.0, maxval=10.0)
    mask = jnp.array([1.0, 2.0, 1.0, 0.0, 0.0, 0.0])

    counterfactual = tbr.compute_geo_counterfactual_spend(
        pretest_spend, test_spend, mask
    )

    control = np.asarray(mask) == 0.0
    x_pre = np.asarray(pretest_spend)[:, control].mean(axis=1)
    x_test = np.asarray(test_spend)[:, control].mean(axis=1)
    expected = []
    for g in range(6):
      y_pre = np.asarray(pretest_spend)[:, g]
      slope = max(0.0, np.polyfit(x_pre, y_pre, 1)[0])
      expected.append(
          np.maximum(0.0, y_pre.mean() + slope * (x_test - x_pre.mean()))
      )
    expected = np.stack(expected, axis=1)
    np.testing.assert_allclose(counterfactual, expected, rtol=1e-4, atol=1e-4)
    # The test-period spend of treatment geos never enters the prediction.
    altered = test_spend.at[:, 0].set(1e6)
    np.testing.assert_allclose(
        tbr.compute_geo_counterfactual_spend(pretest_spend, altered, mask),
        counterfactual,
        rtol=1e-6,
    )

  def test_get_r2_perfect_correlation(self):
    # Create data where treated is exactly 2 * control + 1.
    t = 10
    n_geos = 4
    # Control data.
    control_data = jax.random.normal(jax.random.PRNGKey(0), (t, n_geos // 2))
    # Treated data perfectly correlated.
    treated_data = 2.0 * control_data + 1.0

    data_pre = jnp.concatenate([treated_data, control_data], axis=1)
    data_val = data_pre  # validation same as pre for this test.

    # First half is treated, second half is control.
    mask = jnp.concatenate([jnp.ones(n_geos // 2), jnp.zeros(n_geos // 2)])
    treatment_masks = mask[None, :]  # Batch of size 1.

    r2 = tbr.get_r2(data_pre, data_val, treatment_masks, jnp.array([1.0]))

    # Verify that R2 is close to 1.0 due to perfect linear relationship.
    np.testing.assert_allclose(r2, 1.0, rtol=5e-5, atol=5e-5)

  def test_get_r2_negative_correlation_clamped_to_zero(self):
    # Create data where treated is negatively correlated with control
    # (-2 * control + 1).
    t = 10
    n_geos = 4
    control_data = jax.random.normal(jax.random.PRNGKey(0), (t, n_geos // 2))
    treated_data = -2.0 * control_data + 1.0

    data_pre = jnp.concatenate([treated_data, control_data], axis=1)
    data_val = data_pre

    mask = jnp.concatenate([jnp.ones(n_geos // 2), jnp.zeros(n_geos // 2)])
    treatment_masks = mask[None, :]

    r2 = tbr.get_r2(data_pre, data_val, treatment_masks, jnp.array([1.0]))

    # Because negative slope is clamped to 0, R2 is <= 0.0.
    self.assertLessEqual(float(r2[0, 0]), 0.0)

  def test_fit_linear_regression_negative_slope_clamped(self):
    x = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = jnp.array([5.0, 4.0, 3.0, 2.0, 1.0])  # negative slope -1.0
    intercept, slope = tbr._fit_linear_regression(x, y)
    self.assertAlmostEqual(float(slope), 0.0)
    self.assertAlmostEqual(float(intercept), 3.0)

  def test_get_r2_multicell(self):
    t = 10
    # Control data.
    control_data = jax.random.normal(jax.random.PRNGKey(0), (t, 2))
    # Cell 1 data perfectly correlated.
    cell1_data = 2.0 * control_data + 1.0
    # Cell 2 data perfectly correlated with different slope/intercept.
    cell2_data = 0.5 * control_data - 1.0

    data_pre = jnp.concatenate([cell1_data, cell2_data, control_data], axis=1)
    data_val = data_pre  # validation same as pre for this test.

    # Geos 0,1 are Cell 1; Geos 2,3 are Cell 2; Geos 4,5 are Control.
    mask = jnp.array([1.0, 1.0, 2.0, 2.0, 0.0, 0.0])
    treatment_masks = mask[None, :]  # Batch of size 1.

    cell_ids = jnp.array([1.0, 2.0])
    r2 = tbr.get_r2(data_pre, data_val, treatment_masks, cell_ids)

    # Verify that R2 is close to 1.0 for both cells due to perfect linear
    # relationship. Shape should be (1, 2)
    self.assertEqual(r2.shape, (1, 2))
    np.testing.assert_allclose(r2, 1.0, rtol=5e-5, atol=5e-5)

  def test_get_r2_invalid_design(self):
    t = 10
    n_geos = 4
    data_pre = jnp.zeros((t, n_geos))
    data_val = jnp.zeros((t, n_geos))

    # No treated geos in these designs.
    mask_zeros = jnp.zeros(n_geos)
    # No control geos in these designs.
    mask_ones = jnp.ones(n_geos)

    treatment_masks = jnp.stack([mask_zeros, mask_ones])

    r2 = tbr.get_r2(data_pre, data_val, treatment_masks, jnp.array([1.0]))

    self.assertTrue(jnp.isnan(r2[0, 0]))
    self.assertTrue(jnp.isnan(r2[1, 0]))

  def test_get_mde_identical_geos_simplified_design_aware_placebo(self):
    t_pre = 10
    t_val = 5
    n_geos = 3
    n_treated = 1

    # Create identical data for all geos.
    # Create a time series like 0, 1, 2, ...
    time_series = jnp.arange(t_pre + t_val, dtype=jnp.float32)
    # Replicate for all geos: (T, N).
    data = jnp.tile(time_series[:, None], (1, n_geos))

    data_pre = data[:t_pre, :]
    data_val = data[t_pre:, :]

    masks = jnp.zeros((1, n_geos))
    masks = masks.at[0, :n_treated].set(1.0)

    results = tbr.get_mde(
        data_pre=data_pre,
        data_val=data_val,
        treatment_masks=masks,
        z_score_sum=1.96,
    )

    # MDE should be 0 because all effects are exactly 0 (SE=0).
    np.testing.assert_allclose(results.mde_abs, 0.0, rtol=5e-5, atol=5e-5)
    np.testing.assert_allclose(results.mde_pct, 0.0, rtol=5e-5, atol=5e-5)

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
  def test_get_mde_simplified_design_aware_placebo(self, test_type):
    t_pre = 10
    t_val = 5
    n_geos = 10
    n_treated = 4
    n_designs = 3

    key = jax.random.PRNGKey(42)
    # Generate random data.
    data_pre = jax.random.normal(key, (t_pre, n_geos))
    data_val = jax.random.normal(key, (t_val, n_geos))

    # Create distinct masks.
    masks = jnp.zeros((n_designs, n_geos))
    for i in range(n_designs):
      # Treat units i to i+n_treated.
      start = i
      end = start + n_treated
      masks = masks.at[i, start:end].set(1.0)

    z_score_sum = 1.96

    results = tbr.get_mde(
        data_pre=data_pre,
        data_val=data_val,
        treatment_masks=masks,
        z_score_sum=z_score_sum,
        test_type=test_type,
    )

    # Squeeze the results to remove the extra dimension since there is only 1
    # treatment cell.
    results.mde_abs = results.mde_abs.squeeze()
    results.mde_pct = results.mde_pct.squeeze()
    results.p_value = results.p_value.squeeze()
    results.observed_conversions = results.observed_conversions.squeeze()
    results.counterfactual_conversions = (
        results.counterfactual_conversions.squeeze()
    )

    self.assertEqual(results.mde_abs.shape, (n_designs,))
    self.assertEqual(results.mde_pct.shape, (n_designs,))
    self.assertEqual(results.p_value.shape, (n_designs,))
    self.assertEqual(
        results.observed_conversions.shape, (n_designs, t_pre + t_val)
    )
    self.assertEqual(
        results.counterfactual_conversions.shape, (n_designs, t_pre + t_val)
    )

    # mde_abs should be constant across designs because SE is derived from the
    # set check that values are close.
    first_mde = results.mde_abs[0]
    np.testing.assert_allclose(results.mde_abs, first_mde, atol=1e-6)

    # Calculate effects manually to verify results.
    effects = []
    baselines = []
    for i in range(n_designs):
      mask = masks[i]
      y_pre = tbr._compute_group_mean(data_pre, mask, 1.0)
      x_pre = tbr._compute_group_mean(data_pre, mask, 0.0)
      alpha, beta = tbr._fit_linear_regression(x_pre, y_pre)
      y_val = tbr._compute_group_mean(data_val, mask, 1.0)
      x_val = tbr._compute_group_mean(data_val, mask, 0.0)
      y_pred = alpha + beta * x_val
      real_effect = jnp.mean(y_val - y_pred)
      effects.append(real_effect)
      baselines.append(jnp.mean(y_val))

    effects = jnp.array(effects)
    baselines = jnp.array(baselines)

    # 1. Verify MDE Abs.
    expected_se = jnp.std(effects)
    expected_mde_abs = expected_se * z_score_sum
    np.testing.assert_allclose(
        results.mde_abs[0], expected_mde_abs, rtol=5e-5, atol=5e-5
    )

    # 2. Verify MDE Pct.
    expected_mde_pct = expected_mde_abs / baselines
    np.testing.assert_allclose(
        results.mde_pct, expected_mde_pct, rtol=5e-5, atol=5e-5
    )

    # 3. Verify P-values.
    # z_scores = effects / se.
    z_scores = effects / expected_se
    if test_type == api.TestType.TWO_SIDED:
      # p = 2 * (1 - cdf(|z|)).
      expected_p_values = 2.0 * (1.0 - stats.norm.cdf(jnp.abs(z_scores)))
    else:
      # p = 1 - cdf(z).
      expected_p_values = 1.0 - stats.norm.cdf(z_scores)

    np.testing.assert_allclose(
        results.p_value, expected_p_values, rtol=5e-5, atol=5e-5
    )

  def test_get_mde_single_design_simplified_design_aware_placebo(self):
    t_pre = 10
    t_val = 5
    n_geos = 5
    n_treated = 2
    n_designs = 1

    key = jax.random.PRNGKey(123)
    data_pre = jax.random.normal(key, (t_pre, n_geos))
    data_val = jax.random.normal(key, (t_val, n_geos)) + 10.0

    masks = jnp.zeros((n_designs, n_geos))
    masks = masks.at[0, :n_treated].set(1.0)

    results = tbr.get_mde(
        data_pre=data_pre,
        data_val=data_val,
        treatment_masks=masks,
        z_score_sum=1.96,
    )

    # With only 1 design, std(effects) is 0.
    np.testing.assert_allclose(results.mde_abs, 0.0, atol=1e-6)
    np.testing.assert_allclose(results.mde_pct, 0.0, atol=1e-6)
    # When SE is 0, p-value should default to 1.0.
    np.testing.assert_allclose(results.p_value, 1.0, atol=1e-6)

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
  def test_get_mde_multicell_simplified_design_aware_placebo(self, test_type):
    t_pre = 10
    t_val = 5
    n_geos = 12
    n_designs = 3
    cell_ids = jnp.array([1.0, 2.0])
    k_cells = len(cell_ids)

    key = jax.random.PRNGKey(42)
    # Generate random data.
    data_pre = jax.random.normal(key, (t_pre, n_geos)) + 10.0
    data_val = jax.random.normal(key, (t_val, n_geos)) + 10.0

    # Create distinct masks.
    masks = jnp.zeros((n_designs, n_geos))
    for i in range(n_designs):
      masks = masks.at[i, (i) % n_geos].set(1.0)
      masks = masks.at[i, (i + 1) % n_geos].set(1.0)
      masks = masks.at[i, (i + 2) % n_geos].set(2.0)
      masks = masks.at[i, (i + 3) % n_geos].set(2.0)

    z_score_sum = 1.96

    results = tbr.get_mde(
        data_pre=data_pre,
        data_val=data_val,
        treatment_masks=masks,
        z_score_sum=z_score_sum,
        test_type=test_type,
        cell_ids=cell_ids,
    )

    self.assertEqual(results.mde_abs.shape, (n_designs, k_cells))
    self.assertEqual(results.mde_pct.shape, (n_designs, k_cells))
    self.assertEqual(results.p_value.shape, (n_designs, k_cells))
    self.assertEqual(
        results.observed_conversions.shape, (n_designs, k_cells, t_pre + t_val)
    )
    self.assertEqual(
        results.counterfactual_conversions.shape,
        (n_designs, k_cells, t_pre + t_val),
    )

    # Verify that MDE abs is constant across designs within each cell (but can
    # differ between cells).
    for c in range(k_cells):
      first_mde = results.mde_abs[0, c]
      np.testing.assert_allclose(results.mde_abs[:, c], first_mde, atol=1e-6)

    # Verify that standard calculation matches.
    for c in range(k_cells):
      cell_id = cell_ids[c]
      effects = []
      baselines = []
      for i in range(n_designs):
        mask = masks[i]
        y_pre = tbr._compute_group_mean(data_pre, mask, cell_id)  # pyrefly: ignore[bad-argument-type]
        x_pre = tbr._compute_group_mean(data_pre, mask, 0.0)
        alpha, beta = tbr._fit_linear_regression(x_pre, y_pre)
        y_val = tbr._compute_group_mean(data_val, mask, cell_id)  # pyrefly: ignore[bad-argument-type]
        x_val = tbr._compute_group_mean(data_val, mask, 0.0)
        y_pred = alpha + beta * x_val
        real_effect = jnp.mean(y_val - y_pred)
        effects.append(real_effect)
        baselines.append(jnp.mean(y_val))

      effects = jnp.array(effects)
      baselines = jnp.array(baselines)

      expected_se = jnp.std(effects)
      expected_mde_abs = expected_se * z_score_sum
      np.testing.assert_allclose(
          results.mde_abs[:, c], expected_mde_abs, rtol=5e-5, atol=5e-5
      )

      expected_mde_pct = expected_mde_abs / baselines
      np.testing.assert_allclose(
          results.mde_pct[:, c], expected_mde_pct, rtol=5e-5, atol=5e-5
      )

      z_scores = effects / expected_se
      if test_type == api.TestType.TWO_SIDED:
        expected_p_values = 2.0 * (1.0 - stats.norm.cdf(jnp.abs(z_scores)))
      else:
        expected_p_values = 1.0 - stats.norm.cdf(z_scores)
      np.testing.assert_allclose(
          results.p_value[:, c], expected_p_values, rtol=5e-5, atol=5e-5
      )

  def test_get_mde_multicell_identical_geos_simplified_design_aware_placebo(
      self,
  ):
    t_pre = 10
    t_val = 5
    n_geos = 6
    cell_ids = jnp.array([1.0, 2.0])

    # Create identical data for all geos.
    time_series = jnp.arange(t_pre + t_val, dtype=jnp.float32)
    data = jnp.tile(time_series[:, None], (1, n_geos))

    data_pre = data[:t_pre, :]
    data_val = data[t_pre:, :]

    masks = jnp.array([[1.0, 1.0, 2.0, 2.0, 0.0, 0.0]])

    results = tbr.get_mde(
        data_pre=data_pre,
        data_val=data_val,
        treatment_masks=masks,
        z_score_sum=1.96,
        cell_ids=cell_ids,
    )

    # MDE should be 0 because all effects are exactly 0 (SE=0).
    np.testing.assert_allclose(results.mde_abs, 0.0, rtol=5e-5, atol=5e-5)
    np.testing.assert_allclose(results.mde_pct, 0.0, rtol=5e-5, atol=5e-5)

  def test_generate_analysis_holdback(self):
    # Setup 6 geos: 2 treatment, 4 control
    treatment_geos = {'cell_1': {'G0', 'G1'}}
    geos = sorted(['G0', 'G1', 'G2', 'G3', 'G4', 'G5'])

    # Setup data: 10 days pre, 5 days test
    dates = pd.date_range('2024-01-01', periods=15)
    data_list = []
    for date in dates:
      for geo in geos:
        val = 100.0
        spend = 10.0
        if (
            date >= pd.Timestamp('2024-01-11')
            and geo in treatment_geos['cell_1']
        ):
          val += 10.0  # 10% lift
          spend = 20.0
        data_list.append({
            'date': date,
            'location': geo,
            'conversions': val,
            'spend': spend,
        })

    conversions_data = pd.DataFrame(data_list)

    treatment_mask = jnp.array([1, 1, 0, 0, 0, 0])  # G0, G1 are first
    # Generate some dummy placebo masks (simulating random designs)
    # They should have 0s for G0, G1 (original treatment)
    # and some 1s for others
    placebo_masks = jnp.array([
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0, 1],
        [0, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
    ])

    pivoted_conversions = (
        conversions_data.pivot_table(
            index='date',
            columns='location',
            values='conversions',
            aggfunc='sum',
        )
        .sort_index()
        .reindex(sorted(geos), axis=1)
    )
    pretest_conversions = jnp.array(
        pivoted_conversions[
            pivoted_conversions.index < pd.Timestamp('2024-01-11')
        ].values
    )
    test_conversions = jnp.array(
        pivoted_conversions[
            (pivoted_conversions.index >= pd.Timestamp('2024-01-11'))
            & (pivoted_conversions.index <= pd.Timestamp('2024-01-15'))
        ].values
    )

    pivoted_spend = (
        conversions_data.pivot_table(
            index='date', columns='location', values='spend', aggfunc='sum'
        )
        .sort_index()
        .reindex(sorted(geos), axis=1)
    )
    pretest_spend = jnp.array(
        pivoted_spend[pivoted_spend.index < pd.Timestamp('2024-01-11')].values
    )
    test_spend = jnp.array(
        pivoted_spend[
            (pivoted_spend.index >= pd.Timestamp('2024-01-11'))
            & (pivoted_spend.index <= pd.Timestamp('2024-01-15'))
        ].values
    )

    pretest_train_conversions = pretest_conversions[:-5]
    pretest_val_conversions = pretest_conversions[-5:]

    tbr_result = tbr.analyze(
        pretest_train_conversions=pretest_train_conversions,
        pretest_val_conversions=pretest_val_conversions,
        test_conversions=test_conversions,
        treatment_mask=treatment_mask,
        placebo_masks=placebo_masks,
        alpha=0.1,
        experiment_type=api.ExperimentType.HOLDBACK,
        treatment_cell_id=1.0,
        pretest_spend=pretest_spend,
        test_spend=test_spend,
    )

    metrics = api.AnalysisMetrics(
        lift=tbr_result.lift,
        percent_lift=tbr_result.percent_lift,
        cumulative_lift=pd.DataFrame(
            data=tbr_result.cumulative_lift_with_cis,
            index=pd.date_range('2024-01-11', periods=5),
            columns=['lift', 'lower_bound', 'upper_bound'],
        ),
        counterfactual_conversions=pd.DataFrame(
            data=tbr_result.counterfactual_conversions_with_cis,
            index=pd.date_range('2024-01-01', periods=15),
            columns=[
                'observed',
                'counterfactual',
                'lower_bound',
                'upper_bound',
            ],
        ),
        pointwise_difference=pd.DataFrame(
            data=tbr_result.pointwise_difference_with_cis,
            index=pd.date_range('2024-01-01', periods=15),
            columns=['difference', 'lower_bound', 'upper_bound'],
        ),
        icpd=tbr_result.icpd,
        cumulative_icpd=pd.DataFrame(
            data=tbr_result.cumulative_icpd_with_cis,
            index=pd.date_range('2024-01-11', periods=5),
            columns=['icpd', 'lower_bound', 'upper_bound'],
        ),
    )

    self.assertIsInstance(metrics, api.AnalysisMetrics)
    self.assertLen(metrics.counterfactual_conversions, 15)
    self.assertIsNotNone(tbr_result.counterfactual_spend)
    assert tbr_result.counterfactual_spend is not None
    self.assertEqual(tbr_result.counterfactual_spend.shape, (5,))
    self.assertIn('observed', metrics.counterfactual_conversions.columns)
    self.assertLen(metrics.pointwise_difference, 15)
    self.assertIn('difference', metrics.pointwise_difference.columns)
    # 2 treatment geos * 10 lift/day * 5 days = 100 total lift
    self.assertAlmostEqual(metrics.lift.point_estimate, 100.0, delta=1.0)
    # Total conversions in treatment: 2 * (110 * 5) = 1100
    # Percent lift: 100 / 1100 = ~0.0909
    self.assertAlmostEqual(
        metrics.percent_lift.point_estimate, 100.0 / 1100.0, delta=0.01
    )
    # Since we added a clear lift, p-value should be small
    self.assertLess(metrics.lift.p_value, 0.5)

    self.assertLen(metrics.cumulative_lift, 5)
    self.assertIn('lift', metrics.cumulative_lift.columns)

    # Total lift per day = 2 geos * 10 = 20
    # Total incremental spend per day = 2 geos * (20 - 10) = 20
    # ICPD = 20 / 20 = 1.0
    assert metrics.icpd is not None
    self.assertAlmostEqual(metrics.icpd.point_estimate, 1.0, delta=0.01)
    # p-value should be the same as lift p-value
    self.assertEqual(metrics.icpd.p_value, metrics.lift.p_value)

    assert metrics.cumulative_icpd is not None
    self.assertLen(metrics.cumulative_icpd, 5)
    self.assertIn('icpd', metrics.cumulative_icpd.columns)
    self.assertIn('lower_bound', metrics.cumulative_icpd.columns)
    self.assertIn('upper_bound', metrics.cumulative_icpd.columns)

  def test_generate_analysis_go_dark(self):
    # Setup 6 geos: 2 treatment, 4 control
    treatment_geos = {'cell_1': {'G0', 'G1'}}
    geos = sorted(['G0', 'G1', 'G2', 'G3', 'G4', 'G5'])

    # Setup data: 10 days pre, 5 days test
    # In GO_DARK, we expect conversions and spend to DROP.
    dates = pd.date_range('2024-01-01', periods=15)
    data_list = []
    for date in dates:
      for geo in geos:
        val = 100.0
        spend = 10.0
        if (
            date >= pd.Timestamp('2024-01-11')
            and geo in treatment_geos['cell_1']
        ):
          val -= 10.0  # 10% drop
          spend = 0.0  # Stop spending
        data_list.append({
            'date': date,
            'location': geo,
            'conversions': val,
            'spend': spend,
        })

    conversions_data = pd.DataFrame(data_list)

    treatment_mask = jnp.array([1, 1, 0, 0, 0, 0])
    placebo_masks = jnp.array([
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 0, 1],
        [0, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
    ])

    pivoted_conversions = (
        conversions_data.pivot_table(
            index='date',
            columns='location',
            values='conversions',
            aggfunc='sum',
        )
        .sort_index()
        .reindex(sorted(geos), axis=1)
    )
    pretest_conversions = jnp.array(
        pivoted_conversions[
            pivoted_conversions.index < pd.Timestamp('2024-01-11')
        ].values
    )
    test_conversions = jnp.array(
        pivoted_conversions[
            (pivoted_conversions.index >= pd.Timestamp('2024-01-11'))
            & (pivoted_conversions.index <= pd.Timestamp('2024-01-15'))
        ].values
    )

    pivoted_spend = (
        conversions_data.pivot_table(
            index='date', columns='location', values='spend', aggfunc='sum'
        )
        .sort_index()
        .reindex(sorted(geos), axis=1)
    )
    pretest_spend = jnp.array(
        pivoted_spend[pivoted_spend.index < pd.Timestamp('2024-01-11')].values
    )
    test_spend = jnp.array(
        pivoted_spend[
            (pivoted_spend.index >= pd.Timestamp('2024-01-11'))
            & (pivoted_spend.index <= pd.Timestamp('2024-01-15'))
        ].values
    )

    pretest_train_conversions = pretest_conversions[:-5]
    pretest_val_conversions = pretest_conversions[-5:]

    tbr_result = tbr.analyze(
        pretest_train_conversions=pretest_train_conversions,
        pretest_val_conversions=pretest_val_conversions,
        test_conversions=test_conversions,
        treatment_mask=treatment_mask,
        placebo_masks=placebo_masks,
        alpha=0.1,
        experiment_type=api.ExperimentType.GO_DARK,
        treatment_cell_id=1.0,
        pretest_spend=pretest_spend,
        test_spend=test_spend,
    )

    metrics = api.AnalysisMetrics(
        lift=tbr_result.lift,
        percent_lift=tbr_result.percent_lift,
        cumulative_lift=pd.DataFrame(
            data=tbr_result.cumulative_lift_with_cis,
            index=pd.date_range('2024-01-11', periods=5),
            columns=['lift', 'lower_bound', 'upper_bound'],
        ),
        counterfactual_conversions=pd.DataFrame(
            data=tbr_result.counterfactual_conversions_with_cis,
            index=pd.date_range('2024-01-01', periods=15),
            columns=[
                'observed',
                'counterfactual',
                'lower_bound',
                'upper_bound',
            ],
        ),
        pointwise_difference=pd.DataFrame(
            data=tbr_result.pointwise_difference_with_cis,
            index=pd.date_range('2024-01-01', periods=15),
            columns=['difference', 'lower_bound', 'upper_bound'],
        ),
        icpd=tbr_result.icpd,
        cumulative_icpd=pd.DataFrame(
            data=tbr_result.cumulative_icpd_with_cis,
            index=pd.date_range('2024-01-11', periods=5),
            columns=['icpd', 'lower_bound', 'upper_bound'],
        ),
    )

    self.assertIsInstance(metrics, api.AnalysisMetrics)
    self.assertLen(metrics.counterfactual_conversions, 15)
    self.assertIn('observed', metrics.counterfactual_conversions.columns)
    self.assertLen(metrics.pointwise_difference, 15)
    self.assertIn('difference', metrics.pointwise_difference.columns)
    # Lift should be POSITIVE because we negated the negative drop.
    # 2 treatment geos * 10 drop/day * 5 days = 100 total absolute drop.
    # Negating it gives 100.0 lift.
    self.assertAlmostEqual(metrics.lift.point_estimate, 100.0, delta=1.0)

    # Incremental spend: stop spending 10.0 per day for 2 geos for
    # 5 days = 100.0.
    # Negating -100.0 gives 100.0.
    # ICPD = 100.0 / 100.0 = 1.0.
    assert metrics.icpd is not None
    self.assertAlmostEqual(metrics.icpd.point_estimate, 1.0, delta=0.01)

  def test_generate_analysis_with_treatment_cell_id(self):
    # Setup 6 geos: 1 treatment in cell 1, 1 treatment in cell 2, 4 control
    treatment_geos = {'cell_1': {'G0'}, 'cell_2': {'G1'}}
    geos = sorted(['G0', 'G1', 'G2', 'G3', 'G4', 'G5'])

    # Setup data: 10 days pre, 5 days test. G1 (cell 2) gets lift.
    dates = pd.date_range('2024-01-01', periods=15)
    data_list = []
    for date in dates:
      for geo in geos:
        val = 100.0
        spend = 10.0
        if (
            date >= pd.Timestamp('2024-01-11')
            and geo in treatment_geos['cell_2']
        ):
          val += 10.0  # 10% lift
          spend = 20.0
        elif (
            date >= pd.Timestamp('2024-01-11')
            and geo in treatment_geos['cell_1']
        ):
          val += 5.0  # some lift in cell 1, ignored by cell 2 analysis
          spend = 15.0
        data_list.append({
            'date': date,
            'location': geo,
            'conversions': val,
            'spend': spend,
        })

    conversions_data = pd.DataFrame(data_list)

    # Use 1.0 for cell 1, 2.0 for cell 2, 0.0 for control
    treatment_mask = jnp.array([1, 2, 0, 0, 0, 0])
    placebo_masks = jnp.array([
        [0, 0, 1, 2, 0, 0],
        [0, 0, 0, 0, 1, 2],
        [0, 0, 1, 0, 2, 0],
        [0, 0, 0, 1, 0, 2],
        [0, 0, 1, 0, 0, 2],
        [0, 0, 0, 1, 2, 0],
        [0, 0, 1, 2, 0, 0],
        [0, 0, 0, 0, 1, 2],
        [0, 0, 1, 0, 2, 0],
        [0, 0, 0, 1, 0, 2],
    ])

    pivoted_conversions = (
        conversions_data.pivot_table(
            index='date',
            columns='location',
            values='conversions',
            aggfunc='sum',
        )
        .sort_index()
        .reindex(sorted(geos), axis=1)
    )
    pretest_conversions = jnp.array(
        pivoted_conversions[
            pivoted_conversions.index < pd.Timestamp('2024-01-11')
        ].values
    )
    test_conversions = jnp.array(
        pivoted_conversions[
            (pivoted_conversions.index >= pd.Timestamp('2024-01-11'))
            & (pivoted_conversions.index <= pd.Timestamp('2024-01-15'))
        ].values
    )

    pivoted_spend = (
        conversions_data.pivot_table(
            index='date', columns='location', values='spend', aggfunc='sum'
        )
        .sort_index()
        .reindex(sorted(geos), axis=1)
    )
    pretest_spend = jnp.array(
        pivoted_spend[pivoted_spend.index < pd.Timestamp('2024-01-11')].values
    )
    test_spend = jnp.array(
        pivoted_spend[
            (pivoted_spend.index >= pd.Timestamp('2024-01-11'))
            & (pivoted_spend.index <= pd.Timestamp('2024-01-15'))
        ].values
    )

    pretest_train_conversions = pretest_conversions[:-5]
    pretest_val_conversions = pretest_conversions[-5:]

    tbr_result = tbr.analyze(
        pretest_train_conversions=pretest_train_conversions,
        pretest_val_conversions=pretest_val_conversions,
        test_conversions=test_conversions,
        treatment_mask=treatment_mask,
        placebo_masks=placebo_masks,
        alpha=0.1,
        experiment_type=api.ExperimentType.HOLDBACK,
        treatment_cell_id=2.0,
        pretest_spend=pretest_spend,
        test_spend=test_spend,
    )

    # G1 is only 1 treated geo for cell 2:
    # 1 geo * 10 lift/day * 5 days = 50.0 total lift
    self.assertAlmostEqual(tbr_result.lift.point_estimate, 50.0, delta=1.0)
    self.assertLess(tbr_result.lift.p_value, 0.5)
    self.assertIsNotNone(tbr_result.icpd)
    icpd = tbr_result.icpd
    assert icpd is not None
    self.assertAlmostEqual(icpd.point_estimate, 1.0, delta=0.01)

  def test_tbr_methodology_delegation(self):
    methodology = registry.get_methodology(api.Methodology.TBR)
    self.assertIsInstance(methodology, tbr.TbrMethodology)

    data_pre = jnp.array([
        [10.0, 20.0, 10.0, 20.0],
        [20.0, 40.0, 20.0, 40.0],
        [30.0, 60.0, 30.0, 60.0],
        [40.0, 80.0, 40.0, 80.0],
    ])
    data_val = jnp.array([
        [60.0, 100.0, 50.0, 100.0],
        [70.0, 120.0, 60.0, 120.0],
    ])
    spend_pre = jnp.array([
        [6.0, 10.0, 10.0, 10.0],
        [12.0, 20.0, 20.0, 20.0],
        [18.0, 30.0, 30.0, 30.0],
        [24.0, 40.0, 40.0, 40.0],
    ])
    candidates = jnp.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    design_config = api.DesignConfig(
        experiment_duration=pd.Timedelta(days=2).to_pytimedelta(),
        slope_tolerance=0.2,
    )

    compat = methodology.check_candidate_compatibility(
        candidates=candidates,
        conversion_data=data_pre,
        spend_data=spend_pre,
        design_config=design_config,
        cell_id=1.0,
    )
    expected_compat = tbr.check_slope_similarity(
        candidates=candidates,
        conversion_data=data_pre,
        spend_data=spend_pre,
        tolerance=design_config.slope_tolerance,
        cell_id=1.0,
    )
    self.assertEqual(compat.shape, (2,))
    np.testing.assert_array_equal(compat, jnp.array([True, False]))
    np.testing.assert_array_equal(compat, expected_compat)

    cell_ids = jnp.array([1.0])
    r2_res = methodology.get_r2(data_pre, data_val, candidates, cell_ids)
    expected_r2 = tbr.get_r2(data_pre, data_val, candidates, cell_ids)
    self.assertEqual(r2_res.shape, (2, 1))
    np.testing.assert_allclose(
        r2_res,
        jnp.array([[-3.0], [0.75]]),
        rtol=5e-5,
        atol=5e-5,
    )
    np.testing.assert_allclose(r2_res, expected_r2, rtol=5e-5, atol=5e-5)

    mde_res = methodology.get_mde(
        data_pre, data_val, candidates, z_score_sum=1.96, cell_ids=cell_ids
    )
    expected_mde = tbr.get_mde(
        data_pre, data_val, candidates, z_score_sum=1.96, cell_ids=cell_ids
    )
    self.assertEqual(mde_res.mde_abs.shape, (2, 1))
    self.assertEqual(mde_res.mde_pct.shape, (2, 1))
    self.assertEqual(mde_res.p_value.shape, (2, 1))
    self.assertEqual(mde_res.observed_conversions.shape, (2, 1, 6))
    self.assertEqual(mde_res.counterfactual_conversions.shape, (2, 1, 6))
    np.testing.assert_allclose(
        mde_res.mde_abs, jnp.array([[14.7], [14.7]]), rtol=5e-5, atol=5e-5
    )
    np.testing.assert_allclose(
        mde_res.mde_abs, expected_mde.mde_abs, rtol=5e-5, atol=5e-5
    )
    np.testing.assert_allclose(
        mde_res.mde_pct, expected_mde.mde_pct, rtol=5e-5, atol=5e-5
    )
    np.testing.assert_allclose(
        mde_res.p_value, expected_mde.p_value, rtol=5e-5, atol=5e-5
    )
    np.testing.assert_allclose(
        mde_res.observed_conversions,
        expected_mde.observed_conversions,
        rtol=5e-5,
        atol=5e-5,
    )
    np.testing.assert_allclose(
        mde_res.counterfactual_conversions,
        expected_mde.counterfactual_conversions,
        rtol=5e-5,
        atol=5e-5,
    )

    placebo_masks = jnp.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    analysis_res = methodology.analyze(
        pretest_train_conversions=data_pre[:2],
        pretest_val_conversions=data_pre[2:],
        test_conversions=data_val,
        treatment_mask=candidates[0],
        placebo_masks=placebo_masks,
        alpha=0.1,
        experiment_type=api.ExperimentType.HOLDBACK,
    )
    expected_analysis = tbr.analyze(
        pretest_train_conversions=data_pre[:2],
        pretest_val_conversions=data_pre[2:],
        test_conversions=data_val,
        treatment_mask=candidates[0],
        placebo_masks=placebo_masks,
        alpha=0.1,
        experiment_type=api.ExperimentType.HOLDBACK,
    )
    self.assertEqual(analysis_res.cumulative_lift_with_cis.shape, (2, 3))
    self.assertAlmostEqual(analysis_res.lift.point_estimate, 20.0, places=4)
    self.assertEqual(analysis_res.lift, expected_analysis.lift)
    self.assertEqual(analysis_res.percent_lift, expected_analysis.percent_lift)
    np.testing.assert_allclose(
        analysis_res.cumulative_lift_with_cis,
        expected_analysis.cumulative_lift_with_cis,
        rtol=5e-5,
        atol=5e-5,
    )

  def test_tbr_methodology_analyze_use_absolute_placebo_statistics(self):
    """Verifies TbrMethodology.analyze forwards absolute-placebo flag."""
    methodology = registry.get_methodology(api.Methodology.TBR)
    data_pre = jnp.array([
        [10.0, 20.0, 31.0, 40.0],
        [12.0, 21.0, 35.0, 43.0],
        [11.0, 24.0, 30.0, 41.0],
        [14.0, 22.0, 36.0, 45.0],
        [13.0, 25.0, 33.0, 42.0],
    ])
    data_val = jnp.array([
        [20.0, 23.0, 32.0, 41.0],
        [24.0, 22.0, 35.0, 44.0],
    ])
    treatment_mask = jnp.array([1.0, 0.0, 0.0, 0.0])
    placebo_masks = jnp.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])

    actual = methodology.analyze(
        pretest_train_conversions=data_pre[:3],
        pretest_val_conversions=data_pre[3:],
        test_conversions=data_val,
        treatment_mask=treatment_mask,
        placebo_masks=placebo_masks,
        alpha=0.1,
        experiment_type=api.ExperimentType.HOLDBACK,
        use_absolute_placebo_statistics=True,
    )
    expected = tbr.analyze(
        pretest_train_conversions=data_pre[:3],
        pretest_val_conversions=data_pre[3:],
        test_conversions=data_val,
        treatment_mask=treatment_mask,
        placebo_masks=placebo_masks,
        alpha=0.1,
        experiment_type=api.ExperimentType.HOLDBACK,
        use_absolute_placebo_statistics=True,
    )
    default_res = methodology.analyze(
        pretest_train_conversions=data_pre[:3],
        pretest_val_conversions=data_pre[3:],
        test_conversions=data_val,
        treatment_mask=treatment_mask,
        placebo_masks=placebo_masks,
        alpha=0.1,
        experiment_type=api.ExperimentType.HOLDBACK,
    )

    self.assertEqual(actual.lift, expected.lift)
    self.assertEqual(actual.percent_lift, expected.percent_lift)
    self.assertEqual(actual.lift.lower_bound, -np.inf)
    self.assertEqual(actual.lift.upper_bound, np.inf)
    self.assertNotEqual(actual.lift, default_res.lift)
    np.testing.assert_allclose(
        actual.cumulative_lift_with_cis,
        expected.cumulative_lift_with_cis,
        rtol=5e-5,
        atol=5e-5,
    )

  def test_fit_and_predict_single(self):
    # 3 training time points, 2 evaluation time points, 4 geos.
    data_train = jnp.array([
        [10.0, 20.0, 12.0, 22.0],
        [20.0, 30.0, 18.0, 34.0],
        [30.0, 40.0, 32.0, 42.0],
    ])
    data_eval = jnp.array([
        [40.0, 50.0, 38.0, 54.0],
        [50.0, 60.0, 52.0, 62.0],
    ])
    treatment_group_mask = jnp.array([1.0, 0.0, 1.0, 0.0])
    control_group_mask = jnp.array([0.0, 1.0, 0.0, 1.0])

    methodology = registry.get_methodology(api.Methodology.TBR)

    y_train, y_pred_train, y_eval, y_pred_eval = (
        methodology._fit_and_predict_single(
            data_train, data_eval, treatment_group_mask, control_group_mask
        )
    )

    expected_y_train = np.array([11.0, 19.0, 31.0])
    expected_x_train = np.array([21.0, 32.0, 41.0])
    expected_y_eval = np.array([39.0, 51.0])
    expected_x_eval = np.array([52.0, 61.0])
    # Independent oracle: ordinary least squares fit of the group means
    # (closed form: beta = 298 / 301, alpha = -3217 / 301).
    beta, alpha = np.polyfit(expected_x_train, expected_y_train, 1)

    self.assertEqual(y_train.shape, (3,))
    self.assertEqual(y_pred_train.shape, (3,))
    self.assertEqual(y_eval.shape, (2,))
    self.assertEqual(y_pred_eval.shape, (2,))
    np.testing.assert_allclose(
        y_train, expected_y_train, rtol=5e-5, atol=5e-5
    )
    np.testing.assert_allclose(
        y_pred_train, alpha + beta * expected_x_train, rtol=5e-5, atol=5e-5
    )
    np.testing.assert_allclose(y_eval, expected_y_eval, rtol=5e-5, atol=5e-5)
    np.testing.assert_allclose(
        y_pred_eval, alpha + beta * expected_x_eval, rtol=5e-5, atol=5e-5
    )

if __name__ == '__main__':
  absltest.main()
