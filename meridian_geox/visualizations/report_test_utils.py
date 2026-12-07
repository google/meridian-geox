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

"""Synthetic GeoX objects for reporting tests.

These helpers build small but realistic `DesignSet` and `AnalysisResult`
objects without running the (slow) design and analysis pipelines.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
from typing import cast

from meridian_geox import api
import numpy as np
import pandas as pd

TEST_DAYS = 30
PRETEST_START = pd.Timestamp('2020-01-01')
PRETEST_DAYS = 90
DMA_CODES = (
    '501', '803', '602', '807', '623', '504', '511', '506', '618', '539',
    '524', '753',
)


def locations(n_geos: int) -> list[str]:
  """Returns geo locations: Google Ads DMA criteria IDs."""
  if not 0 < n_geos <= len(DMA_CODES):
    raise ValueError(f'n_geos must be in [1, {len(DMA_CODES)}], got {n_geos}.')
  return [str(200000 + int(code)) for code in DMA_CODES[:n_geos]]


def make_data(
    geos: Sequence[str],
) -> pd.DataFrame:
  """Returns daily geo data: one row per geo and date."""
  dates = pd.date_range(PRETEST_START, periods=PRETEST_DAYS)
  rows = []
  for geo in geos:
    rows += [{api.DATE: date, api.LOCATION: geo} for date in dates]
  return pd.DataFrame(rows)


def make_design(
    geos: Sequence[str],
    treatment: Mapping[str, Sequence[str]],
    experiment_types: dict[str, api.ExperimentType] | None = None,
    mde: float = 0.02,
    budget: float = 10_000.0,
    data: pd.DataFrame | None = None,
    target_budget: float | None = 12_000.0,
) -> api.Design:
  """Returns a design with the given treatment geos per cell."""
  if experiment_types is None:
    experiment_types = {cell: api.ExperimentType.HOLDBACK for cell in treatment}
  in_treatment = set()
  for gs in treatment.values():
    in_treatment.update(gs)
  control = {g for g in geos if g not in in_treatment}
  config = api.DesignConfig(
      experiment_duration=datetime.timedelta(days=TEST_DAYS),
      experiment_types=dict(experiment_types),
      cell_count=len(treatment),
      cost_per_incremental_conversion={
          cell: 1.0
          for cell, et in experiment_types.items()
          if et == api.ExperimentType.HOLDBACK
      },
  )
  budgets = {}
  for cell in treatment:
    if (
        target_budget is not None
        and experiment_types[cell] == api.ExperimentType.HOLDBACK
    ):
      budgets[cell] = api.Budget(budget=target_budget)
  constraints = api.Constraints(budget_constraint=budgets)
  designs = {}
  for i, (cell, cell_geos) in enumerate(treatment.items()):
    sign = -1.0 if experiment_types[cell] == api.ExperimentType.GO_DARK else 1.0
    designs[cell] = api.PerCellDesign(
        treatment_geos=set(cell_geos),
        minimum_detectable_effect=mde * (1 + 0.1 * i),
        design_implied_cpic=1.0,
        p_value=0.5,
        budget=sign * budget,
    )
  return api.Design(
      designs=designs,
      control_geos=control,
      excluded_geos=set(),
      design_config=config,
      constraints=constraints,
      data=data,
  )


def make_design_set(
    n_candidates: int = 4,
    n_geos: int = 12,
    cells: int = 1,
    target_budget: float | None = 12_000.0,
    types: Sequence[api.ExperimentType] | None = None,
    budgets: Mapping[str, float] | None = None,
    cpics: Mapping[str, float] | None = None,
) -> api.DesignSet:
  """Returns a design set with candidates of increasing MDE and budget.

  Args:
    n_candidates: Number of candidates.
    n_geos: Number of geos.
    cells: Number of treatment cells; `types` overrides it.
    target_budget: Budget constraint of each holdback cell, or None.
    types: Experiment type per cell, in order; overrides `cells`.
    budgets: Budget per cell; overrides the default constraints.
    cpics: iCPA per cell; overrides the default iCPAs.

  Returns:
    The design set, with design metrics for every cell.
  """
  experiment_types: dict[str, api.ExperimentType] | None = None
  if types is not None:
    cells = len(types)
    experiment_types = {f'cell_{i}': t for i, t in enumerate(types, 1)}
  if n_geos <= cells * 2:
    raise ValueError(f'n_geos must be > 2 x cells = {cells * 2}, got {n_geos}.')
  geos = locations(n_geos)
  data = make_data(geos)
  designs = {}
  metrics = []
  for k in range(n_candidates):
    shift = k % (n_geos - cells * 2)
    treatment = {
        f'cell_{c}': [geos[(shift + 2 * (c - 1) + j) % n_geos] for j in (0, 1)]
        for c in range(1, cells + 1)
    }
    design_id = f'cand{k:04d}-0000-0000-0000-000000000000'
    mde = 0.015 + 0.005 * k
    budget = 8_000.0 + 2_500.0 * k
    design = make_design(
        geos,
        treatment,
        experiment_types=experiment_types,
        mde=mde,
        budget=budget,
        data=data,
        target_budget=target_budget,
    )
    if budgets is not None:
      design = dataclasses.replace(design, constraints=api.Constraints(
          budget_constraint={
              c: api.Budget(budget=b) for c, b in budgets.items()
          }
      ))
    if cpics is not None:
      design = dataclasses.replace(design, design_config=dataclasses.replace(
          cast(api.DesignConfig, design.design_config),
          cost_per_incremental_conversion=dict(cpics),
      ))
    designs[design_id] = design
    for cell, per_cell in design.designs.items():
      metrics.append({
          'design_id': design_id,
          'cell': cell,
          'mde': per_cell.minimum_detectable_effect,
          'mde_abs': budget,
      })
  return api.DesignSet(designs=designs, design_metrics=pd.DataFrame(metrics))


def first_design(design_set: api.DesignSet) -> tuple[str, api.Design]:
  """Returns the (design ID, design) of the first candidate."""
  return next(iter(design_set.designs.items()))


def with_metric(
    design_set: api.DesignSet, cell: str, column: str, value: float
) -> api.DesignSet:
  """Returns a copy with one design_metrics column set for one cell."""
  metrics = cast(pd.DataFrame, design_set.design_metrics).copy()
  metrics.loc[metrics['cell'] == cell, column] = value
  return dataclasses.replace(design_set, design_metrics=metrics)


def make_analysis_result(
    design: api.Design,
    observed_days: int = TEST_DAYS + 7,
    lift: float = 1_000.0,
    half_width: float = 400.0,
    icpd: float | None = 0.5,
    test_start: pd.Timestamp = PRETEST_START + pd.Timedelta(days=PRETEST_DAYS),
) -> api.AnalysisResult:
  """Returns an analysis result with a constant daily effect."""
  config = api.AnalysisConfig(
      design=design,
      analysis_start_date=test_start,
      analysis_end_date=test_start + pd.Timedelta(days=observed_days - 1),
  )
  pre_dates = pd.date_range(PRETEST_START, periods=PRETEST_DAYS)
  test_dates = pd.date_range(test_start, periods=observed_days)
  all_dates = pre_dates.append(test_dates)
  in_test = np.arange(len(all_dates)) >= PRETEST_DAYS

  def band(center: np.ndarray) -> dict[str, np.ndarray]:
    return {
        'lower_bound': np.where(in_test, center - 15, np.nan),
        'upper_bound': np.where(in_test, center + 15, np.nan),
    }

  results = {}
  for cell in design.designs:
    daily = lift / observed_days
    cumulative = np.cumsum(np.full(observed_days, daily))
    frac = np.arange(1, observed_days + 1) / observed_days
    width = half_width * np.sqrt(frac)
    cumulative_lift = pd.DataFrame({
        'lift': cumulative,
        'lower_bound': cumulative - width,
        'upper_bound': cumulative + width,
    }, index=test_dates)
    observed = 1_000 + 20 * np.sin(np.arange(len(all_dates)) / 4)
    effect = np.concatenate([np.zeros(PRETEST_DAYS), np.full(
        observed_days, daily)])
    counterfactual = observed - effect
    counterfactual_df = pd.DataFrame({
        'observed': observed, 'counterfactual': counterfactual,
        **band(counterfactual),
    }, index=all_dates)
    pointwise = pd.DataFrame(
        {'difference': effect, **band(effect)}, index=all_dates
    )
    lower, upper = lift - half_width, lift + half_width
    p_value = 0.01 if lower > 0 or upper < 0 else 0.4
    icpd_estimate = None
    cumulative_icpd = None
    if icpd is not None:
      spend = lift / icpd
      icpd_estimate = api.Estimate(
          point_estimate=icpd,
          lower_bound=lower / spend,
          upper_bound=upper / spend,
          standard_deviation=half_width / spend / 1.645,
          p_value=p_value,
      )
      cumulative_spend = np.cumsum(np.full(observed_days, spend /
                                           observed_days))
      cumulative_icpd = cumulative_lift.div(cumulative_spend, axis=0).rename(
          columns={'lift': 'icpd'}
      )
    results[cell] = api.AnalysisMetrics(
        lift=api.Estimate(lift, lower, upper, half_width / 1.645, p_value),
        percent_lift=api.Estimate(
            lift / 30_000, lower / 30_000, upper / 30_000, 0.01, p_value
        ),
        cumulative_lift=cumulative_lift,
        counterfactual_conversions=counterfactual_df,
        pointwise_difference=pointwise,
        icpd=icpd_estimate,
        cumulative_icpd=cumulative_icpd,
    )
  return api.AnalysisResult(results=results, analysis_config=config)


# Treatment spend multiplier during the test (holdbacks: 1.5).
_TEST_SPEND_FACTOR = {
    api.ExperimentType.GO_DARK: 0.0, api.ExperimentType.HEAVY_UP: 2.0
}


def make_analysis_data(
    design: api.Design,
    observed_days: int = TEST_DAYS + 7,
    spend_issue_geo: str | None = None,
) -> pd.DataFrame:
  """Returns pretest + test data where treatment spend follows the plan."""
  treatment = set().union(*(d.treatment_geos for d in design.designs.values()))
  geos = sorted(set(design.control_geos) | treatment)
  cells = len(design.designs)
  rng = np.random.default_rng(0)
  rows = []
  for i, geo in enumerate(geos):
    base = 50 + 10 * (len(geos) - i)
    dates = pd.date_range(PRETEST_START, periods=PRETEST_DAYS + observed_days)
    for date in dates:
      row = {
          api.DATE: date,
          api.LOCATION: geo,
          api.CONVERSIONS: float(base + rng.normal(0, 3)),
      }
      for cell in design.designs:
        row[api.SPEND if cells == 1 else f'spend_{cell}'] = float(base * 2)
      rows.append(row)
  data = pd.DataFrame(rows)
  test_start = PRETEST_START + pd.Timedelta(days=PRETEST_DAYS)
  in_test = data[api.DATE] >= test_start
  config = design.design_config
  assert config is not None
  types = config.experiment_types
  assert isinstance(types, dict)
  for cell, per_cell in design.designs.items():
    column = api.SPEND if cells == 1 else f'spend_{cell}'
    treated = data[api.LOCATION].isin(per_cell.treatment_geos) & in_test
    data.loc[treated, column] *= _TEST_SPEND_FACTOR.get(types[cell], 1.5)
    if spend_issue_geo is not None:
      issue = (data[api.LOCATION] == spend_issue_geo) & in_test
      data.loc[issue & treated, column] = 100.0
  return data


def with_degenerate_icpd(result: api.AnalysisResult) -> api.AnalysisResult:
  """Copy of a result whose iCPD is degenerate (spend barely changed)."""
  icpd = api.Estimate(-1120.55, 1932.77, -3667.16, 1000.0, 0.5)
  return dataclasses.replace(result, results={
      cell: dataclasses.replace(metrics, icpd=icpd)
      for cell, metrics in result.results.items()
  })
