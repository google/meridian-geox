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

from collections.abc import Collection, Mapping, Sequence
import dataclasses
import datetime
import json
from typing import Any, cast

import jax.numpy as jnp
from meridian_geox import api
from meridian_geox.visualizations import charts
import numpy as np
import pandas as pd

TEST_DAYS = 30
PRETEST_START = pd.Timestamp('2020-01-01')
PRETEST_DAYS = 90
WEEKLY_PRETEST_START = pd.Timestamp('2020-01-06')
WEEKLY_PRETEST_WEEKS = 12
DMA_CODES = (
    '501', '803', '602', '807', '623', '504', '511', '506', '618', '539',
    '524', '753',
)
# Geos and dates of `make_quality_design` that trip the data quality findings.
GAP_GEO = '200618'
FLAGGED_GEO = '200539'
EMPTY_GEO = '200524'
USER_EXCLUDED_GEO = '200753'
# The calendar week (starting on Monday) without conversions in `GAP_GEO`.
GAP_WEEK_START = pd.Timestamp('2020-01-06')
SPIKE_DATE = pd.Timestamp('2020-02-05')
USER_EXCLUDED_DATE = pd.Timestamp('2020-02-20')


def reject_non_finite(token: str) -> Any:
  """`parse_constant` hook for `json.loads` that fails on NaN or infinity."""
  raise ValueError(f'Non-finite value in chart JSON: {token!r}.')


def finite_spec(
    chart: Any, framing: charts.Framing | None = None
) -> dict[str, Any]:
  """Returns the chart's Vega-Lite spec, failing on NaN or infinite values."""
  return json.loads(
      charts.to_json(chart, framing), parse_constant=reject_non_finite
  )


def spec_rows(spec: Mapping[str, Any], field: str) -> list[dict[str, Any]]:
  """Returns the rows of the spec's inline dataset whose rows have `field`."""
  return next(
      rows
      for rows in spec['datasets'].values()
      if rows and isinstance(rows[0], dict) and field in rows[0]
  )


def spec_layer(spec: Mapping[str, Any], mark: str) -> dict[str, Any]:
  """Returns the first layer of the spec with the given mark type."""
  return next(layer for layer in spec['layer'] if layer['mark']['type'] == mark)


def locations(n_geos: int) -> list[str]:
  """Returns geo locations: Google Ads DMA criteria IDs."""
  if not 0 < n_geos <= len(DMA_CODES):
    raise ValueError(f'n_geos must be in [1, {len(DMA_CODES)}], got {n_geos}.')
  return [str(200000 + int(code)) for code in DMA_CODES[:n_geos]]


def boundary_table(geos: Sequence[str]) -> pd.DataFrame:
  """Returns a boundary table with a 1° square per geo over the US.

  Squares go in rows of 10 from 120°W, 30°N, with clockwise rings as
  Vega-Lite expects, and geos are named `Geo <location>`.

  Args:
    geos: Locations of the geos.
  """
  rows = []
  for i, geo in enumerate(geos):
    lon, lat = -120.0 + 2.0 * (i % 10), 30.0 + 2.0 * (i // 10)
    ring = [
        [lon, lat],
        [lon, lat + 1.0],
        [lon + 1.0, lat + 1.0],
        [lon + 1.0, lat],
        [lon, lat],
    ]
    rows.append({
        'location': geo,
        'geo_name': f'Geo {geo}',
        'geometry_geojson': json.dumps(
            {'type': 'Polygon', 'coordinates': [ring]}
        ),
    })
  return pd.DataFrame(rows)


def make_data(
    geos: Sequence[str],
    *,
    n_days: int | None = None,
    cells: int = 1,
    include_metrics: bool = False,
    time_granularity: api.TimeGranularity = api.TimeGranularity.DAILY,
) -> pd.DataFrame:
  """Returns geo data with one row per geo and period."""
  is_weekly = time_granularity == api.TimeGranularity.WEEKLY
  interval_days = api.GRANULARITY_SPECS[time_granularity].interval_days
  start = WEEKLY_PRETEST_START if is_weekly else PRETEST_START
  if n_days is None:
    n_periods = WEEKLY_PRETEST_WEEKS if is_weekly else PRETEST_DAYS
  else:
    n_periods = max(1, (n_days - 1) // interval_days + 1)
  dates = pd.date_range(start, periods=n_periods, freq=f'{interval_days}D')
  rows = []
  for geo_index, geo in enumerate(geos):
    base_conv = 100.0 + 10.0 * geo_index
    base_spend = 50.0 + 5.0 * geo_index
    for date in dates:
      row: dict[str, object] = {api.DATE: date, api.LOCATION: geo}
      if include_metrics:
        row[api.CONVERSIONS] = base_conv
        if cells == 1:
          row[api.SPEND] = base_spend
        else:
          for cell_idx in range(1, cells + 1):
            row[f'spend_cell_{cell_idx}'] = base_spend
      rows.append(row)
  return pd.DataFrame(rows)


def make_design(
    geos: Sequence[str],
    treatment: Mapping[str, Sequence[str]],
    experiment_types: dict[str, api.ExperimentType] | None = None,
    mde: float = 0.02,
    budget: float = 10_000.0,
    data: pd.DataFrame | None = None,
    target_budget: float | None = 12_000.0,
    *,
    time_granularity: api.TimeGranularity = api.TimeGranularity.DAILY,
    experiment_duration: datetime.timedelta | None = None,
) -> api.Design:
  """Returns a design with the given treatment geos per cell."""
  if experiment_types is None:
    experiment_types = {cell: api.ExperimentType.HOLDBACK for cell in treatment}
  if experiment_duration is None:
    experiment_duration = (
        datetime.timedelta(weeks=4)
        if time_granularity == api.TimeGranularity.WEEKLY
        else datetime.timedelta(days=TEST_DAYS)
    )
  in_treatment = set()
  for gs in treatment.values():
    in_treatment.update(gs)
  control = {g for g in geos if g not in in_treatment}
  config = api.DesignConfig(
      experiment_duration=experiment_duration,
      experiment_types=dict(experiment_types),
      cell_count=len(treatment),
      time_granularity=time_granularity,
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
    include_metrics: bool = False,
    time_granularity: api.TimeGranularity = api.TimeGranularity.DAILY,
    drift: float | None = None,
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
    include_metrics: Whether the shared pretest data has spend and
      conversions columns (see `make_data`).
    time_granularity: Granularity of the pretest data and the designs.
    drift: If set, every design gets counterfactual series drifting by this
      much (see `with_counterfactuals`).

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
  data = make_data(
      geos,
      cells=cells,
      include_metrics=include_metrics,
      time_granularity=time_granularity,
  )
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
        time_granularity=time_granularity,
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
    if drift is not None:
      design = with_counterfactuals(design, drift=drift)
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


def with_counterfactuals(
    design: api.Design, drift: float | Mapping[str, float] = 0.0
) -> api.Design:
  """Returns a copy whose cells have counterfactual series over the pretest.

  Every cell observes 1,000 conversions per pretest date of `design.data`, and
  its counterfactual stays `drift` below that.

  Args:
    design: Design with pretest data.
    drift: Observed minus counterfactual conversions per period, either one
      number for every cell or a `{cell: drift}` mapping.
  """
  data = cast(pd.DataFrame, design.data)
  dates = pd.DatetimeIndex(sorted(data[api.DATE].unique()))
  observed = np.full(len(dates), 1_000.0)
  return dataclasses.replace(
      design,
      designs={
          cell: dataclasses.replace(
              per_cell,
              counterfactual_conversions=pd.DataFrame({
                  'index': dates,
                  'observed': observed,
                  'counterfactual': observed - (
                      drift[cell] if isinstance(drift, Mapping) else drift
                  ),
              }),
          )
          for cell, per_cell in design.designs.items()
      },
  )


def make_multicell_design(
    geos: Sequence[str],
    *,
    budget_pcts: Mapping[str, float] | None = None,
) -> api.Design:
  """Returns a 2-cell go-dark (`geos[:2]`) + heavy-up (`geos[2:4]`) design."""
  pcts = (
      {'cell_1': -1.0, 'cell_2': 1.0}
      if budget_pcts is None
      else dict(budget_pcts)
  )
  return dataclasses.replace(
      make_design(
          geos,
          {'cell_1': geos[:2], 'cell_2': geos[2:4]},
          experiment_types={
              'cell_1': api.ExperimentType.GO_DARK,
              'cell_2': api.ExperimentType.HEAVY_UP,
          },
      ),
      constraints=api.Constraints(
          budget_constraint={
              cell: api.Budget(budget_pct=pct) for cell, pct in pcts.items()
          }
      ),
  )


def _test_spend_factor(experiment_type: api.ExperimentType) -> float:
  """Returns the synthetic test-period spend multiplier for `experiment_type`."""
  if experiment_type == api.ExperimentType.GO_DARK:
    return 0.0
  if experiment_type == api.ExperimentType.HEAVY_UP:
    return 2.0
  return 1.5


def _analysis_schedule(
    design: api.Design,
    *,
    observed_days: int | None = None,
    test_start: pd.Timestamp | None = None,
    analysis_end_date: pd.Timestamp | None = None,
) -> tuple[int, pd.Timestamp, int, pd.Timestamp, int]:
  """Computes the synthetic pretest and test schedule for `design`."""
  config = design.design_config
  assert config is not None
  interval_days = api.GRANULARITY_SPECS[config.time_granularity].interval_days
  is_weekly = config.time_granularity == api.TimeGranularity.WEEKLY
  pretest_start = WEEKLY_PRETEST_START if is_weekly else PRETEST_START
  pretest_periods = WEEKLY_PRETEST_WEEKS if is_weekly else PRETEST_DAYS
  if test_start is None:
    test_start = pretest_start + pd.Timedelta(
        days=pretest_periods * interval_days
    )
  if observed_days is None:
    if analysis_end_date is not None:
      observed_periods = max(
          1, int((analysis_end_date - test_start).days) // interval_days + 1
      )
    else:
      default_days = config.experiment_duration.days + 7
      observed_periods = max(1, (default_days - 1) // interval_days + 1)
  else:
    observed_periods = max(1, (observed_days - 1) // interval_days + 1)
  return (
      interval_days,
      pretest_start,
      pretest_periods,
      test_start,
      observed_periods,
  )


def make_analysis_result(
    design: api.Design,
    *,
    observed_days: int | None = None,
    lift: float = 1_000.0,
    half_width: float = 400.0,
    icpd: float | None = None,
    test_start: pd.Timestamp | None = None,
    analysis_end_date: pd.Timestamp | None = None,
    alpha: float | None = None,
    excluded_geos: Collection[str] | None = None,
    excluded_dates: Collection[Any] | None = None,
    outlier_dates: Collection[Any] | None = None,
    exclude_outlier_dates: bool = True,
) -> api.AnalysisResult:
  """Returns an `AnalysisResult` with a constant per-period effect per cell."""
  design_config = design.design_config
  assert design_config is not None
  (
      interval_days,
      pretest_start,
      pretest_periods,
      test_start,
      observed_periods,
  ) = _analysis_schedule(
      design,
      observed_days=observed_days,
      test_start=test_start,
      analysis_end_date=analysis_end_date,
  )

  freq = f'{interval_days}D'
  pre_dates = pd.date_range(pretest_start, periods=pretest_periods, freq=freq)
  test_dates = pd.date_range(test_start, periods=observed_periods, freq=freq)
  end_date = (
      test_dates[-1] if analysis_end_date is None else analysis_end_date
  )
  config_excluded_dates = {pd.Timestamp(d) for d in (excluded_dates or ())}
  config = api.AnalysisConfig(
      design=design,
      analysis_start_date=test_start,
      analysis_end_date=end_date,
      excluded_dates=config_excluded_dates,
      alpha=design_config.alpha if alpha is None else alpha,
  )
  all_dates = pre_dates.append(test_dates)
  in_test = np.arange(len(all_dates)) >= pretest_periods

  def _band(center: np.ndarray) -> dict[str, np.ndarray]:
    return {
        'lower_bound': np.where(in_test, center - 15.0, np.nan),
        'upper_bound': np.where(in_test, center + 15.0, np.nan),
    }

  raw_types = design_config.experiment_types
  results: dict[str, api.AnalysisMetrics] = {}
  for cell in design.designs:
    experiment_type = (
        raw_types.get(cell, api.ExperimentType.HOLDBACK)
        if isinstance(raw_types, dict)
        else raw_types
    )
    per_period = lift / observed_periods
    cumulative = np.cumsum(np.full(observed_periods, per_period))
    frac = np.arange(1, observed_periods + 1) / observed_periods
    width = half_width * np.sqrt(frac)
    cumulative_lift = pd.DataFrame(
        {
            'lift': cumulative,
            'lower_bound': cumulative - width,
            'upper_bound': cumulative + width,
        },
        index=test_dates,
    )
    observed = 1_000.0 + 20.0 * np.sin(np.arange(len(all_dates)) / 4.0)
    effect = np.concatenate([
        np.zeros(pretest_periods),
        np.full(observed_periods, per_period),
    ])
    counterfactual = (
        observed + effect
        if experiment_type == api.ExperimentType.GO_DARK
        else observed - effect
    )
    counterfactual_df = pd.DataFrame(
        {
            'observed': observed,
            'counterfactual': counterfactual,
            **_band(counterfactual),
        },
        index=all_dates,
    )
    pointwise = pd.DataFrame(
        {'difference': effect, **_band(effect)},
        index=all_dates,
    )
    lower, upper = lift - half_width, lift + half_width
    p_value = 0.01 if lower > 0 or upper < 0 else 0.4
    icpd_estimate = None
    cumulative_icpd = None
    if icpd is not None:
      if icpd != 0 and lift / icpd > 0:
        spend = lift / icpd
        cumulative_spend = spend * frac
        cumulative_icpd = cumulative_lift.div(cumulative_spend, axis=0).rename(
            columns={'lift': 'icpd'}
        )
        icpd_estimate = api.Estimate(
            point_estimate=icpd,
            lower_bound=lower / spend,
            upper_bound=upper / spend,
            standard_deviation=half_width / spend / 1.645,
            p_value=p_value,
        )
      else:
        icpd_half = half_width / 1_000.0
        icpd_vals = np.full(observed_periods, icpd, dtype=float)
        icpd_width = icpd_half / np.sqrt(frac)
        cumulative_icpd = pd.DataFrame(
            {
                'icpd': icpd_vals,
                'lower_bound': icpd_vals - icpd_width,
                'upper_bound': icpd_vals + icpd_width,
            },
            index=test_dates,
        )
        icpd_estimate = api.Estimate(
            point_estimate=icpd,
            lower_bound=icpd - icpd_half,
            upper_bound=icpd + icpd_half,
            standard_deviation=icpd_half / 1.645,
            p_value=p_value,
        )
    results[cell] = api.AnalysisMetrics(
        lift=api.Estimate(lift, lower, upper, half_width / 1.645, p_value),
        percent_lift=api.Estimate(
            lift / 30_000.0, lower / 30_000.0, upper / 30_000.0, 0.01, p_value
        ),
        cumulative_lift=cumulative_lift,
        counterfactual_conversions=counterfactual_df,
        pointwise_difference=pointwise,
        icpd=icpd_estimate,
        cumulative_icpd=cumulative_icpd,
    )
  result_excluded_dates = set(config_excluded_dates)
  quality_check_result = None
  if outlier_dates is not None:
    outlier_ts = {pd.Timestamp(d) for d in outlier_dates}
    quality_check_result = api.QualityCheckResult(
        quality_check_config=api.QualityCheckConfig(
            exclude_outlier_dates=exclude_outlier_dates
        ),
        quality_metrics=pd.DataFrame(),
        outlier_dates=outlier_ts,
    )
    if exclude_outlier_dates:
      result_excluded_dates.update(outlier_ts)
  return api.AnalysisResult(
      results=results,
      analysis_config=config,
      excluded_geos=set(excluded_geos or ()),
      excluded_dates=result_excluded_dates,
      quality_check_result=quality_check_result,
  )


def make_analysis_data(
    design: api.Design,
    *,
    observed_days: int | None = None,
    analysis_end_date: pd.Timestamp | None = None,
    spend_issue_geo: str | None = None,
) -> pd.DataFrame:
  """Returns pretest + test + cooldown geo spend/conversion data."""
  config = design.design_config
  assert config is not None
  interval_days, _, pretest_periods, test_start, observed_periods = (
      _analysis_schedule(
          design,
          observed_days=observed_days,
          analysis_end_date=analysis_end_date,
      )
  )

  treatment = set().union(*(d.treatment_geos for d in design.designs.values()))
  geos = sorted(set(design.control_geos) | treatment)
  cells = len(design.designs)
  data = make_data(
      geos,
      n_days=(pretest_periods + observed_periods) * interval_days,
      cells=cells,
      include_metrics=True,
      time_granularity=config.time_granularity,
  )
  planned_periods = config.experiment_duration.days // interval_days
  test_end = test_start + pd.Timedelta(
      days=(planned_periods - 1) * interval_days
  )
  in_test = (data[api.DATE] >= test_start) & (data[api.DATE] <= test_end)
  raw_types = config.experiment_types
  for cell, per_cell in design.designs.items():
    experiment_type = (
        raw_types[cell] if isinstance(raw_types, dict) else raw_types
    )
    column = api.SPEND if cells == 1 else f'spend_{cell}'
    treated = data[api.LOCATION].isin(per_cell.treatment_geos) & in_test
    data.loc[treated, column] *= _test_spend_factor(experiment_type)
    if spend_issue_geo is not None:
      issue = (data[api.LOCATION] == spend_issue_geo) & in_test
      data.loc[issue & treated, column] = 100.0
  return data


def make_analysis_inputs(
    design: api.Design,
    *,
    observed_days: int | None = None,
    lift: float = 1_000.0,
    half_width: float = 400.0,
    analysis_end_date: pd.Timestamp | None = None,
    spend_issue_geo: str | None = None,
) -> tuple[api.AnalysisResult, pd.DataFrame]:
  """Returns a matching `(AnalysisResult, data)` pair for `design`."""
  if observed_days is None and analysis_end_date is None:
    assert design.design_config is not None
    observed_days = design.design_config.experiment_duration.days
  result = make_analysis_result(
      design,
      observed_days=observed_days,
      lift=lift,
      half_width=half_width,
      analysis_end_date=analysis_end_date,
  )
  data = make_analysis_data(
      design,
      observed_days=observed_days,
      analysis_end_date=analysis_end_date,
      spend_issue_geo=spend_issue_geo,
  )
  return result, data


def _make_quality_data() -> pd.DataFrame:
  """Returns daily pretest data with conversions, spend and quality problems.

  Geo sizes fall with their position in `DMA_CODES` and weekends convert 20%
  more. `FLAGGED_GEO` has spend but no conversions, `EMPTY_GEO` has neither,
  `GAP_GEO` has no conversions in the week of `GAP_WEEK_START`, and every geo
  converts 5 times more on `SPIKE_DATE`.
  """
  rng = np.random.default_rng(0)
  gap_end = GAP_WEEK_START + pd.Timedelta(days=6)
  rows = []
  for i, geo in enumerate(locations(len(DMA_CODES))):
    for date in pd.date_range(PRETEST_START, periods=PRETEST_DAYS):
      conversions = 1_000.0 / (i + 1) * rng.normal(1.0, 0.05)
      if date.dayofweek >= 5:
        conversions *= 1.2
      if date == SPIKE_DATE:
        conversions *= 5.0
      if geo in (FLAGGED_GEO, EMPTY_GEO) or (
          geo == GAP_GEO and GAP_WEEK_START <= date <= gap_end
      ):
        conversions = 0.0
      spend = 0.01 * conversions
      if geo == FLAGGED_GEO:
        spend = 5.0
      rows.append({
          api.DATE: date,
          api.LOCATION: geo,
          api.CONVERSIONS: conversions,
          api.SPEND: spend,
      })
  return pd.DataFrame(rows)


def make_quality_design(*, auto_exclude: bool = True) -> api.Design:
  """Returns a design whose pretest data trips every data quality finding.

  The data comes from `_make_quality_data`. The data quality checks flagged
  `FLAGGED_GEO` and `SPIKE_DATE`, and the user excluded `USER_EXCLUDED_GEO`
  and `USER_EXCLUDED_DATE`. The other geos get strata 1 to 4 in turn.

  Args:
    auto_exclude: Whether the design excluded the flagged geo and date.
  """
  geos = locations(len(DMA_CODES))
  excluded_geos = {USER_EXCLUDED_GEO}
  excluded_dates = {USER_EXCLUDED_DATE}
  if auto_exclude:
    excluded_geos.add(FLAGGED_GEO)
    excluded_dates.add(SPIKE_DATE)
  design = make_design(
      [geo for geo in geos if geo not in excluded_geos],
      {'cell_1': geos[:2]},
      data=_make_quality_data(),
  )
  n_kept = len(geos) - len(excluded_geos)
  return dataclasses.replace(
      design,
      excluded_geos=excluded_geos,
      excluded_dates=excluded_dates,
      constraints=dataclasses.replace(
          cast(api.Constraints, design.constraints),
          excluded_geos={USER_EXCLUDED_GEO},
          excluded_dates={USER_EXCLUDED_DATE},
      ),
      quality_check_result=api.QualityCheckResult(
          quality_check_config=api.QualityCheckConfig(
              exclude_geos_no_response=auto_exclude,
              exclude_outlier_dates=auto_exclude,
          ),
          quality_metrics=pd.DataFrame(
              columns=['metric', 'value', 'message', 'threshold']
          ),
          outlier_geos={FLAGGED_GEO},
          outlier_dates={SPIKE_DATE},
      ),
      geo_stratum_labels=jnp.arange(n_kept) % 4,
  )


def with_degenerate_icpd(result: api.AnalysisResult) -> api.AnalysisResult:
  """Copy of a result whose iCPD is degenerate (spend barely changed)."""
  icpd = api.Estimate(-1120.55, 1932.77, -3667.16, 1000.0, 0.5)
  return dataclasses.replace(result, results={
      cell: dataclasses.replace(metrics, icpd=icpd)
      for cell, metrics in result.results.items()
  })
