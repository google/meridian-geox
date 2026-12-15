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

"""Card builders for the GeoX analysis HTML report."""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import math
import types

from meridian_geox import api
from meridian_geox import util
from meridian_geox.visualizations import analysis_charts
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter
import pandas as pd


def observed_counterfactual_card(
    result: api.AnalysisResult,
    *,
    data: pd.DataFrame | None = None,
    geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
    response_is_value: bool = False,
    currency_symbol: str = '',
    report_view: formatter.ReportView = 'all_views',
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]] | None:
  """Builds the Observed vs. counterfactual card for an `AnalysisResult`.

  Returns a `(CardSpec, blocks)` pair compatible with
  `BaseSummarizer._render_html(...)` and `formatter.create_card_html(...)`.
  Each treatment cell gets a side-by-side row of observed vs. counterfactual
  conversions and the pointwise gap; spend pacing charts (when spend data is
  present) are placed below.

  Args:
    result: Output of `geox.analyze(...)` with non-empty `results`.
    data: Optional analysis input DataFrame enabling spend pacing charts and
      execution checks when spend columns are present.
    geo_metadata: Optional `{location: geo_name}` mapping or DataFrame for
      displaying geo names in spend pacing issue takeaways.
    response_is_value: Treat conversions as monetary value.
    currency_symbol: Optional currency prefix for value-mode formatting.
    report_view: View visibility (`'all_views'`, `'full_only'`, or
      `'executive_only'`).

  Returns:
    `(card_spec, blocks)` ready for `formatter.create_card_html`, or `None`
    when no charts or spend warnings are produced.

  Raises:
    ValueError: If `result.results` is empty or contains a cell absent from
      `result.analysis_config.design.designs`.
  """
  if not result.results:
    raise ValueError('result must contain non-empty results.')

  window = report_data.analysis_window(result)
  level = report_data.confidence_level(result)
  period_unit = 'week' if window.is_weekly else 'day'
  checks_by_cell = {
      check.cell: check
      for check in report_data.execution_checks(result, data, geo_metadata)
  }
  text = report_text.AnalysisText(
      response_is_value=response_is_value,
      currency_symbol=currency_symbol,
      period_unit=period_unit,
  )
  cells = sorted(result.results, key=util.cell_id_from_cell_name)
  for cell in cells:
    if cell not in checks_by_cell:
      raise ValueError(f'Unknown cell {cell!r}.')
  multi = len(cells) > 1
  cooldown = window.has_cooldown
  cooldown_dates = (
      report_text.date_range(window.cooldown_start, window.cooldown_end)
      if cooldown
      else ''
  )

  cooldown_notes: list[str] = []
  chart_rows: list[formatter.Spec] = []
  spend_specs: list[formatter.ChartSpec] = []
  spend_warnings: list[formatter.CalloutSpec] = []

  for cell in cells:
    metrics = result.results[cell]
    check = checks_by_cell[cell]
    label = check.label
    suffix = f' — {label}' if multi else ''
    experiment_type = check.experiment_type

    if cooldown:
      split = report_data.effect_split(metrics, window)
      if split is not None:
        note = text.cooldown_note(
            (split.test_effect, split.test_lower, split.test_upper),
            split.cooldown_effect,
            (window.planned_periods, window.cooldown_periods),
            cooldown_dates,
            level,
        )
        cooldown_notes.append(f'{label}: {note}' if multi else note)

    gap = report_data.period_gap(metrics, window)
    totals = report_data.window_totals(metrics, window)
    fit_takeaway = None
    if totals is not None:
      fit_takeaway = text.fit_takeaway(
          experiment_type,
          totals.observed,
          totals.counterfactual,
          totals.periods,
      )
    fit_spec = summarizer_base.chart_spec(
        f'counterfactual-fit-{cell}',
        analysis_charts.observed_counterfactual_chart(
            metrics,
            window,
            group_label=label,
            response_is_value=response_is_value,
        ),
        charts.Framing(
            report_text.fit_title(experiment_type) + suffix,
            reading_guide=text.fit_guide(cooldown),
            takeaway=fit_takeaway,
        ),
        report_view=report_view,
    )
    gap_takeaway = None
    if gap is not None:
      gap_takeaway = text.gap_takeaway(
          gap.mean, gap.periods, gap.periods_above_zero
      )
    gap_spec = summarizer_base.chart_spec(
        f'counterfactual-gap-{cell}',
        analysis_charts.pointwise_chart(
            metrics, window, experiment_type=experiment_type
        ),
        charts.Framing(
            report_text.gap_title(period_unit) + suffix,
            reading_guide=text.gap_guide(experiment_type),
            takeaway=gap_takeaway,
        ),
        report_view=report_view,
    )
    cell_row = [spec for spec in (fit_spec, gap_spec) if spec is not None]
    if cell_row:
      chart_rows.append(formatter.RowSpec(cell_row, report_view=report_view))

    if data is not None and check.has_spend:
      spend_takeaway = text.spend_pacing_takeaway(
          check.experiment_type,
          observed_change=check.observed_change,
          planned_change=check.planned_change,
          status=check.status,
          issue_geos=check.issue_geos,
          has_control_baseline=(
              check.control_change is not None and check.control_change > -1.0
          ),
      )
      spend = report_data.spend_by_group(result, data, cell)
      # Each cell gets its own 2-series chart, so passing `label` keeps blue
      # treatment vs. green control per the v3 reference mock.
      spend_spec = summarizer_base.chart_spec(
          f'counterfactual-spend-{cell}',
          analysis_charts.spend_pacing_chart(
              spend,
              window,
              label,
              planned_change=check.planned_change,
          ),
          charts.Framing(
              report_text.SPEND_PACING_TITLE + suffix,
              reading_guide=text.spend_pacing_guide(),
              takeaway=spend_takeaway,
          ),
          report_view=report_view,
      )
      if spend_spec is not None:
        spend_specs.append(spend_spec)
      elif check.issue_geos:
        spend_warnings.append(
            formatter.CalloutSpec(
                f'{label}: {spend_takeaway}' if multi else spend_takeaway,
                tone='warning',
                report_view=report_view,
            )
        )

  if not chart_rows and not spend_specs and not spend_warnings:
    return None

  blocks: list[formatter.Spec] = [
      formatter.CalloutSpec(
          text.counterfactual_intro(
              cooldown=cooldown,
              has_spend=bool(spend_specs),
              cooldown_notes=cooldown_notes,
          ),
          tone='neutral',
          report_view=report_view,
      ),
      *chart_rows,
  ]
  if len(spend_specs) == 1:
    blocks.append(
        dataclasses.replace(spend_specs[0], css_class='geox-half-chart')
    )
  elif spend_specs:
    blocks.append(formatter.RowSpec(spend_specs, report_view=report_view))
  blocks.extend(spend_warnings)

  card_spec = formatter.CardSpec(
      id='counterfactual',
      title='Observed vs. counterfactual',
      report_view=report_view,
  )
  return card_spec, tuple(blocks)


def _cumulative_cell_specs(
    cell: str,
    metrics: api.AnalysisMetrics,
    window: report_data.AnalysisWindow,
    text: report_text.AnalysisText,
    *,
    title_suffix: str,
    target_cpic: float | None,
    report_view: formatter.ReportView,
) -> list[formatter.ChartSpec]:
  """Returns the cumulative lift and efficiency chart specs for one cell."""
  include_year = window.start.year != window.end.year
  is_interim = window.end < window.planned_end
  lift_summary = report_data.cumulative_lift_summary(metrics, window)
  lift_takeaway = None
  if lift_summary is not None:
    lift_takeaway = text.cumulative_lift_takeaway(
        final_date=lift_summary.final_date,
        final_lift=lift_summary.final_lift,
        direction=lift_summary.direction,
        conclusive_since=lift_summary.conclusive_since,
        include_year=include_year,
        is_interim=is_interim,
    )
  lift_spec = summarizer_base.chart_spec(
      f'cumulative-lift-{cell}',
      analysis_charts.cumulative_lift_chart(
          metrics, window, response_is_value=text.response_is_value
      ),
      charts.Framing(
          report_text.cumulative_lift_title(is_interim) + title_suffix,
          reading_guide=text.cumulative_lift_guide(window.has_cooldown),
          takeaway=lift_takeaway,
      ),
      report_view=report_view,
  )

  eff_summary = report_data.cumulative_efficiency_summary(
      metrics, window, target_cpic=target_cpic
  )
  eff_takeaway = None
  if eff_summary is not None:
    eff_takeaway = text.cumulative_efficiency_takeaway(
        eff_summary.final_icpd,
        target_icpd=eff_summary.target_icpd,
        meets_target=eff_summary.meets_target,
    )
  has_target = target_cpic is not None
  icpd_spec = summarizer_base.chart_spec(
      f'cumulative-icpd-{cell}',
      analysis_charts.cumulative_icpd_chart(
          metrics,
          window,
          target_cpic=target_cpic,
          response_is_value=text.response_is_value,
          currency_symbol=text.currency_symbol,
      ),
      charts.Framing(
          report_text.cumulative_efficiency_title(has_target) + title_suffix,
          reading_guide=text.cumulative_efficiency_guide(
              has_target=has_target, cooldown=window.has_cooldown
          ),
          takeaway=eff_takeaway,
      ),
      report_view=report_view,
  )
  return [spec for spec in (lift_spec, icpd_spec) if spec is not None]


def cumulative_effect_card(
    result: api.AnalysisResult,
    *,
    target_cpic: float | Mapping[str, float] | None = None,
    response_is_value: bool = False,
    currency_symbol: str = '',
    report_view: formatter.ReportView = 'full_only',
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]] | None:
  """Builds the Cumulative effect card for an `AnalysisResult`.

  Each treatment cell gets a side-by-side row of cumulative incremental
  conversions (or value) and cumulative iCPD (or iROAS when
  `response_is_value` is `True`); the efficiency chart is omitted when the
  cell has no usable spend. A cell left with one chart gets
  `.geox-half-chart`, except that when no cell has an efficiency chart,
  multi-cell lift charts pack two per row instead.

  Args:
    result: Output of `geox.analyze(...)` with non-empty `results`.
    target_cpic: Optional scalar or per-cell `{cell: target_cpic}` override for
      the efficiency reference line and takeaway (`1 / target iROAS` when
      `response_is_value` is `True`). Defaults to each holdback cell's
      `DesignConfig.cost_per_incremental_conversion`; passing a mapping applies
      only to listed cells (pass `{}` to hide design defaults).
    response_is_value: Treat conversions as monetary value (iROAS mode).
    currency_symbol: Optional currency prefix for value and target formatting.
    report_view: View visibility (`'all_views'`, `'full_only'`, or
      `'executive_only'`). Defaults to `'full_only'`.

  Returns:
    `(card_spec, blocks)` ready for `formatter.create_card_html`, or `None`
    when no cell has a plottable cumulative series, so
    `BaseSummarizer._render_html` skips the card instead of rendering it empty.

  Raises:
    ValueError: If `result.results` is empty or has a cell missing from the
      design, the design has no `design_config`, or `target_cpic` is not finite
      and positive or names unknown cells.
  """
  if not result.results:
    raise ValueError('result must contain non-empty results.')

  design = result.analysis_config.design
  window = report_data.analysis_window(result)
  text = report_text.AnalysisText(
      response_is_value=response_is_value,
      currency_symbol=currency_symbol,
      period_unit='week' if window.is_weekly else 'day',
  )
  labels = report_data.group_labels(design)
  cells = sorted(result.results, key=util.cell_id_from_cell_name)

  rows: list[list[formatter.ChartSpec]] = []
  for cell in cells:
    # Validates `cell` against the design before `labels[cell]` below.
    cell_cpic = report_data.cell_target_cpic(design, cell, target_cpic)
    specs = _cumulative_cell_specs(
        cell,
        result.results[cell],
        window,
        text,
        title_suffix=(
            f' — {report_text.short_label(labels[cell])}'
            if len(cells) > 1
            else ''
        ),
        target_cpic=cell_cpic,
        report_view=report_view,
    )
    if specs:
      rows.append(specs)
  if not rows:
    return None

  if len(rows) > 1 and all(len(row) == 1 for row in rows):
    singles = [row[0] for row in rows]
    rows = [singles[i : i + 2] for i in range(0, len(singles), 2)]
  blocks = [
      dataclasses.replace(row[0], css_class='geox-half-chart')
      if len(row) == 1
      else formatter.RowSpec(row, report_view=report_view)
      for row in rows
  ]
  card_spec = formatter.CardSpec(
      id='cumulative',
      title=report_text.CUMULATIVE_TITLE,
      report_view=report_view,
  )
  return card_spec, tuple(blocks)


def regions_split_card(
    result: api.AnalysisResult,
    *,
    data: pd.DataFrame | None = None,
    geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
    map_config: maps.MapConfig | None = None,
    response_is_value: bool = False,
    report_view: formatter.ReportView = 'all_views',
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds the Regions split card for an `AnalysisResult`.

  Displays the geo assignment choropleth map (or a boundary setup note when
  `map_config` is `None`), treatment and control group legends with pretest
  conversion shares, and data-quality warnings or exclusion notes.

  Args:
    result: Output of `geox.analyze(...)` with non-empty `results`.
    data: Optional input DataFrame supplying pretest conversion totals; falls
      back to `design.data` when missing or lacking conversions.
    geo_metadata: Optional `{location: geo_name}` mapping or DataFrame for
      displaying geo names in legends, map tooltips, and takeaways.
    map_config: Optional boundary configuration; `None` renders a setup callout
      and legend without a map chart.
    response_is_value: Treat conversions as monetary value.
    report_view: View visibility (`'all_views'`, `'full_only'`, or
      `'executive_only'`).

  Returns:
    `(card_spec, blocks)` ready for `formatter.create_card_html`.

  Raises:
    ValueError: If `result.results` is empty or `result.results` contains a
      cell missing from `design.designs`.
  """
  if not result.results:
    raise ValueError('result must contain non-empty results.')
  design = result.analysis_config.design
  for cell in sorted(result.results):
    if cell not in design.designs:
      raise ValueError(f'Unknown cell {cell!r}.')

  exclusions = report_data.analysis_exclusions(result)
  control_geos = {str(g) for g in design.control_geos}
  assigned = set(control_geos)
  for cell in design.designs.values():
    assigned.update(str(g) for g in cell.treatment_geos)
  design_excluded = {str(g) for g in design.excluded_geos}
  extra_excluded = set(exclusions.excluded_geos) - design_excluded - assigned
  if extra_excluded or design.excluded_dates:
    effective_design = dataclasses.replace(
        design,
        excluded_geos=design_excluded | extra_excluded,
        excluded_dates=set(),
    )
  else:
    effective_design = design

  pretest_data = report_data.analysis_pretest_data(result, data)
  all_geos = assigned | design_excluded | extra_excluded
  has_pretest_data = bool(
      pretest_data is not None
      and not pretest_data.empty
      and pretest_data[api.LOCATION].astype(str).isin(all_geos).any()
  )
  splits = report_data.treatment_cell_splits(
      effective_design, geo_metadata, data=pretest_data
  )
  text = report_text.AnalysisText(response_is_value=response_is_value)
  takeaway = report_text.geo_map_takeaway(
      [
          (s.label, s.n_geos, s.share, s.largest_geo, s.largest_share)
          for s in splits
      ],
      n_control=len(control_geos),
      kpi=text.kpi,
  )
  methodology = (
      effective_design.design_config.methodology
      if effective_design.design_config is not None
      else None
  )
  multi_cell = len(effective_design.designs) > 1
  intro = formatter.CalloutSpec(
      text.regions_split_intro(
          methodology=methodology,
          multi_cell=multi_cell,
          has_map=map_config is not None,
          has_pretest_data=has_pretest_data,
      ),
      tone='neutral',
      report_view=report_view,
  )
  geo_blocks = summarizer_base.geo_assignment_blocks(
      effective_design,
      chart_id='geos-map',
      framing=charts.Framing(
          report_text.ANALYSIS_GEO_MAP_TITLE,
          reading_guide=text.regions_split_guide(
              methodology=methodology,
              multi_cell=multi_cell,
              has_pretest_data=has_pretest_data,
          ),
          takeaway=takeaway,
      ),
      geo_metadata=geo_metadata,
      map_config=map_config,
      data=pretest_data,
      report_view=report_view,
      response_is_value=response_is_value,
      extra_warnings=(
          report_text.outlier_dates_warning(
              exclusions.outlier_dates,
              excluded=exclusions.outlier_dates_excluded,
          ),
      ),
      extra_infos=(
          report_text.excluded_dates_note(exclusions.excluded_dates),
      ),
  )
  return (
      formatter.CardSpec(
          id='geos',
          title=report_text.REGIONS_SPLIT_TITLE,
          report_view=report_view,
      ),
      (intro, *geo_blocks),
  )


# Banner and verdict tile tone of each verdict; style.css colours card 1 by
# these tones as in v3 (blue, grey, teal and amber banners).
_RESULT_TONE: Mapping[report_data.Verdict, formatter.Tone] = (
    types.MappingProxyType({
        report_data.Verdict.YES: 'success',
        report_data.Verdict.NO: 'neutral',
        report_data.Verdict.TOO_EARLY: 'info',
        report_data.Verdict.NEEDS_REVIEW: 'warning',
    })
)


# Detail tone of the iCPA tile by `AnalysisText.meets_target()`: green within
# the target, red above it and none without a target.
_GOAL_TONE: Mapping[bool | None, formatter.Tone | None] = (
    types.MappingProxyType({True: 'success', False: 'error', None: None})
)


def _cell_result(r: report_data.CellReadout) -> report_text.CellResult:
  """What the Executive summary says about one cell."""
  return report_text.CellResult(
      label=r.label,
      experiment_type=r.check.experiment_type,
      effect=r.effect,
      lift=r.metrics.lift.point_estimate,
      percent_upper=r.metrics.percent_lift.upper_bound,
      efficiency=r.efficiency_value,
      # status: True passed, False warned, None could not be judged.
      anomaly=bool(r.check.issue_geos) or r.check.status not in (True, None),
  )


def _shows_efficiency(r: report_data.CellReadout) -> bool:
  """Whether Card 1 shows the efficiency tile, estimates row, and formula."""
  return r.efficiency is not None or report_data.icpd_usable(r.metrics.icpd)


def _tiles(
    r: report_data.CellReadout,
    text: report_text.AnalysisText,
    level: float,
    multi: bool,
    window: report_data.AnalysisWindow,
) -> list[formatter.StatsSectionSpec]:
  """Tile rows as in v3: verdict, extra, lift; then iCPA and implied spend."""
  cell = _cell_result(r)
  prefix = f'{r.label}: ' if multi else ''
  lift, pct = r.metrics.lift, r.metrics.percent_lift
  title, verdict = text.verdict_tile(
      cell, multi, (window.test_days, window.planned_days)
  )
  extra_detail = text.extra_detail(r.effect, window.observed_periods)
  lift_detail = report_text.LIFT_DETAIL
  if r.check.experiment_type == api.ExperimentType.GO_DARK:
    lift_detail = report_text.GO_DARK_LIFT_DETAIL.format(text.kpi)

  def percent(value: float) -> str:
    return report_text.format_percent(value, 1)

  def ci(fmt, lower: float, upper: float) -> str:
    return report_text.ci_line(level, lower, upper, fmt)

  tiles = [
      formatter.StatsSpec(
          title,
          r.verdict.value,
          detail=verdict,
          tone=_RESULT_TONE[r.verdict],
          detail_tone='neutral',
      ),
      formatter.StatsSpec(
          prefix + f'Extra {text.kpi}',
          text.count(lift.point_estimate),
          note=ci(text.count, lift.lower_bound, lift.upper_bound),
          detail=extra_detail,
      ),
      formatter.StatsSpec(
          prefix + 'Lift',
          percent(pct.point_estimate),
          note=ci(percent, pct.lower_bound, pct.upper_bound),
          detail=lift_detail,
      ),
  ]
  if r.efficiency is not None and r.significant:
    point, lower, upper = r.efficiency
    tiles.append(formatter.StatsSpec(
        prefix + text.words.efficiency_tile,
        # More decimals when 2 would make a missed target read as met.
        text.efficiency_vs_target(point),
        note=ci(text.efficiency, lower, upper),
        detail=text.target_phrase(point) or text.words.label,
        detail_tone=_GOAL_TONE[text.meets_target(point)],
    ))
  elif _shows_efficiency(r):
    tiles.append(formatter.StatsSpec(
        prefix + text.words.efficiency_tile, '—',
        detail=(
            report_text.EFFICIENCY_NEEDS_POSITIVE_ICPD
            if r.significant
            else report_text.EFFICIENCY_NOT_ESTIMABLE
        ),
    ))
  if r.spend is not None:
    terms = report_text.spend_terms(r.check.experiment_type)
    tiles.append(formatter.StatsSpec(
        prefix + f'{terms.label} (implied)',
        text.short(abs(r.spend)),
        detail=report_text.IMPLIED_SPEND_DETAIL,
    ))
  rows = [formatter.StatsSectionSpec(tiles[:3])]
  if tiles[3:]:
    rows.append(formatter.StatsSectionSpec(tiles[3:]))
  return rows


def _estimate_rows(
    readouts: Sequence[report_data.CellReadout],
    text: report_text.AnalysisText,
) -> tuple[list[str], list[list[str]]]:
  """(column headers, rows) of the analyst estimates table, a row per metric."""
  multi = len(readouts) > 1
  rows: list[list[str]] = []

  def interval(values: Sequence[str]) -> str:
    return f'{values[0]} [{values[1]}, {values[2]}]'

  def bounds(estimate: api.Estimate) -> tuple[float, float, float]:
    return estimate.point_estimate, estimate.lower_bound, estimate.upper_bound

  def amount(value: float) -> str:
    return text.lift(value, signed=False)

  def add(
      r: report_data.CellReadout, name: str, estimate: str, p: str = '—'
  ) -> None:
    rows.append(([r.label] if multi else []) + [name, estimate, p])

  for r in readouts:
    metrics = r.metrics
    p_value = f'{metrics.lift.p_value:.3f}'
    # In value mode the iROAS (= iCPD) row stays first, even when it is not
    # estimable.
    if _shows_efficiency(r) or (
        text.response_is_value and metrics.icpd is not None
    ):
      shown = '— not estimable'
      if r.efficiency is not None and r.significant:
        shown = interval([text.efficiency(v) for v in r.efficiency])
      add(r, text.words.efficiency_metric, shown, p_value)
    add(r, f'Incremental {text.kpi}', interval(
        [amount(v) for v in bounds(metrics.lift)]
    ), p_value)
    pct = metrics.percent_lift
    add(r, 'Lift', interval(
        [report_text.format_percent(v, 2) for v in bounds(pct)]
    ), f'{pct.p_value:.3f}')
    icpd = metrics.icpd
    if icpd is not None and not text.response_is_value:
      point, low, high = bounds(icpd)
      shown = '— not estimable'
      if report_data.icpd_usable(icpd):
        shown = interval([_icpd_text(v) for v in (point, *sorted((low, high)))])
      # 'iCPA = 1 / iCPD' only helps next to an estimated iCPA.
      name = text.words.icpd_metric_no_icpa
      if r.efficiency is not None and r.significant:
        name = text.words.icpd_metric
      add(r, name, shown, f'{icpd.p_value:.3f}')
    if r.spend is not None:
      terms = report_text.spend_terms(r.check.experiment_type)
      add(r, terms.label, text.short(abs(r.spend)))
    add(r, f'Observed {text.kpi} (treatment geos)',
        amount(r.observed_total))
    add(r, f'Counterfactual {text.kpi}', amount(r.counterfactual_total))
    bau = _bau_spend(metrics)
    if bau is not None:
      add(r, _BAU_LABEL, text.short(bau))
  columns = (['Cell'] if multi else []) + ['Metric', 'Estimate', 'p-value']
  return columns, rows


def _icpd_text(value: float) -> str:
  """An iCPD to 3 significant digits as in v3 ('2.77', '0.0485').

  Small values that would print in scientific notation ('1.23e-05') get
  plain decimals instead ('0.0000123'), values from 1,000 up get whole numbers
  with separators ('1,234'), and non-finite values read '∞' or 'n/a'.

  Args:
    value: The iCPD or one of its bounds.

  Returns:
    The formatted iCPD.
  """
  if not math.isfinite(value):
    return report_text.format_number(value)
  if abs(value) >= 1000:
    return report_text.format_number(value, 0)
  text = f'{value:.3g}'
  if 'e' in text:
    # icpd_digits() keeps the first significant digit; two more give three.
    return report_text.format_number(value, report_text.icpd_digits(value) + 2)
  return text


_BAU_LABEL = 'Estimated BAU spend (treatment + control geos)'


def _bau_spend(metrics: api.AnalysisMetrics) -> float | None:
  """Estimated business-as-usual spend of the cell's arms, if reported."""
  descriptive = metrics.descriptive_metrics
  return None if descriptive is None else descriptive.estimated_bau_spend


def _estimates_csv(
    readouts: Sequence[report_data.CellReadout], response_is_value: bool
) -> str:
  """Raw, unrounded estimates for the CSV download, a row per metric.

  Rows follow the estimates table: the efficiency row is 'icpa' (or 'iroas'
  in value mode, which replaces 'icpd'), and a non-usable iCPD is left out.
  Non-finite values (e.g. an unbounded CI side) are left blank.

  Args:
    readouts: Readout of each cell.
    response_is_value: Whether conversions are monetary value.

  Returns:
    The CSV text.
  """
  columns = ['cell', 'metric', 'estimate', 'lower', 'upper', 'p_value']
  rows = []

  def add(r, metric, *values):
    values = [
        v if v is None or math.isfinite(v) else None for v in values
    ]
    rows.append(dict(zip(columns, (r.label, metric, *values))))

  for r in readouts:
    m = r.metrics
    if r.efficiency is not None and r.significant:
      add(r, 'iroas' if response_is_value else 'icpa', *r.efficiency,
          m.lift.p_value)
    estimates: list[tuple[str, api.Estimate | None]] = [
        ('incremental', m.lift), ('lift', m.percent_lift)
    ]
    if not response_is_value and report_data.icpd_usable(m.icpd):
      estimates.append(('icpd', m.icpd))
    for name, e in estimates:
      if e is not None:
        add(r, name, e.point_estimate, e.lower_bound, e.upper_bound,
            e.p_value)
    if r.spend is not None:
      add(r, 'implied_spend', abs(r.spend))
    add(r, 'observed_total', r.observed_total)
    add(r, 'counterfactual_total', r.counterfactual_total)
    if (bau := _bau_spend(m)) is not None:
      add(r, 'estimated_bau_spend', bau)
  return formatter.to_csv(rows, columns)


def executive_summary_card(
    result: api.AnalysisResult,
    readouts: Sequence[report_data.CellReadout] | None = None,
    *,
    text: report_text.AnalysisText | None = None,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 1 (`Executive summary`) of the analysis readout.

  Args:
    result: Output of `geox.analyze(...)`.
    readouts: Readout of each cell, from `report_data.cell_readouts`
      (default: computed from `result`, without spend checks).
    text: Number formats and wording of the readout (default: conversions,
      no currency symbol). Its `period_unit` is set from the result (days or
      weeks), so period counts and units always match.

  Returns:
    `(card_spec, blocks)` ready for `BaseSummarizer._render_html(...)`.

  Raises:
    ValueError: If `readouts` is empty.
  """
  window = report_data.analysis_window(result)
  period_unit = 'week' if window.is_weekly else 'day'
  if text is None:
    text = report_text.AnalysisText(period_unit=period_unit)
  elif text.period_unit != period_unit:
    text = dataclasses.replace(text, period_unit=period_unit)
  if readouts is None:
    readouts = report_data.cell_readouts(
        result, response_is_value=text.response_is_value
    )
  if not readouts:
    raise ValueError('executive_summary_card() needs at least one readout.')
  # Last calendar day of the planned test (weekly periods end 6 days after
  # their date).
  planned_last = window.start + datetime.timedelta(days=window.planned_days - 1)
  level = report_data.confidence_level(result)
  v = report_data.Verdict
  multi = len(readouts) > 1
  cells = [_cell_result(r) for r in readouts]
  # The most cautious cell verdict wins.
  verdicts = {r.verdict for r in readouts}
  overall = next(
      (c for c in (v.TOO_EARLY, v.NEEDS_REVIEW) if c in verdicts),
      v.YES if verdicts <= {v.YES} else v.NO,
  )
  title, body = text.banner(
      cells, level, (window.test_days, window.planned_days), planned_last,
  )
  # A spend anomaly needs a look before acting on the result.
  tone = _RESULT_TONE[overall]
  if overall != v.TOO_EARLY and any(c.anomaly for c in cells):
    tone = _RESULT_TONE[v.NEEDS_REVIEW]
  blocks: list[formatter.Spec] = [
      formatter.CalloutSpec(
          body,
          title=title,
          tone=tone,
          links=[('Learn more', report_text.DOCS_INTRO_TO_ANALYSIS)],
      ),
  ]
  for r in readouts:
    blocks.extend(_tiles(r, text, level, multi, window))
  if not window.complete:
    blocks.append(formatter.CalloutSpec(
        text.incomplete_note(
            min(window.observed_periods, window.planned_periods),
            window.planned_periods, planned_last,
        ),
        tone='info',
    ))
  # The callout title carries the bold 'iCPA' (style.css shows it inline).
  if any(_shows_efficiency(r) for r in readouts):
    label, _, formula = text.formula(
        None if multi else readouts[0].check.experiment_type
    ).partition(' ')
    blocks.append(formatter.CalloutSpec(formula, title=label, tone='info'))
  icons = {True: '✓', False: '⚠', None: 'ℹ'}
  check_status: dict[bool | None, formatter.CheckStatus] = {
      True: 'pass', False: 'warn', None: 'info'
  }
  statuses = [r.check.status for r in readouts]
  if False in statuses:
    icon = icons[False]
  else:
    icon = icons[True] if all(statuses) else icons[None]
  checks = []
  for r in readouts:
    first, *rest = text.execution_lines(
        r.check.experiment_type,
        r.check.has_spend,
        (r.check.treatment_change, r.check.control_change),
        r.check.planned_change,
        r.check.issue_geos,
    )
    prefix = f'{r.label}: ' if multi else ''
    checks += [formatter.CheckSpec(check_status[r.check.status], line)
               for line in (prefix + first, *rest)]
  blocks.append(formatter.SectionSpec(
      f'{icon} {report_text.EXECUTION_TITLE}', checks=checks
  ))
  # A small note under the spend lines (style.css joins it to their box).
  if any(r.check.has_spend and r.check.planned_change is None
         for r in readouts):
    blocks.append(
        formatter.TextSpec(report_text.UNVERIFIED_SPEND_NOTE, detail=True)
    )
  columns, rows = _estimate_rows(readouts, text)
  blocks.append(formatter.TableSpec(
      id='',
      title=f'Estimates ({level:.0%} CI in brackets)',
      column_headers=columns,
      row_values=rows,
      description=report_text.ESTIMATES_NOTE,
      collapsed_summary=report_text.ESTIMATES_TOGGLE,
      report_view='full_only',
  ))
  blocks.append(formatter.ButtonsSpec(
      [formatter.Button(
          'Download CSV',
          _estimates_csv(readouts, text.response_is_value),
          'geox_estimates.csv',
      )],
      report_view='full_only',
  ))
  # One cell per row: side by side, two cells' totals did not fit.
  for r, cell in zip(readouts, cells):
    totals = (r.observed_total, r.counterfactual_total)
    if not all(math.isfinite(t) for t in totals):
      continue
    chart = analysis_charts.effect_totals_chart(
        result, r.cell, response_is_value=text.response_is_value,
        currency_symbol=text.currency_symbol,
    )
    if chart is None:
      continue
    framing = charts.Framing(
        text.totals_title(r.label if multi else None),
        reading_guide=text.totals_guide(r.check.experiment_type),
        takeaway=text.totals_takeaway(cell, totals, r.metrics.lift, level),
    )
    blocks.append(
        summarizer_base.chart_spec(f'effect-{r.cell}', chart, framing)
    )
    if r.split is not None:
      split = r.split
      note = text.cooldown_note(
          (split.test_effect, split.test_lower, split.test_upper),
          split.cooldown_effect,
          (window.planned_periods, window.cooldown_periods),
          report_text.date_range(window.cooldown_start, window.cooldown_end),
          level,
      )
      blocks.append(
          formatter.TextSpec(f'{r.label}: {note}' if multi else note)
      )
  split = report_data.geo_split(result.analysis_config.design)
  objective = text.test_objective(
      [r.check.experiment_type for r in readouts],
      (split.n_treatment, split.n_control),
      window.start,
      (window.test_days, window.planned_days),
      window.cooldown_periods * window.interval_days,
  )
  return (
      formatter.CardSpec(
          'executive', report_text.EXECUTIVE_SUMMARY_TITLE, subtitle=objective
      ),
      tuple(blocks),
  )


# How far observed − counterfactual may differ from the effect estimate
# before the equation strip is left out (it would not add up).
_EQUATION_REL_TOL = 0.005


def _density_spec(
    chart_id: str,
    text: report_text.AnalysisText,
    kind: report_text.DensityKind,
    estimate: api.Estimate,
    *,
    level: float,
    label: str | None,
    mentions_icpa: bool,
) -> formatter.ChartSpec | None:
  """One likelihood chart (iCPA, iCPD/iROAS or lift) as a `ChartSpec`."""
  # As in Card 4: the target iCPA, or the target iROAS (1 / target iCPA).
  target = text.target_cpic
  if target is not None and text.response_is_value:
    target = 1 / target
  point, low, high = (
      estimate.point_estimate, estimate.lower_bound, estimate.upper_bound
  )
  low, high = sorted((low, high))
  if kind == 'icpa':
    if not low > 0:
      return None
    shown = (1 / point, 1 / high, 1 / low)
    value_format, line_target = ',.2f', target
  elif kind == 'lift':
    shown, value_format, line_target = (point, low, high), '.1%', None
  elif text.response_is_value:
    shown, value_format, line_target = (point, low, high), ',.2f', target
  else:
    # As many decimals as the takeaway, so small iCPDs do not read 0.000.
    shown = (point, low, high)
    value_format = f',.{report_text.icpd_digits(point)}f'
    line_target = 1 / target if target else None
  chart = analysis_charts.density_chart(
      estimate,
      level=level,
      x_title=text.density_x_title(kind),
      value_format=value_format,
      reciprocal=kind == 'icpa',
      target=line_target,
  )
  framing = charts.Framing(
      text.density_title(kind, label),
      reading_guide=text.density_guide(kind, level, mentions_icpa),
      takeaway=text.density_takeaway(kind, shown, level),
  )
  return summarizer_base.chart_spec(chart_id, chart, framing)


def detailed_results_card(
    result: api.AnalysisResult,
    readouts: Sequence[report_data.CellReadout] | None = None,
    *,
    text: report_text.AnalysisText | None = None,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]] | None:
  """Builds Card 2 (`Detailed results`) of the analysis readout.

  Args:
    result: Output of `geox.analyze(...)`.
    readouts: Readout of each cell, from `report_data.cell_readouts`
      (default: computed from `result`, without spend checks).
    text: Number formats and wording of the readout (default: conversions,
      no currency symbol).

  Returns:
    `(card_spec, blocks)` ready for `BaseSummarizer._render_html(...)`, or
    `None` when no cell has an equation or plottable chart.

  Raises:
    ValueError: If `readouts` is empty.
  """
  if text is None:
    window = report_data.analysis_window(result)
    text = report_text.AnalysisText(
        period_unit='week' if window.is_weekly else 'day'
    )
  if readouts is None:
    readouts = report_data.cell_readouts(
        result, response_is_value=text.response_is_value
    )
  if not readouts:
    raise ValueError('detailed_results_card() needs at least one readout.')
  level = report_data.confidence_level(result)
  multi = len(readouts) > 1
  blocks: list[formatter.Spec] = [
      formatter.TextSpec(report_text.DETAILS_INTRO.format(level))
  ]
  for r in readouts:
    metrics = r.metrics
    label = r.label if multi else None
    totals = (r.observed_total, r.counterfactual_total)
    go_dark = r.check.experiment_type == api.ExperimentType.GO_DARK
    difference = totals[1] - totals[0] if go_dark else totals[0] - totals[1]
    # As in Card 1, no equation without finite window totals; nor when days
    # left out of the totals make them disagree with the effect estimate.
    if all(math.isfinite(t) for t in totals) and math.isclose(
        difference, metrics.lift.point_estimate,
        rel_tol=_EQUATION_REL_TOL, abs_tol=0.5,
    ):
      blocks.append(formatter.SectionSpec(
          paragraphs=[formatter.ParagraphSpec(
              text.equation(
                  r.check.experiment_type, totals, metrics.lift, level
              ),
              label=label,
          )],
          css_class='geox-equation',
      ))
    usable = report_data.icpd_usable(metrics.icpd)
    kinds: list[tuple[report_text.DensityKind, api.Estimate]] = []
    # The lift when the effect is not significant or there is no usable
    # iCPD; otherwise the iCPA (count mode). The iCPD (iROAS) whenever usable,
    # as in v3.
    if not r.significant or not usable:
      kinds.append(('lift', metrics.percent_lift))
    elif not text.response_is_value and metrics.icpd is not None:
      kinds.append(('icpa', metrics.icpd))
    if usable and metrics.icpd is not None:
      kinds.append(('icpd', metrics.icpd))
    specs = [
        _density_spec(
            f'{kind}-{r.cell}', text, kind, estimate, level=level,
            label=label, mentions_icpa=usable and not text.response_is_value,
        )
        for kind, estimate in kinds
    ]
    row = [spec for spec in specs if spec is not None]
    # A single chart takes half the card, as in Cards 3 and 4.
    if len(row) == 1:
      blocks.append(dataclasses.replace(row[0], css_class='geox-half-chart'))
    elif row:
      blocks.append(formatter.RowSpec(row))
  if len(blocks) == 1:
    return None
  return (
      formatter.CardSpec(
          'results', report_text.DETAILS_TITLE, report_view='full_only'
      ),
      tuple(blocks),
  )
