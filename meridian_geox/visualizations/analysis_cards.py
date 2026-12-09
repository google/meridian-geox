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

from collections.abc import Mapping
import dataclasses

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
