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
import types

import altair as alt
from meridian_geox import api
from meridian_geox.visualizations import analysis_charts
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations.templates import formatter
import pandas as pd


# Banner and verdict tile tone of each verdict.
_RESULT_TONE: Mapping[report_data.Verdict, formatter.Tone] = (
    types.MappingProxyType({
        report_data.Verdict.YES: 'success',
        report_data.Verdict.NO: 'warning',
        report_data.Verdict.TOO_EARLY: 'info',
    })
)


def _goal_tone(value: bool | None) -> formatter.Tone:
  """Maps an optional goal check to a `StatsSpec` tone."""
  if value is None:
    return 'neutral'
  return 'success' if value else 'warning'


def _cell_result(r: report_data.CellReadout) -> report_text.CellResult:
  return report_text.CellResult(
      label=r.label,
      experiment_type=r.check.experiment_type,
      confirmed=r.verdict == report_data.Verdict.YES,
      lift=r.metrics.lift.point_estimate,
      percent_upper=r.metrics.percent_lift.upper_bound,
      efficiency=r.efficiency_value,
      significant=r.significant,
      anomaly=bool(r.check.issue_geos) or r.check.status is False,
  )


def _tiles(
    r: report_data.CellReadout,
    text: report_text.AnalysisText,
    level: float,
    multi: bool,
    window: report_data.AnalysisWindow,
) -> formatter.StatsSectionSpec:
  """Verdict, extra conversions, lift, iCPA and implied spend tiles."""
  cell = _cell_result(r)
  prefix = f'{r.label}: ' if multi else ''
  lift, pct = r.metrics.lift, r.metrics.percent_lift
  title, verdict = text.verdict_tile(
      cell, multi, (window.test_days, window.planned_days)
  )
  extra_detail, lift_detail = text.effect_details(
      cell, window.observed_days
  )

  def percent(value: float) -> str:
    return report_text.format_percent(value, 1)

  def ci(fmt, lower: float, upper: float) -> str:
    return report_text.CI_LINE.format(
        level=level, lower=fmt(lower), upper=fmt(upper)
    )

  tiles = [
      formatter.StatsSpec(
          title,
          r.verdict.value,
          detail=verdict,
          tone=_RESULT_TONE[r.verdict],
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
        prefix + text.efficiency_tile,
        text.efficiency(point),
        note=ci(text.efficiency, lower, upper),
        detail=text.efficiency_detail(point),
        tone=_goal_tone(text.meets_target(point)),
    ))
  elif r.efficiency is not None:
    tiles.append(formatter.StatsSpec(
        prefix + text.efficiency_tile, '—',
        detail=text.efficiency_detail(None),
    ))
  if r.spend is not None:
    terms = report_text.spend_terms(r.check.experiment_type)
    tiles.append(formatter.StatsSpec(
        prefix + f'{terms.label} (implied)',
        text.short(abs(r.spend)),
        detail=report_text.IMPLIED_SPEND_DETAIL,
    ))
  return formatter.StatsSectionSpec(tiles)

def _estimate_rows(
    readouts: Sequence[report_data.CellReadout],
    text: report_text.AnalysisText,
) -> tuple[list[str], list[list[str]]]:
  """Rows of the analyst estimates table, one row per metric.

  Args:
    readouts: Readout of each cell.
    text: Number formats and wording of the readout.

  Returns:
    (column headers, rows).
  """
  multi = len(readouts) > 1
  rows: list[list[str]] = []

  def interval(values: Sequence[str]) -> str:
    return f'{values[0]} [{values[1]}, {values[2]}]'

  def bounds(estimate: api.Estimate) -> tuple[float, float, float]:
    return estimate.point_estimate, estimate.lower_bound, estimate.upper_bound

  def add(
      r: report_data.CellReadout, name: str, estimate: str, p: str = '—'
  ) -> None:
    rows.append(([r.label] if multi else []) + [name, estimate, p])

  for r in readouts:
    metrics = r.metrics
    p_value = f'{metrics.lift.p_value:.3f}'
    if r.efficiency is not None:
      add(r, text.efficiency_metric, interval(
          [text.efficiency(v) for v in r.efficiency]
      ) if r.significant else '— not estimable', p_value)
    add(r, f'Incremental {text.kpi}', interval(
        [report_text.format_number(v) for v in bounds(metrics.lift)]
    ), p_value)
    pct = metrics.percent_lift
    add(r, 'Lift', interval(
        [report_text.format_percent(v, 2) for v in bounds(pct)]
    ), f'{pct.p_value:.3f}')
    icpd = metrics.icpd
    if icpd is not None:
      point, low, high = bounds(icpd)
      shown = '— not estimable'
      if report_data.icpd_usable(icpd):
        shown = interval([f'{v:.3g}' for v in (point, *sorted((low, high)))])
      add(r, report_text.ICPD_METRIC, shown, f'{icpd.p_value:.3f}')
    if r.spend is not None:
      terms = report_text.spend_terms(r.check.experiment_type)
      add(r, terms.label, text.short(abs(r.spend)))
    add(r, f'Observed {text.kpi} (treatment geos)',
        report_text.format_number(r.observed_total))
    add(r, f'Counterfactual {text.kpi}',
        report_text.format_number(r.counterfactual_total))
    descriptive = getattr(metrics, 'descriptive_metrics', None)
    bau = getattr(descriptive, 'estimated_bau_spend', None)
    if bau is not None:
      add(r, 'Estimated BAU spend', text.short(bau))
  columns = (['Cell'] if multi else []) + ['Metric', 'Estimate', 'p-value']
  return columns, rows


def executive_summary_card(
    result: api.AnalysisResult,
    readouts: Sequence[report_data.CellReadout],
    *,
    text: report_text.AnalysisText,
    response_is_value: bool = False,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 1 (`Executive summary`) of the analysis readout.

  Args:
    result: Output of `geox.analyze(...)`.
    readouts: Readout of each cell, from `report_data.cell_readouts`.
    text: Number formats and wording of the readout.
    response_is_value: Whether conversions are monetary value (iROAS).

  Returns:
    `(card_spec, blocks)` ready for `BaseSummarizer._render_html(...)`.
  """
  window = report_data.analysis_window(result)
  level = report_data.confidence_level(result)
  v = report_data.Verdict
  multi = len(readouts) > 1
  cells = [_cell_result(r) for r in readouts]
  # The most cautious cell verdict wins.
  verdicts = {r.verdict for r in readouts}
  if v.TOO_EARLY in verdicts:
    overall = v.TOO_EARLY
  else:
    overall = v.YES if verdicts <= {v.YES} else v.NO
  title, body = text.banner(
      cells, level, (window.test_days, window.planned_days),
      window.planned_end,
  )
  blocks: list[formatter.Spec | None] = [
      formatter.CalloutSpec(
          body,
          title=title,
          tone=_RESULT_TONE[overall],
          links=[('Learn more', report_text.DOCS_INTRO_TO_ANALYSIS)],
      ),
      *(_tiles(r, text, level, multi, window) for r in readouts),
  ]
  if not window.complete:
    blocks.append(formatter.CalloutSpec(
        report_text.INCOMPLETE_NOTE.format(
            window.test_days, window.planned_days, window.planned_end
        ),
        tone='info',
    ))
  blocks.append(formatter.CalloutSpec(text.formula, tone='info'))
  icons = {True: '✓', False: '⚠', None: 'ℹ'}
  statuses = [r.check.status for r in readouts]
  if False in statuses:
    icon = icons[False]
  else:
    icon = icons[True] if all(statuses) else icons[None]
  execution_title, lines = text.execution_callout(
      icon,
      [
          (f'{r.label}: {icons[r.check.status]} ' if multi else '',
           text.execution_lines(
               r.check.experiment_type,
               r.check.has_spend,
               (r.check.treatment_change, r.check.control_change),
               r.check.planned_change,
               r.check.issue_geos,
           ))
          for r in readouts
      ],
      any(r.check.has_spend and r.check.planned_change is None
          for r in readouts),
  )
  blocks.append(formatter.SectionSpec(
      execution_title,
      paragraphs=[formatter.ParagraphSpec(line) for line in lines],
  ))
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
          formatter.to_csv([dict(zip(columns, row)) for row in rows],
                           columns),
          'geox_estimates.csv',
      )],
      report_view='full_only',
  ))
  labels = {r.cell: r.label for r in readouts}
  # One cell per row: side by side, two cells' totals did not fit.
  for r, cell in zip(readouts, cells):
    chart_title, guide, takeaway = text.totals_framing(
        cell, multi, (r.observed_total, r.counterfactual_total),
        r.metrics.lift, level,
    )
    framing = charts.Framing(
        chart_title, reading_guide=guide, takeaway=takeaway
    )
    blocks.append(formatter.ChartSpec(
        id=f'effect-{r.cell}',
        chart_json=charts.to_json(
            analysis_charts.effect_totals_chart(result, labels, cell=r.cell),
            framing,
        ),
        description=framing.takeaway,
        reading_guide=framing.reading_guide,
    ))
    if r.split is not None:
      test_effect, cooldown_effect = r.split
      note = text.cooldown_note(
          test_effect,
          cooldown_effect,
          (window.planned_days, window.cooldown_days),
          report_text.date_range(window.cooldown_start, window.end),
          level,
      )
      blocks.append(
          formatter.TextSpec(f'{r.label}: {note}' if multi else note)
      )
  split = report_data.geo_split(result.analysis_config.design)
  objective = report_text.test_objective(
      [r.check.experiment_type for r in readouts],
      (split.n_treatment, split.n_control),
      (window.start, window.planned_end),
      window.test_days,
      window.cooldown_days,
      response_is_value,
  )
  return (
      formatter.CardSpec(
          'executive', report_text.EXECUTIVE_SUMMARY_TITLE, subtitle=objective
      ),
      tuple(b for b in blocks if b is not None),
  )


def _density_spec(
    chart_id: str,
    text: report_text.AnalysisText,
    kind: str,
    estimate: api.Estimate,
    *,
    level: float,
    label: str | None,
) -> formatter.ChartSpec | None:
  """One likelihood chart (iCPA, iCPD/iROAS or lift) as a `ChartSpec`."""
  target = text.target_cpic if not text.response_is_value else None
  point, low, high = (
      estimate.point_estimate, estimate.lower_bound, estimate.upper_bound
  )
  low, high = sorted((low, high))
  if kind == 'icpa':
    shown = (1 / point, 1 / high, 1 / low) if low > 0 else None
    value_format, line_target = ',.2f', target
  elif kind == 'lift':
    shown, value_format, line_target = (point, low, high), '.1%', None
  else:
    shown = (point, low, high)
    value_format = ',.3f'
    line_target = 1 / target if target else None
  if shown is None:
    return None
  title, x_title, guide, takeaway = text.density_framing(
      kind, shown, level, label
  )
  chart = analysis_charts.density_chart(
      estimate,
      level=level,
      x_title=x_title,
      value_format=value_format,
      reciprocal=kind == 'icpa',
      target=line_target,
  )
  if chart is None:
    return None
  framing = charts.Framing(title, reading_guide=guide, takeaway=takeaway)
  return formatter.ChartSpec(
      id=chart_id,
      chart_json=charts.to_json(chart, framing),
      description=framing.takeaway,
      reading_guide=framing.reading_guide,
  )


def detailed_results_card(
    result: api.AnalysisResult,
    readouts: Sequence[report_data.CellReadout],
    *,
    text: report_text.AnalysisText,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 2 (`Detailed results`) of the analysis readout.

  Args:
    result: Output of `geox.analyze(...)`.
    readouts: Readout of each cell, from `report_data.cell_readouts`.
    text: Number formats and wording of the readout.

  Returns:
    `(card_spec, blocks)` ready for `BaseSummarizer._render_html(...)`.
  """
  level = report_data.confidence_level(result)
  multi = len(readouts) > 1
  blocks: list[formatter.Spec] = [
      formatter.TextSpec(report_text.DETAILS_INTRO.format(level))
  ]
  for r in readouts:
    metrics = r.metrics
    blocks.append(formatter.SectionSpec(paragraphs=[formatter.ParagraphSpec(
        text.equation(
            r.check.experiment_type,
            (r.observed_total, r.counterfactual_total),
            metrics.lift,
            level,
        ),
        label=r.label if multi else None,
    )]))
    label = r.label if multi else None
    usable = metrics.icpd is not None and report_data.icpd_usable(metrics.icpd)
    kinds = []
    if not r.significant:
      kinds.append(('lift', metrics.percent_lift))
    elif usable and not text.response_is_value:
      kinds.append(('icpa', metrics.icpd))
    if usable and metrics.icpd is not None:
      kinds.append(('icpd', metrics.icpd))
    row = [
        _density_spec(
            f'{kind}-{r.cell}', text, kind, estimate, level=level, label=label
        )
        for kind, estimate in kinds
    ]
    blocks.append(formatter.RowSpec(row))
  return (
      formatter.CardSpec(
          'results', report_text.DETAILS_TITLE, report_view='full_only'
      ),
      tuple(blocks),
  )


def _chart_spec(
    chart_id: str, chart: alt.TopLevelMixin | None, framing: charts.Framing
) -> formatter.ChartSpec | None:
  """A chart and its framing as a `ChartSpec` (None without a chart)."""
  if chart is None:
    return None
  return formatter.ChartSpec(
      id=chart_id,
      chart_json=charts.to_json(chart, framing),
      description=framing.takeaway,
      reading_guide=framing.reading_guide,
  )


def counterfactual_card(
    result: api.AnalysisResult,
    readouts: Sequence[report_data.CellReadout],
    *,
    text: report_text.AnalysisText,
    data: pd.DataFrame | None = None,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 3 (`Observed vs. counterfactual`) of the analysis readout.

  Args:
    result: Output of `geox.analyze(...)`.
    readouts: Readout of each cell, from `report_data.cell_readouts`.
    text: Number formats and wording of the readout.
    data: Optional analysis input data; its spend columns add spend pacing.

  Returns:
    `(card_spec, blocks)` ready for `BaseSummarizer._render_html(...)`.
  """
  window = report_data.analysis_window(result)
  cooldown = bool(window.cooldown_days)
  blocks: list[formatter.Spec] = [formatter.CalloutSpec(
      text.counterfactual_intro(cooldown, data is not None), tone='neutral'
  )]
  multi = len(readouts) > 1
  for r in readouts:
    suffix = f' — {r.label}' if multi else ''
    et = r.check.experiment_type
    gap = report_data.daily_gap(r.metrics, window)
    # Side by side, as in the v3 layout: the fit, the daily gap and spend.
    row = [
        _chart_spec(
            f'counterfactual-{r.cell}',
            analysis_charts.observed_counterfactual_chart(
                r.metrics, window, r.label
            ),
            charts.Framing(
                report_text.fit_title(et) + suffix,
                reading_guide=text.fit_guide(cooldown),
                takeaway=text.equation_text(
                    r.label, et, r.observed_total, r.counterfactual_total
                ),
            ),
        ),
        _chart_spec(
            f'pacing-gap-{r.cell}',
            analysis_charts.pointwise_chart(r.metrics, window),
            charts.Framing(
                report_text.GAP_TITLE + suffix,
                reading_guide=text.gap_guide(et),
                takeaway=None if gap is None else text.gap_takeaway(
                    gap.mean, gap.days, gap.days_above_zero
                ),
            ),
        ),
    ]
    if data is not None:
      check = r.check
      row.append(_chart_spec(
          f'pacing-{r.cell}',
          analysis_charts.spend_pacing_chart(
              report_data.daily_spend_by_group(result, data, r.cell),
              window,
              [r.label],
              check.planned_change,
          ),
          charts.Framing(
              report_text.SPEND_PACING_TITLE + suffix,
              reading_guide=report_text.SPEND_PACING_GUIDE,
              takeaway=' '.join(text.execution_lines(
                  check.experiment_type,
                  check.has_spend,
                  (check.treatment_change, check.control_change),
                  check.planned_change,
                  check.issue_geos,
              )),
          ),
      ))
    blocks.append(formatter.RowSpec(row))
  return (
      formatter.CardSpec('counterfactual', report_text.COUNTERFACTUAL_TITLE),
      tuple(blocks),
  )


def cumulative_card(
    result: api.AnalysisResult,
    readouts: Sequence[report_data.CellReadout],
    *,
    text: report_text.AnalysisText,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 4 (`Cumulative effect`) of the analysis readout.

  Args:
    result: Output of `geox.analyze(...)`.
    readouts: Readout of each cell, from `report_data.cell_readouts`.
    text: Number formats and wording of the readout.

  Returns:
    `(card_spec, blocks)` ready for `BaseSummarizer._render_html(...)`.
  """
  window = report_data.analysis_window(result)
  level = report_data.confidence_level(result)
  blocks: list[formatter.Spec] = []
  for r in readouts:
    blocks.append(formatter.RowSpec([
        _chart_spec(
            f'cumulative-{r.cell}',
            analysis_charts.cumulative_chart(r.metrics, window),
            charts.Framing(
                f'{r.label} · cumulative extra {text.kpi}',
                reading_guide=report_text.CUMULATIVE_GUIDE,
                takeaway=text.cumulative_takeaway(
                    window.end, r.metrics.lift, level
                ),
            ),
        ),
        _chart_spec(
            f'cumulative-icpd-{r.cell}',
            analysis_charts.cumulative_icpd_chart(r.metrics, window),
            charts.Framing(
                f'{r.label} · cumulative iCPD',
                reading_guide=report_text.CUMULATIVE_ICPD_GUIDE,
            ),
        ),
    ]))
  return (
      formatter.CardSpec(
          'cumulative', report_text.CUMULATIVE_TITLE, report_view='full_only'
      ),
      tuple(blocks),
  )


def regions_card(
    result: api.AnalysisResult,
    geo_blocks: Sequence[formatter.Spec],
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 5 (`Regions split`) of the analysis readout.

  Args:
    result: Output of `geox.analyze(...)`.
    geo_blocks: Geo-assignment map (or setup note) and legend blocks, from
      `BaseSummarizer._geo_assignment_blocks`.

  Returns:
    `(card_spec, blocks)` ready for `BaseSummarizer._render_html(...)`.
  """
  design = result.analysis_config.design
  quality = result.quality_check_result
  outliers = sorted(quality.outlier_dates) if quality else []
  dates = sorted(design.excluded_dates or ())
  blocks: list[formatter.Spec] = [
      formatter.CalloutSpec(report_text.POOLED_EFFECT_NOTE, tone='neutral')
  ]
  if outliers:
    blocks.append(formatter.CalloutSpec(
        'Outlier dates flagged by analysis data quality checks: '
        + report_text.date_list(outliers),
        tone='warning',
    ))
  if dates:
    blocks.append(formatter.CalloutSpec(
        'Excluded dates: ' + report_text.date_list(dates), tone='info'
    ))
  blocks.extend(geo_blocks)
  return (
      formatter.CardSpec('regions', report_text.REGIONS_TITLE), tuple(blocks)
  )
