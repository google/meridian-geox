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
import math

from meridian_geox import api
from meridian_geox import util
from meridian_geox.visualizations import analysis_charts
from meridian_geox.visualizations import charts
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
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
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
    `(card_spec, blocks)` ready for `formatter.create_card_html`.

  Raises:
    ValueError: If `result.results` is empty.
  """
  if not result.results:
    raise ValueError('result must contain non-empty results.')

  window = report_data.analysis_window(result)
  level = report_data.confidence_level(result)
  checks_by_cell = {
      check.cell: check
      for check in report_data.execution_checks(result, data, geo_metadata)
  }
  text = report_text.AnalysisText(
      response_is_value=response_is_value,
      currency_symbol=currency_symbol,
      period_unit=window.period_unit,
  )
  cells = sorted(result.results, key=util.cell_id_from_cell_name)
  multi = len(cells) > 1
  cooldown = window.cooldown_days > 0
  cooldown_end = window.start + pd.Timedelta(days=window.observed_days - 1)
  cooldown_dates = (
      report_text.date_range(window.cooldown_start, cooldown_end)
      if cooldown
      else ''
  )

  cooldown_notes: list[str] = []
  chart_rows: list[formatter.Spec] = []
  spend_specs: list[formatter.ChartSpec] = []
  spend_warnings: list[formatter.CalloutSpec] = []

  for cell in cells:
    metrics = result.results[cell]
    check = checks_by_cell.get(cell)
    label = check.label if check is not None else cell
    suffix = f' — {label}' if multi else ''
    experiment_type = (
        check.experiment_type
        if check is not None
        else api.ExperimentType.HOLDBACK
    )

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

    gap = report_data.daily_gap(metrics, window)
    analysed_periods = (
        gap.periods if gap is not None else window.observed_periods
    )
    observed_total, counterfactual_total = report_data.window_totals(
        metrics, window
    )
    fit_takeaway = None
    if math.isfinite(observed_total) and math.isfinite(counterfactual_total):
      fit_takeaway = text.fit_takeaway(
          experiment_type,
          observed_total,
          counterfactual_total,
          analysed_periods,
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
            report_text.gap_title(window.period_unit) + suffix,
            reading_guide=text.gap_guide(experiment_type),
            takeaway=gap_takeaway,
        ),
        report_view=report_view,
    )
    cell_row = [spec for spec in (fit_spec, gap_spec) if spec is not None]
    if cell_row:
      chart_rows.append(formatter.RowSpec(cell_row, report_view=report_view))

    if data is not None and check is not None and check.has_spend:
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
