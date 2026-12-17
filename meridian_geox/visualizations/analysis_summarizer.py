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

"""HTML report summarizer for GeoX experiment analysis outputs."""

from collections.abc import Mapping
import datetime

from meridian_geox import api
from meridian_geox.visualizations import analysis_cards
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter
import pandas as pd


class AnalysisSummarizer(summarizer_base.BaseSummarizer):
  """Renders a self-contained HTML readout for an `AnalysisResult`.

  Attributes:
    _currency_symbol: Currency prefix applied to monetary amounts.
  """

  def __init__(
      self,
      *,
      geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
      map_config: maps.MapConfig | None = None,
      currency_symbol: str = '',
  ) -> None:
    """Initializes the analysis report summarizer.

    Args:
      geo_metadata: Optional `{location: geo_name}` mapping or DataFrame.
      map_config: Optional polygon map configuration (`map_config_from_table`).
      currency_symbol: Optional currency prefix (e.g. `'$'`, `'€'`).
    """
    super().__init__(geo_metadata=geo_metadata, map_config=map_config)
    self._currency_symbol = currency_symbol

  def _header_chips(
      self, result: api.AnalysisResult
  ) -> list[formatter.ChipSpec]:
    """Builds the header chips: status, region, test window, split, alpha."""
    design = result.analysis_config.design
    window = report_data.analysis_window(result)
    level = report_data.confidence_level(result)
    split = report_data.geo_split(design)
    unit = 'week' if window.is_weekly else 'day'
    done = min(window.observed_periods, window.planned_periods)
    chips = [
        formatter.ChipSpec(
            'Status',
            'Test window complete'
            if window.complete
            else f'In progress ({unit} {done} of {window.planned_periods})',
        )
    ]
    if (region_chip := self._region_chip(design)) is not None:
      chips.append(region_chip)
    test_last = window.start + datetime.timedelta(days=window.test_days - 1)
    test = report_text.date_range(window.start, test_last)
    duration = report_text.duration_label(
        window.test_days, is_weekly=window.is_weekly
    )
    chips.append(formatter.ChipSpec('Test', f'{test} ({duration})'))
    if window.has_cooldown:
      chips.append(formatter.ChipSpec(
          'Cooldown',
          report_text.date_range(window.cooldown_start, window.cooldown_end),
      ))
    chips.append(formatter.ChipSpec(
        'Regions split',
        f'{split.n_treatment} treatment, {split.n_control} control,'
        f' {split.n_excluded} excluded',
    ))
    chips.append(self._experiment_type_chip(design))
    chips.append(
        formatter.ChipSpec('Alpha', f'{1 - level:g} · {level:.0%} CIs')
    )
    return chips

  def summarize(
      self,
      analysis_result: api.AnalysisResult,
      *,
      data: pd.DataFrame | None = None,
      response_is_value: bool = False,
      target_cpic: float | None = None,
  ) -> str:
    """Renders an interactive HTML readout for `analysis_result`.

    The readout has five cards: Executive summary, Detailed results, Observed
    vs. counterfactual, Cumulative effect, and Regions split. Cards with
    nothing to plot are left out.

    Args:
      analysis_result: Output of `geox.analyze(...)`.
      data: Optional analysis input data; its spend columns enable the observed
        spend lines and spend pacing, and its pretest conversions fill the
        Regions split legends. Column names are matched case-insensitively (by
        `report_data.execution_checks`).
      response_is_value: Treat conversions as monetary value.
      target_cpic: Optional positive target cost per incremental conversion
        (CpIC). The report shows it as the target iCPD `1 / target_cpic`, so a
        target of 2.0 incremental conversions (or value) per unit of spend is
        `target_cpic=0.5`. Unlike DesignSummarizer, the design's default
        target is not filled in.

    Returns:
      Self-contained HTML document string.

    Raises:
      ValueError: If `analysis_result` has no results, or `target_cpic` is not
        a finite positive number with a finite reciprocal.
    """
    if not analysis_result.results:
      raise ValueError('analysis_result must contain non-empty results.')
    window = report_data.analysis_window(analysis_result)
    # Same checks as Card 4; no design default is filled in.
    validated_cpic = (
        None
        if target_cpic is None
        else report_data.validate_target_cpic(target_cpic)
    )
    text = report_text.AnalysisText(
        response_is_value,
        self._currency_symbol,
        period_unit='week' if window.is_weekly else 'day',
        target_cpic=validated_cpic,
    )
    readouts = report_data.cell_readouts(
        analysis_result, data, self._geo_metadata
    )
    return self._render_html(
        title=report_text.ANALYSIS_REPORT_TITLE,
        # The test objective heads the Executive summary instead.
        subtitle='',
        chips=self._header_chips(analysis_result),
        cards=[
            analysis_cards.executive_summary_card(
                analysis_result, readouts, text=text
            ),
            analysis_cards.detailed_results_card(
                analysis_result, readouts, text=text
            ),
            analysis_cards.observed_counterfactual_card(
                analysis_result,
                data=data,
                geo_metadata=self._geo_metadata,
                response_is_value=response_is_value,
                currency_symbol=self._currency_symbol,
            ),
            analysis_cards.cumulative_effect_card(
                analysis_result,
                # `{}` keeps Card 4 from falling back to the design's target.
                target_cpic={} if validated_cpic is None else validated_cpic,
                response_is_value=response_is_value,
                currency_symbol=self._currency_symbol,
            ),
            analysis_cards.regions_split_card(
                analysis_result,
                data=data,
                geo_metadata=self._geo_metadata,
                map_config=self._map_config,
                response_is_value=response_is_value,
                currency_symbol=self._currency_symbol,
            ),
        ],
    )
