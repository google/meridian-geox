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

from meridian_geox import api
from meridian_geox.visualizations import analysis_cards
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter
import pandas as pd


class AnalysisSummarizer(summarizer_base.BaseSummarizer):
  """Renders a self-contained HTML readout for an `AnalysisResult`."""

  def __init__(
      self,
      analysis_result: api.AnalysisResult,
      *,
      geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
      map_config: maps.MapConfig | None = None,
      data: pd.DataFrame | None = None,
      response_is_value: bool = False,
      currency_symbol: str = '',
  ) -> None:
    """Initializes the analysis report summarizer.

    Args:
      analysis_result: Output of `geox.analyze(...)`.
      geo_metadata: Optional `{location: geo_name}` mapping or DataFrame.
      map_config: Optional polygon map configuration.
      data: Optional analysis input data; its spend columns enable the
        observed spend lines.
      response_is_value: Treat conversions as monetary value and lead with
        iROAS instead of iCPA.
      currency_symbol: Optional currency prefix (e.g. `'$'`, `'€'`).

    Raises:
      ValueError: If `analysis_result` has no results.
    """
    if not analysis_result.results:
      raise ValueError('analysis_result must contain non-empty results.')
    super().__init__(geo_metadata=geo_metadata, map_config=map_config)
    self._result = analysis_result
    self._data = data
    self._value = response_is_value
    # The target iCPA is the design's `cost_per_incremental_conversion`.
    self._text = report_text.AnalysisText(
        response_is_value,
        currency_symbol,
        report_data.default_goals(
            analysis_result.analysis_config.design, report_data.DesignGoals()
        ).target_cpic,
    )

  def _header_chips(self) -> list[formatter.ChipSpec]:
    """Builds the header chips: status, region, test window, split, alpha."""
    design = self._result.analysis_config.design
    window = report_data.analysis_window(self._result)
    level = report_data.confidence_level(self._result)
    split = report_data.geo_split(design)
    chips = [
        formatter.ChipSpec(
            'Status',
            'Test window complete'
            if window.complete
            else f'In progress (day {window.test_days} of'
            f' {window.planned_days})',
        )
    ]
    if (region_chip := self._region_chip()) is not None:
      chips.append(region_chip)
    test = report_text.date_range(window.start, window.test_end)
    chips.append(
        formatter.ChipSpec('Test', f'{test} ({window.test_days} days)')
    )
    if window.cooldown_days:
      chips.append(formatter.ChipSpec(
          'Cooldown', report_text.date_range(window.cooldown_start, window.end)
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

  def generate_html(self) -> str:
    """Renders the interactive HTML analysis readout.

    Returns:
      Self-contained HTML document string.
    """
    readouts = report_data.cell_readouts(
        self._result, self._data, self._geo_metadata, self._value
    )
    return self._render_html(
        title=report_text.ANALYSIS_REPORT_TITLE,
        # The test objective heads the Executive summary instead.
        subtitle='',
        chips=self._header_chips(),
        cards=[
            analysis_cards.executive_summary_card(
                self._result,
                readouts,
                text=self._text,
                response_is_value=self._value,
            ),
            analysis_cards.detailed_results_card(
                self._result, readouts, text=self._text
            ),
            analysis_cards.counterfactual_card(
                self._result, readouts, text=self._text, data=self._data
            ),
            analysis_cards.cumulative_card(
                self._result, readouts, text=self._text
            ),
            analysis_cards.regions_card(
                self._result,
                self._geo_assignment_blocks(
                    self._result.analysis_config.design,
                    chart_id='geo-chart',
                    framing=charts.Framing(
                        report_text.MAP_TITLE,
                        reading_guide=report_text.MAP_GUIDE,
                    ),
                    data=self._data,
                ),
            ),
        ],
    )

  def output_analysis_summary(self, filename: str, filepath: str) -> str:
    """Writes the readout to `<filepath>/<filename>`.

    Args:
      filename: Output file name.
      filepath: Output directory.

    Returns:
      The path of the written file.
    """
    return formatter.write_html(self.generate_html(), filename, filepath)

  def to_iframe(self, height: int = 1100) -> str:
    """Returns the readout in an iframe for `display(HTML(...))`.

    Args:
      height: Height of the iframe in pixels.

    Returns:
      The iframe HTML.
    """
    return formatter.iframe(self.generate_html(), height)
