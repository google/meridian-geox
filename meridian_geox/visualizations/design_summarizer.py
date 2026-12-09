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

"""HTML report summarizer for GeoX experiment design outputs."""

from collections.abc import Mapping
import datetime

from meridian_geox import api
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import design_cards
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter
import pandas as pd


class DesignSummarizer(summarizer_base.BaseSummarizer):
  """Renders a self-contained HTML summary report for a `DesignSet`.

  Attributes:
    _currency_symbol: Currency prefix applied to monetary amounts.
    _targeting_index: Pre-indexed targeting map for Card 5 Targeting CSV
      exports.
  """

  def __init__(
      self,
      *,
      geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
      map_config: maps.MapConfig | None = None,
      currency_symbol: str = '',
      targeting_map: pd.DataFrame | None = None,
  ) -> None:
    """Initializes the design report summarizer.

    Args:
      geo_metadata: Optional `{location: geo_name}` mapping or DataFrame.
      map_config: Optional polygon map configuration (`map_config_from_table`).
      currency_symbol: Optional currency prefix (e.g. `'$'`, `'€'`).
      targeting_map: Optional DataFrame mapping `location` to ad-platform target
        rows (e.g. postal codes) for per-candidate Targeting CSV exports.
    """
    super().__init__(geo_metadata=geo_metadata, map_config=map_config)
    self._currency_symbol = currency_symbol
    self._targeting_index = report_data.index_targeting_map(targeting_map)

  def _header_chips(
      self,
      design: api.Design,
      summary: report_data.CandidateSummary,
      goals: report_data.DesignGoals,
  ) -> list[formatter.ChipSpec]:
    """Builds the header metadata chips for the recommended candidate."""
    chips: list[formatter.ChipSpec] = []
    if (region_chip := self._region_chip(design)) is not None:
      chips.append(region_chip)
    if (pretest := report_data.pretest_window(design)) is not None:
      chips.append(
          formatter.ChipSpec('Pretest', report_text.date_range(*pretest))
      )
    config = design.design_config
    if config is not None:
      chips.append(
          formatter.ChipSpec(
              'Duration',
              report_text.duration_label(
                  config.experiment_duration.days,
                  is_weekly=report_data.is_weekly_design(design),
              ),
          )
      )
    chips.append(self._experiment_type_chip(design))
    if config is not None:
      chips.append(
          formatter.ChipSpec(
              'Method',
              report_text.method_summary(
                  config.methodology, config.geo_assignment_rule
              ),
          )
      )
    if len(summary.cells) > 1:
      chips.append(formatter.ChipSpec('Cells', str(len(summary.cells))))
    goals_value = report_text.goals_chip_value(
        target_mde=goals.target_mde,
        target_budget=goals.target_budget,
        target_cpic=goals.explicit_target_cpic,
        currency_symbol=self._currency_symbol,
    )
    if goals_value:
      chips.append(formatter.ChipSpec('Goals', goals_value))
    return chips

  def summarize(
      self,
      design_set: api.DesignSet,
      *,
      target_mde: float | None = None,
      target_budget: float | None = None,
      target_cpic: float | None = None,
      test_start: datetime.date | pd.Timestamp | str | None = None,
      ramp_days: int = 0,
      cooldown_days: int = 0,
  ) -> str:
    """Renders an interactive HTML design report for `design_set`.

    Unset `target_budget` and `target_cpic` goals default from the first
    candidate in `design_set.design_metrics`.

    Args:
      design_set: Ranked candidate designs returned by `run_design`.
      target_mde: Optional relative MDE goal in `(0, 1)`.
      target_budget: Optional positive budget goal for holdback cells.
      target_cpic: Optional positive expected cost per incremental conversion.
      test_start: Optional start date for the launch calendar chart.
      ramp_days: Optional ramp-up days at the beginning of the test window.
      cooldown_days: Optional post-test cooldown days.

    Returns:
      Self-contained HTML document string.

    Raises:
      ValueError: If `design_set` has no scored candidates, or goals/schedule
        inputs are invalid.
    """
    metrics = design_set.design_metrics
    first_id = None
    if design_set.designs and metrics is not None and not metrics.empty:
      first_id = next(
          (
              str(design_id)
              for design_id, _ in metrics.groupby(
                  'design_id', sort=False, observed=True
              )
          ),
          None,
      )
    if first_id is None:
      raise ValueError('design_set must contain at least one scored candidate.')

    raw_goals = report_data.DesignGoals(
        target_mde=target_mde,
        target_budget=target_budget,
        target_cpic=target_cpic,
    )
    goals = report_data.default_goals(design_set.designs[first_id], raw_goals)
    summaries = report_data.design_summaries(design_set, goals)

    recommended_summary = summaries[0]
    recommended_design = design_set.designs[recommended_summary.design_id]
    config = recommended_design.design_config

    schedule = None
    if test_start is not None:
      if config is None:
        raise ValueError(
            'test_start requires recommended design.design_config to specify'
            ' experiment_duration.'
        )
      schedule = report_data.design_schedule(
          test_start,
          config.experiment_duration,
          ramp_days=ramp_days,
          cooldown_days=cooldown_days,
      )
    else:
      if ramp_days < 0:
        raise ValueError(f'ramp_days must be non-negative, got {ramp_days}.')
      if cooldown_days < 0:
        raise ValueError(
            f'cooldown_days must be non-negative, got {cooldown_days}.'
        )
      if config is not None and ramp_days > config.experiment_duration.days:
        raise ValueError(
            f'ramp_days ({ramp_days}) cannot exceed experiment duration'
            f' ({config.experiment_duration.days} days).'
        )

    chips = self._header_chips(recommended_design, recommended_summary, goals)
    card_1 = design_cards.recommended_design_card(
        design_set,
        goals=goals,
        summaries=summaries,
        schedule=schedule,
        ramp_days=ramp_days,
        cooldown_days=cooldown_days,
        currency_symbol=self._currency_symbol,
    )
    card_2 = design_cards.executive_visuals_card(
        design_set,
        goals=goals,
        summaries=summaries,
        geo_metadata=self._geo_metadata,
        map_config=self._map_config,
    )
    card_3 = design_cards.candidate_comparison_card(
        design_set,
        goals=goals,
        summaries=summaries,
        names=self._geo_metadata,
        map_blocks=self._geo_assignment_blocks(
            {s.design_id: design_set.designs[s.design_id] for s in summaries},
            chart_id='comparison-map',
            framing=charts.Framing(
                title=report_text.CANDIDATE_MAP_TITLE,
                reading_guide=report_text.CANDIDATE_MAP_GUIDE,
            ),
            selected_design_id=recommended_summary.design_id,
            report_view='full_only',
        ),
        currency_symbol=self._currency_symbol,
    )
    card_4 = design_cards.design_checks_card(
        design_set,
        goals=goals,
        summaries=summaries,
        schedule=schedule,
        ramp_days=ramp_days,
        cooldown_days=cooldown_days,
        currency_symbol=self._currency_symbol,
        geo_metadata=self._geo_metadata,
        map_config=self._map_config,
    )
    card_5 = design_cards.candidate_details_card(
        design_set,
        goals=goals,
        summaries=summaries,
        currency_symbol=self._currency_symbol,
        geo_metadata=self._geo_metadata,
        targeting_map=self._targeting_index,
    )
    card_6 = design_cards.data_quality_card(
        recommended_design,
        names=self._geo_metadata,
        map_config=self._map_config,
        currency_symbol=self._currency_symbol,
    )
    return self._render_html(
        title=report_text.DESIGN_REPORT_TITLE,
        subtitle='',
        chips=chips,
        cards=[card_1, card_2, card_3, card_4, card_5, card_6],
        default_candidate=recommended_summary.design_id,
    )
