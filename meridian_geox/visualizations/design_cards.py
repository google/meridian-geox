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

"""Card builders for the GeoX design HTML report."""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import math
import types

from meridian_geox import api
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import design_charts
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter

_SpendChanges = Sequence[tuple[str, api.ExperimentType, float, float | None]]

_CHANCE_TONES: Mapping[str, formatter.Tone] = types.MappingProxyType({
    'high': 'success',
    'medium': 'neutral',
    'low': 'error',
})
_GOAL_TONES: Mapping[bool | None, formatter.Tone | None] = (
    types.MappingProxyType({
        True: 'success',
        False: 'error',
        None: None,
    })
)
# Fewest pretest weeks for the geo-week heatmaps; robust z-scores need a few.
_MIN_HEATMAP_WEEKS = 4
# Most geos named in a data quality finding; the table lists them all.
_MAX_FINDING_NAMES = 8


@dataclasses.dataclass(frozen=True)
class _Candidate:
  """Precomputed per-candidate inputs shared across Card 1 builders."""

  summary: report_data.CandidateSummary
  design: api.Design
  goals: report_data.DesignGoals
  text: report_text.DesignText
  changes: _SpendChanges
  split: report_data.GeoSplit
  chance: float | None
  duration_days: int
  is_weekly: bool
  spend_label: str
  spend_help: str
  has_holdback: bool
  has_target_cpic: bool


def _single_cell_cpic(
    design: api.Design, cell: str, per_cell: api.PerCellDesign
) -> float | None:
  """Returns finite positive expected iCPA for a holdback cell, if available."""
  configured = (
      design.design_config.cost_per_incremental_conversion
      if design.design_config is not None
      else None
  )
  raw = configured.get(cell) if isinstance(configured, dict) else configured
  return next(
      (
          float(value)
          for value in (raw, per_cell.design_implied_cpic)
          if value is not None and 0 < float(value) < math.inf
      ),
      None,
  )


def _candidate_banner(
    cand: _Candidate,
    *,
    has_explicit_goals: bool,
    n_feasible: int,
    n_candidates: int,
) -> formatter.CustomBlockSpec:
  """Builds the Option N recommendation banner for a candidate."""
  summary, goals = cand.summary, cand.goals
  config = cand.design.design_config
  alpha = float(config.alpha) if config is not None else 0.1
  power = float(config.power) if config is not None else 0.8
  test_type = config.test_type if config is not None else api.TestType.TWO_SIDED
  sided = 'two-sided' if test_type == api.TestType.TWO_SIDED else 'one-sided'

  sentences: list[str] = []
  if summary.rank > 1:
    sentences.append(report_text.NON_RECOMMENDED_PREFIX)
  sentences.append(
      report_text.DETECTION_SENTENCE.format(
          report_text.format_percent(summary.max_mde), power, alpha, sided
      )
  )
  sentences.append(
      cand.text.spend_sentence(
          cand.changes,
          summary.total_spend,
          cand.spend_label,
          cand.duration_days,
      )
  )
  if cand.chance is not None and goals.target_cpic is not None:
    sentences.append(
        cand.text.chance_sentence(
            cand.chance,
            goals.target_cpic,
            goals.target_budget,
            cand.has_holdback,
            cand.has_target_cpic,
        )
    )
  goal_checks = (
      ('budget', summary.meets_budget),
      ('MDE', summary.meets_mde),
      ('iCPA', summary.meets_cpic),
  )
  any_checked = any(met is not None for _, met in goal_checks)
  missed = tuple(
      name for name, met in goal_checks if met is not None and not met
  )
  show_goals = bool(missed) or (
      any_checked and (has_explicit_goals or n_feasible < n_candidates)
  )
  sentences.append(
      report_text.goals_sentence(show_goals, missed, n_feasible, n_candidates)
  )
  headline = summary.name
  if cand.chance is not None:
    headline += report_text.CHANCE_TITLE.format(
        report_text.chance_tier(cand.chance)
    )
  warn = (not summary.feasible) or (
      cand.chance is not None and cand.chance < 0.8
  )
  return formatter.CustomBlockSpec(
      template='option_banner.html.jinja',
      params={
          'warn': warn,
          'name': headline,
          'narrative': ' '.join(sentences),
          'learn_more_url': report_text.DOCS_INTRO_TO_DESIGN,
      },
      candidate=summary.design_id,
  )


def _candidate_stats_section(
    cand: _Candidate,
    design_set: api.DesignSet,
    *,
    aside: bool,
) -> formatter.StatsSectionSpec:
  """Builds the unified responsive KPI scorecard grid for a candidate."""
  summary, design, goals = cand.summary, cand.design, cand.goals
  tiles: list[formatter.StatsSpec] = []
  if cand.chance is not None:
    tier = report_text.chance_tier(cand.chance)
    tiles.append(
        formatter.StatsSpec(
            title=report_text.CHANCE_TILE_TITLE,
            stat=f'{tier.capitalize()} chance',
            note=report_text.CHANCE_LEGEND,
            detail=report_text.chance_detail(
                cand.chance,
                goals.target_budget is not None and cand.has_holdback,
                cand.has_target_cpic,
            ),
            tone=_CHANCE_TONES[tier],
            detail_tone='neutral',
            detail_first=True,
            help_text=report_text.CHANCE_HELP,
        )
    )

  single_bau = None
  mde_spend: tuple[float, float] | None = None
  if len(summary.cells) == 1:
    only_cell, only_summary = next(iter(summary.cells.items()))
    if only_summary.experiment_type == api.ExperimentType.HOLDBACK:
      cpic = _single_cell_cpic(design, only_cell, design.designs[only_cell])
      if cpic is not None and math.isfinite(only_summary.mde_abs):
        mde_spend = (only_summary.mde_abs, cpic)
    else:
      single_bau = report_data.treatment_bau_spend(design, cell=only_cell)

  spend_tile = cand.text.spend_tile(
      changes=cand.changes,
      total_spend=summary.total_spend,
      budget=goals.target_budget,
      meets_budget=summary.meets_budget,
      bau=single_bau,
      days=cand.duration_days,
      mde_spend=mde_spend,
  )
  tiles.append(
      formatter.StatsSpec(
          title=cand.spend_label,
          stat=spend_tile.value,
          note=spend_tile.formula,
          detail=spend_tile.detail,
          detail_tone=_GOAL_TONES[summary.meets_budget],
          detail_first=True,
          help_text=cand.spend_help,
      )
  )

  total_mde_abs = sum(c.mde_abs for c in summary.cells.values())
  cell_mdes = [(c.label, c.mde) for c in summary.cells.values()]
  tiles.append(
      formatter.StatsSpec(
          title='Minimum detectable effect',
          stat=report_text.format_percent(summary.max_mde),
          note=report_text.mde_formula(
              cell_mdes, total_mde_abs, cand.duration_days
          ),
          detail=report_text.mde_detail(goals.target_mde, summary.meets_mde),
          detail_tone=_GOAL_TONES[summary.meets_mde],
          detail_first=True,
          help_text=report_text.MDE_HELP,
      )
  )

  config = design.design_config
  r2_val = report_data.candidate_r2(design_set, summary.design_id)
  min_r2 = float(config.min_r2) if config is not None else 0.8
  if r2_val is not None:
    fit_ok = math.isfinite(r2_val) and r2_val >= min_r2
    if math.isfinite(r2_val):
      stat_val, fit_detail_text = report_text.FIT_VALUE[fit_ok]
    else:
      stat_val = '⚠ Unavailable'
      fit_detail_text = 'Pretest fit could not be evaluated.'
    tiles.append(
        formatter.StatsSpec(
            title='Pretest fit',
            stat=stat_val,
            note=report_text.fit_detail(r2_val, min_r2),
            detail=fit_detail_text,
            tone='success' if fit_ok else 'warning',
            detail_tone='neutral',
            detail_first=True,
            help_text=report_text.FIT_HELP,
            report_view='full_only',
        )
    )

  p_val = report_data.candidate_aa_p_value(design_set, summary.design_id)
  alpha = float(config.alpha) if config is not None else 0.1
  if p_val is not None:
    aa_valid = math.isfinite(p_val) and 0.0 <= p_val <= 1.0
    aa_ok = aa_valid and p_val >= alpha
    if aa_valid:
      aa_stat = report_text.AA_VALUE[aa_ok]
      aa_detail_text = report_text.aa_text(aa_ok, report_data.aa_window(design))
      aa_tone: formatter.Tone = 'success' if aa_ok else 'error'
    else:
      aa_stat = '⚠ Unavailable'
      aa_detail_text = 'Pre-test AA check could not be evaluated.'
      aa_tone = 'warning'
    tiles.append(
        formatter.StatsSpec(
            title='Pre-test AA check',
            stat=aa_stat,
            note=report_text.aa_detail(p_val, alpha),
            detail=aa_detail_text,
            tone=aa_tone,
            detail_tone='neutral',
            detail_first=True,
            help_text=report_text.AA_HELP,
            report_view='full_only',
        )
    )

  split = cand.split
  share = (
      float('nan') if split.treatment_share is None else split.treatment_share
  )
  tiles.append(
      formatter.StatsSpec(
          title='Regions split',
          stat=f'{split.n_treatment} / {split.n_control} / {split.n_excluded}',
          note=report_text.split_detail(share, split.cell_counts),
          detail='treatment / control / excluded',
          detail_first=True,
          help_text=report_text.SPLIT_HELP,
      )
  )

  exec_count = sum(1 for tile in tiles if tile.report_view == 'all_views')
  exec_cols = 2 if (aside and exec_count == 4) else exec_count
  return formatter.StatsSectionSpec(
      tiles,
      candidate=summary.design_id,
      columns=min(3, len(tiles)),
      executive_columns=exec_cols,
  )


def _candidate_executive_blocks(
    cand: _Candidate,
    *,
    schedule: report_data.DesignSchedule | None,
    ramp_days: int,
    cooldown_days: int,
) -> list[formatter.Spec]:
  """Builds executive-only definitions, national-budget tip, and launch plan."""
  summary, design, split = cand.summary, cand.design, cand.split
  currency = cand.text.currency_symbol
  blocks: list[formatter.Spec] = [
      formatter.CalloutSpec(
          title=cand.spend_label,
          text=cand.spend_help,
          tone='info',
          links=(('Experiment types', report_text.DOCS_EXPERIMENT_TYPES),),
          report_view='executive_only',
          candidate=summary.design_id,
      )
  ]

  scope_check = report_data.national_budget_scope(summary, design, cand.goals)
  if scope_check is not None:
    blocks.append(
        formatter.CalloutSpec(
            title='💡 Budget goal = treatment-geo spend.',
            text=report_text.national_budget_note(
                scope_check.budget,
                scope_check.treatment_spend,
                scope_check.treatment_share,
                scope_check.chance,
                currency_symbol=currency,
            ),
            tone='warning',
            report_view='executive_only',
            candidate=summary.design_id,
        )
    )

  para_1, para_2 = report_text.how_test_isolates(
      split.n_treatment,
      split.n_control,
      split.treatment_share,
      cand.duration_days,
      is_weekly=cand.is_weekly,
  )
  how_section = formatter.SectionSpec(
      title='How this geo test isolates true ad impact',
      paragraphs=(
          formatter.ParagraphSpec(text=para_1),
          formatter.ParagraphSpec(text=para_2),
      ),
      report_view='executive_only',
      candidate=summary.design_id,
  )

  cell_actions = [
      (
          cell.label,
          cell.experiment_type,
          len(design.designs[cell.cell].treatment_geos),
          amount,
          planned,
      )
      for cell, (_, _, amount, planned) in zip(
          summary.cells.values(), cand.changes, strict=True
      )
  ]
  ramp_fits = cand.duration_days > 0 and ramp_days <= cand.duration_days
  cand_ramp = ramp_days if ramp_fits else 0
  cand_start = schedule.start if schedule is not None and ramp_fits else None
  steps = report_text.launch_plan_steps(
      cell_actions=cell_actions,
      n_control=split.n_control,
      duration_days=cand.duration_days,
      ramp_days=cand_ramp,
      cooldown_days=cooldown_days,
      start=cand_start,
      chance=cand.chance,
      currency_symbol=currency,
      is_weekly=cand.is_weekly,
  )
  launch_section = formatter.SectionSpec(
      title='Launch plan',
      paragraphs=tuple(
          formatter.ParagraphSpec(text=f'{idx}. {step}')
          for idx, step in enumerate(steps, start=1)
      ),
      report_view='executive_only',
      candidate=summary.design_id,
  )
  blocks.append(
      formatter.RowSpec(
          specs=(how_section, launch_section),
          report_view='executive_only',
          candidate=summary.design_id,
      )
  )
  return blocks


def recommended_design_card(
    design_set: api.DesignSet,
    *,
    goals: report_data.DesignGoals,
    summaries: Sequence[report_data.CandidateSummary] | None = None,
    schedule: report_data.DesignSchedule | None = None,
    ramp_days: int = 0,
    cooldown_days: int = 0,
    currency_symbol: str = '',
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 1 (`Recommended design`) for a `DesignSet`."""
  ranked = list(
      summaries
      if summaries is not None
      else report_data.design_summaries(design_set, goals)
  )
  if not ranked:
    raise ValueError('design_set must contain at least one scored candidate.')

  text = report_text.DesignText(currency_symbol=currency_symbol)
  has_target_cpic = goals.target_cpic is not None and not goals.cpic_from_design
  has_explicit_goals = (
      goals.target_mde is not None
      or goals.target_budget is not None
      or has_target_cpic
  )
  n_feasible = sum(1 for item in ranked if item.feasible)
  banners: list[formatter.Spec] = []
  candidates: list[_Candidate] = []
  exec_blocks: list[formatter.Spec] = []

  recommended_config = design_set.designs[ranked[0].design_id].design_config
  default_duration_days = (
      recommended_config.experiment_duration.days
      if recommended_config is not None
      else (schedule.duration_days if schedule is not None else 0)
  )
  effective_ramp = schedule.ramp_days if schedule is not None else ramp_days
  effective_cooldown = (
      schedule.cooldown_days if schedule is not None else cooldown_days
  )
  if effective_ramp < 0:
    raise ValueError(f'ramp_days must be non-negative, got {effective_ramp}.')
  if effective_cooldown < 0:
    raise ValueError(
        f'cooldown_days must be non-negative, got {effective_cooldown}.'
    )

  for summary in ranked:
    design = design_set.designs[summary.design_id]
    config = design.design_config
    single_type = (
        next(iter(summary.cells.values())).experiment_type
        if len(summary.cells) == 1
        else None
    )
    spend_label, spend_help = report_text.spend_definition(single_type)
    cand = _Candidate(
        summary=summary,
        design=design,
        goals=goals,
        text=text,
        changes=report_data.spend_changes(design),
        split=report_data.geo_split(design),
        chance=report_data.conclusive_chance(summary, design, goals),
        duration_days=(
            config.experiment_duration.days
            if config is not None
            else default_duration_days
        ),
        is_weekly=report_data.is_weekly_design(design),
        spend_label=spend_label,
        spend_help=spend_help,
        has_holdback=any(
            c.experiment_type == api.ExperimentType.HOLDBACK
            for c in summary.cells.values()
        ),
        has_target_cpic=has_target_cpic,
    )
    banners.append(
        _candidate_banner(
            cand,
            has_explicit_goals=has_explicit_goals,
            n_feasible=n_feasible,
            n_candidates=len(ranked),
        )
    )
    candidates.append(cand)
    exec_blocks.extend(
        _candidate_executive_blocks(
            cand,
            schedule=schedule,
            ramp_days=effective_ramp,
            cooldown_days=effective_cooldown,
        )
    )

  pretests = {
      c.summary.design_id: report_data.pretest_window(c.design)
      for c in candidates
  }
  schedule_keys = {
      (c.duration_days, c.is_weekly, pretests[c.summary.design_id])
      for c in candidates
  }
  if len(schedule_keys) == 1:
    groups = [(candidates, 'calendar-chart', None)]
  else:
    groups = [
        ([cand], f'calendar-chart-{idx}', cand.summary.design_id)
        for idx, cand in enumerate(candidates, start=1)
    ]
  blocks: list[formatter.Spec] = [*banners]
  for group, chart_id, cand_id in groups:
    cand = group[0]
    ramp_fits = cand.duration_days > 0 and effective_ramp <= cand.duration_days
    dated = schedule if (schedule is not None and ramp_fits) else None
    takeaway = report_text.schedule_takeaway(
        duration_days=cand.duration_days,
        ramp_days=effective_ramp if ramp_fits else 0,
        cooldown_days=effective_cooldown,
        pretest=pretests[cand.summary.design_id],
        start=dated.start if dated is not None else None,
        is_weekly=cand.is_weekly,
    )
    stats = [
        _candidate_stats_section(item, design_set, aside=dated is not None)
        for item in group
    ]
    if dated is not None:
      cand_schedule = (
          dated
          if cand.duration_days == dated.duration_days
          else dataclasses.replace(dated, duration_days=cand.duration_days)
      )
      framing = charts.Framing(
          title=report_text.CALENDAR_TITLE,
          reading_guide=report_text.CALENDAR_READING_GUIDE,
          takeaway=takeaway,
      )
      calendar_spec = formatter.ChartSpec(
          id=chart_id,
          chart_json=charts.to_json(
              design_charts.test_calendar_chart(cand_schedule), framing
          ),
          description=framing.takeaway,
          reading_guide=framing.reading_guide,
          css_class='geox-aside-chart',
          candidate=cand_id,
      )
      blocks.append(
          formatter.RowSpec(specs=(*stats, calendar_spec), candidate=cand_id)
      )
    else:
      blocks.extend(stats)
      blocks.append(
          formatter.CalloutSpec(
              title=report_text.CALENDAR_TITLE,
              text=takeaway,
              tone='info',
              candidate=cand_id,
          )
      )
  blocks.extend(exec_blocks)

  return (
      formatter.CardSpec(id='scenario', title=report_text.RECOMMENDED_TITLE),
      tuple(blocks),
  )


def _geo_names(
    geos: Sequence[str],
    names: Mapping[str, str],
    *,
    with_ids: bool = False,
) -> list[str]:
  """Display names of `geos`, sorted, with locations if `with_ids`."""
  labels = []
  for geo in geos:
    name = names.get(geo, geo)
    labels.append(f'{name} ({geo})' if with_ids and name != geo else name)
  return sorted(labels)


def _geo_list(geos: Sequence[str], names: Mapping[str, str]) -> str:
  """Sorted display names of `geos`, e.g. 'A, B, C, and 3 more'."""
  return summarizer_base.format_geo_list(
      geos, names, max_items=_MAX_FINDING_NAMES
  )


def _date_list(dates: Sequence[datetime.date]) -> str:
  """ISO `dates`, e.g. '2024-01-01, 2024-01-08, and 3 more'.

  Matches `_geo_list`, so long exclusions (such as a multi-week outage) stay
  short in the banners; the copyable constraints keep every date.

  Args:
    dates: Dates to list, in order.

  Returns:
    The list, or '' if `dates` is empty.
  """
  shown = [f'{date:%Y-%m-%d}' for date in dates[:_MAX_FINDING_NAMES]]
  if len(dates) > len(shown):
    shown.append(f'and {len(dates) - len(shown)} more')
  return ', '.join(shown)


def _quality_findings(
    quality: report_data.PretestQuality,
    excluded_dates: Sequence[datetime.date],
    names: Mapping[str, str],
) -> tuple[list[str], list[str]]:
  """Warnings about flagged geos and dates, and notes about exclusions."""
  warnings = [
      note.format(items)
      for note, items in (
          (
              report_text.FLAGGED_GEOS_NOTE,
              _geo_list(quality.flagged_geos, names),
          ),
          (
              report_text.FLAGGED_DATES_NOTE,
              _date_list(quality.flagged_dates),
          ),
      )
      if items
  ]
  infos = [
      note.format(items)
      for note, items in (
          (
              report_text.USER_EXCLUDED_GEOS_NOTE,
              _geo_list(quality.user_excluded_geos, names),
          ),
          (
              report_text.EXCLUDED_DATES_NOTE,
              _date_list(excluded_dates),
          ),
      )
      if items
  ]
  return warnings, infos


def _pretest_data_blocks(
    design: api.Design,
    quality: report_data.PretestQuality,
    names: Mapping[str, str],
    map_config: maps.MapConfig | None,
    *,
    is_weekly: bool,
    currency_symbol: str,
) -> list[formatter.Spec]:
  """The usable-data map (or its takeaway) beside the pretest totals."""
  # The flagged and excluded geos and dates show as full-width warnings and
  # notes above the map-and-totals row, so both charts stay top-aligned.
  warnings, infos = _quality_findings(
      quality, sorted(design.excluded_dates), names
  )
  totals = report_data.pretest_totals(design, quality)
  totals_chart = design_charts.pretest_totals_chart(
      totals, is_weekly=is_weekly, currency_symbol=currency_symbol
  )
  totals_framing = charts.Framing(
      title=report_text.unusual_periods_title(is_weekly),
      reading_guide=report_text.totals_guide(is_weekly),
      # Only the marked pretest dates count; the constraints can also exclude
      # dates after the pretest.
      takeaway=report_text.unusual_periods_takeaway(
          list(totals.loc[totals['marked'], 'date']), is_weekly
      ),
  )
  usable_takeaway = report_text.usable_geos_takeaway(
      len(quality.geos),
      len(quality.flagged_geos),
      len(quality.empty_geos),
      # Only user-excluded geos in the data count toward the usable total; the
      # constraints can also exclude geos outside the data.
      len(set(quality.geos) & set(quality.user_excluded_geos)),
  )
  totals_spec = summarizer_base.chart_spec(
      'quality-totals', totals_chart, totals_framing
  )
  if map_config is None:
    return [
        formatter.RowSpec(
            [
                formatter.CalloutSpec(
                    title=report_text.USABLE_GEOS_TITLE,
                    text=usable_takeaway,
                    tone='info',
                ),
                totals_spec,
            ],
            warnings=warnings,
            infos=infos,
        )
    ]
  # Same warning as the geo-assignment maps.
  warning = summarizer_base.missing_boundaries_warning(
      quality.geos, map_config, names
  )
  if warning is not None:
    warnings = [*warnings, warning]
  map_spec = summarizer_base.chart_spec(
      'quality-map',
      design_charts.usable_geos_map(
          report_data.geo_quality_frame(design, quality),
          map_config,
          names,
          is_weekly=is_weekly,
      ),
      charts.Framing(
          title=report_text.USABLE_GEOS_TITLE,
          reading_guide=report_text.USABLE_GEOS_GUIDE,
          takeaway=usable_takeaway,
      ),
  )
  return [
      formatter.RowSpec([map_spec, totals_spec], warnings=warnings, infos=infos)
  ]


def _geo_week_heatmaps(
    design: api.Design,
    quality: report_data.PretestQuality,
    names: Mapping[str, str],
) -> formatter.RowSpec | None:
  """The tracking-gap and unusual-week heatmaps, or None for short pretests."""
  conversions = report_data.weekly_geo_conversions(design, quality)
  if conversions.empty or len(conversions.columns) < _MIN_HEATMAP_WEEKS:
    return None
  anomalies = report_data.geo_week_anomalies(conversions)
  geos = report_data.heatmap_geos(anomalies)
  gap_geos = report_data.zero_week_geos(conversions)
  excluded = {str(geo) for geo in design.excluded_geos}
  gaps_spec = summarizer_base.chart_spec(
      'tracking-gaps',
      design_charts.tracking_gaps_heatmap(anomalies, geos, names),
      charts.Framing(
          title=report_text.TRACKING_GAPS_TITLE,
          reading_guide=report_text.TRACKING_GAPS_GUIDE,
          takeaway=report_text.tracking_gaps_takeaway(
              [names.get(geo, geo) for geo in gap_geos],
              n_excluded=len(excluded.intersection(gap_geos)),
          ),
      ),
  )
  n_unusual = int((anomalies['z'].abs() > report_data.STRONG_Z).sum())
  unusual_geos = report_data.unusual_week_geos(anomalies)
  unusual_spec = summarizer_base.chart_spec(
      'unusual-weeks',
      design_charts.unusual_weeks_heatmap(anomalies, geos, names),
      charts.Framing(
          title=report_text.UNUSUAL_WEEKS_TITLE,
          reading_guide=report_text.UNUSUAL_WEEKS_GUIDE,
          takeaway=report_text.unusual_weeks_takeaway(
              n_unusual, [names.get(geo, geo) for geo in unusual_geos]
          ),
      ),
  )
  return formatter.RowSpec([gaps_spec, unusual_spec])


def _flagged_rows(
    quality: report_data.PretestQuality,
    names: Mapping[str, str],
    *,
    is_weekly: bool,
) -> list[tuple[tuple[str, str, str, str], formatter.Tone]]:
  """(Type, geo or date, finding, status) and tone of each flagged item."""
  geo_kept = not quality.geos_auto_excluded
  date_kept = not quality.dates_auto_excluded
  excluded = report_text.AUTO_EXCLUDED_STATUS
  kept = report_text.NOT_EXCLUDED_STATUS
  rows: list[tuple[tuple[str, str, str, str], formatter.Tone]] = []
  for name in _geo_names(quality.flagged_geos, names, with_ids=True):
    values = (
        report_text.GEO_ROW_TYPE,
        name,
        report_text.FLAGGED_GEO_FINDING,
        kept if geo_kept else excluded,
    )
    rows.append((values, 'warning' if geo_kept else 'neutral'))
  for date in quality.flagged_dates:
    values = (
        report_text.DATE_ROW_TYPE,
        report_text.date_list([date]),
        report_text.flagged_date_finding(is_weekly),
        kept if date_kept else excluded,
    )
    rows.append((values, 'warning' if date_kept else 'neutral'))
  for name in _geo_names(quality.empty_geos, names, with_ids=True):
    values = (
        report_text.GEO_ROW_TYPE,
        name,
        report_text.EMPTY_GEO_FINDING,
        report_text.SUGGESTED_STATUS,
    )
    rows.append((values, 'warning'))
  return rows


def _flagged_table_blocks(
    quality: report_data.PretestQuality,
    names: Mapping[str, str],
    *,
    is_weekly: bool,
    constraints: api.Constraints | None,
) -> list[formatter.Spec]:
  """The re-run constraints, if any, then the flagged geos and dates table."""
  rows = _flagged_rows(quality, names, is_weekly=is_weekly)
  if not rows:
    return []
  infos = None
  if quality.has_suggestions:
    snippet = report_text.constraints_snippet(
        *quality.suggested_exclusions(), existing=constraints
    )
    infos = [
        formatter.Finding(
            report_text.SUGGESTION_LEAD,
            code=snippet,
            buttons=[
                formatter.Button(
                    report_text.COPY_CONSTRAINTS_LABEL, snippet, action='copy'
                )
            ],
        )
    ]
  return [
      formatter.TableSpec(
          column_headers=report_text.FLAGGED_TABLE_HEADERS,
          row_values=[values for values, _ in rows],
          row_tones=[tone for _, tone in rows],
          title=report_text.FLAGGED_TABLE_TITLE,
          id='flagged-geos-and-dates',
          infos=infos,
      ),
      formatter.TextSpec(
          report_text.QUALITY_TABLE_NOTE,
          detail=True,
          links=(('Data quality checks', report_text.DOCS_DATA_QUALITY),),
      ),
  ]


def data_quality_card(
    design: api.Design,
    *,
    names: Mapping[str, str],
    map_config: maps.MapConfig | None = None,
    currency_symbol: str = '',
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]] | None:
  """Builds Card 6 (`Pretest data quality`) of the design report.

  The data quality checks run before the design search, so the card shows them
  once, for `design`, rather than per candidate.

  Args:
    design: Design whose pretest data, constraints and data quality check
      result to show, usually the recommended one.
    names: Display name per geo location.
    map_config: Optional boundary map for the usable-data map; without it the
      card states the usable-data counts instead.
    currency_symbol: Currency prefix of the spend axis.

  Returns:
    `(card_spec, blocks)` ready for `BaseSummarizer._render_html(...)`, or
    None if the design has no pretest data.
  """
  quality = report_data.pretest_quality(design)
  if quality is None:
    return None
  is_weekly = report_data.is_weekly_design(design)
  blocks: list[formatter.Spec | None] = [
      *_pretest_data_blocks(
          design,
          quality,
          names,
          map_config,
          is_weekly=is_weekly,
          currency_symbol=currency_symbol,
      ),
      _geo_week_heatmaps(design, quality, names),
      *_flagged_table_blocks(
          quality, names, is_weekly=is_weekly, constraints=design.constraints
      ),
  ]
  return (
      formatter.CardSpec(
          id='quality', title=report_text.QUALITY_TITLE, report_view='full_only'
      ),
      tuple(block for block in blocks if block is not None),
  )
