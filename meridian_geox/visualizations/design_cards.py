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

from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import datetime
import itertools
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
import pandas as pd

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


def _has_target_cpic(goals: report_data.DesignGoals) -> bool:
  """Whether `goals` carries an explicit iCPA target set by the user."""
  return goals.explicit_target_cpic is not None


def _has_explicit_goals(goals: report_data.DesignGoals) -> bool:
  """Whether the user set any goal (ignoring a design-defaulted iCPA)."""
  return (
      goals.target_mde is not None
      or goals.target_budget is not None
      or _has_target_cpic(goals)
  )


def _shows_goals(
    summary: report_data.CandidateSummary,
    *,
    has_explicit_goals: bool,
    n_feasible: int,
    n_candidates: int,
) -> bool:
  """Whether the report should describe `summary` against goals."""
  return not summary.feasible or (
      summary.goals_checked
      and (has_explicit_goals or n_feasible < n_candidates)
  )


def _meets_explicit_goals(
    summary: report_data.CandidateSummary, goals: report_data.DesignGoals
) -> bool | None:
  """Whether `summary` meets the goals the user set, or None without any."""
  # A design-defaulted iCPA is not the user's goal, so it is left out: a
  # candidate that misses only that iCPA still meets the user's goals.
  checks = [summary.meets_mde, summary.meets_budget]
  if goals.explicit_target_cpic is not None:
    checks.append(summary.meets_cpic)
  applied = [check for check in checks if check is not None]
  return all(applied) if applied else None


def _has_holdback(summary: report_data.CandidateSummary) -> bool:
  """Whether any cell of `summary` is a holdback cell."""
  return any(
      c.experiment_type == api.ExperimentType.HOLDBACK
      for c in summary.cells.values()
  )


def _single_cell_type(
    summary: report_data.CandidateSummary,
) -> api.ExperimentType | None:
  """Experiment type of a single-cell candidate, else None."""
  if len(summary.cells) != 1:
    return None
  return next(iter(summary.cells.values())).experiment_type


def _has_go_dark(summaries: Iterable[report_data.CandidateSummary]) -> bool:
  """Whether any cell of the candidates is go-dark."""
  cells = itertools.chain.from_iterable(s.cells.values() for s in summaries)
  return any(c.experiment_type == api.ExperimentType.GO_DARK for c in cells)


@dataclasses.dataclass(frozen=True)
class _Candidate:
  """Precomputed per-candidate inputs shared across design card builders."""

  summary: report_data.CandidateSummary
  metrics: report_data.CandidateMetrics
  design: api.Design
  goals: report_data.DesignGoals
  text: report_text.DesignText
  changes: _SpendChanges
  split: report_data.GeoSplit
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
  summary, goals, metrics = cand.summary, cand.goals, cand.metrics
  config = cand.design.design_config
  alpha = metrics.alpha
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
          is_weekly=cand.is_weekly,
      )
  )
  if metrics.chance is not None and goals.target_cpic is not None:
    sentences.append(
        cand.text.chance_sentence(
            metrics.chance,
            goals.target_cpic,
            goals.target_budget,
            cand.has_holdback,
            cand.has_target_cpic,
        )
    )
  goal_checks = (
      ('budget', summary.meets_budget),
      ('MDE', summary.meets_mde),
      ('CpIC', summary.meets_cpic),
  )
  missed = tuple(
      name for name, met in goal_checks if met is not None and not met
  )
  show_goals = _shows_goals(
      summary,
      has_explicit_goals=has_explicit_goals,
      n_feasible=n_feasible,
      n_candidates=n_candidates,
  )
  sentences.append(
      report_text.goals_sentence(show_goals, missed, n_feasible, n_candidates)
  )
  headline = summary.name
  tier = (
      report_text.chance_tier(metrics.chance)
      if metrics.chance is not None
      else None
  )
  if tier is not None:
    headline += report_text.CHANCE_TITLE.format(tier)
  warn = (not summary.feasible) or (tier is not None and tier != 'high')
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
    *,
    aside: bool,
) -> formatter.StatsSectionSpec:
  """Builds the unified responsive KPI scorecard grid for a candidate."""
  summary, design, goals, metrics = (
      cand.summary,
      cand.design,
      cand.goals,
      cand.metrics,
  )
  tiles: list[formatter.StatsSpec] = []
  if metrics.chance is not None:
    tier = report_text.chance_tier(metrics.chance)
    tiles.append(
        formatter.StatsSpec(
            title=report_text.CHANCE_TILE_TITLE,
            stat=f'{tier.capitalize()} chance',
            note=report_text.CHANCE_LEGEND,
            detail=report_text.chance_detail(
                metrics.chance,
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
      is_weekly=cand.is_weekly,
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
              cell_mdes,
              total_mde_abs,
              cand.duration_days,
              is_weekly=cand.is_weekly,
          ),
          detail=report_text.mde_detail(goals.target_mde, summary.meets_mde),
          detail_tone=_GOAL_TONES[summary.meets_mde],
          detail_first=True,
          help_text=report_text.MDE_HELP,
      )
  )

  fit = _evaluate_fit(cand)
  if fit is not None:
    fit_ok, fit_detail_text, fit_note = fit
    tiles.append(
        formatter.StatsSpec(
            title='Pretest fit',
            stat=(
                report_text.FIT_VALUE[fit_ok][0]
                if fit_ok is not None
                else '⚠ Unavailable'
            ),
            note=fit_note,
            detail=fit_detail_text,
            tone='success' if fit_ok else 'warning',
            detail_tone='neutral',
            detail_first=True,
            help_text=report_text.FIT_HELP,
            report_view='full_only',
        )
    )

  aa = _evaluate_aa(cand)
  if aa is not None:
    aa_ok, aa_detail_text, aa_note = aa
    aa_tone: formatter.Tone = (
        'warning' if aa_ok is None else ('success' if aa_ok else 'error')
    )
    tiles.append(
        formatter.StatsSpec(
            title='Pre-test AA check',
            stat=(
                report_text.AA_VALUE[aa_ok]
                if aa_ok is not None
                else '⚠ Unavailable'
            ),
            note=aa_note,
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
      _spend_callout(cand, report_view='executive_only')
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

  steps = _candidate_launch_steps(
      cand,
      schedule=schedule,
      ramp_days=ramp_days,
      cooldown_days=cooldown_days,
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


def _prepare_candidates(
    design_set: api.DesignSet,
    *,
    goals: report_data.DesignGoals,
    summaries: Sequence[report_data.CandidateSummary] | None,
    schedule: report_data.DesignSchedule | None,
    ramp_days: int,
    cooldown_days: int,
    currency_symbol: str,
) -> tuple[list[_Candidate], int, int]:
  """Validates inputs and returns `(candidates, ramp_days, cooldown_days)`."""
  ranked = list(
      summaries
      if summaries is not None
      else report_data.design_summaries(design_set, goals)
  )
  if not ranked:
    raise ValueError('design_set must contain at least one scored candidate.')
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
  text = report_text.DesignText(currency_symbol=currency_symbol)
  has_target_cpic = _has_target_cpic(goals)
  all_metrics = report_data.candidate_metrics(design_set, ranked, goals)
  recommended_config = design_set.designs[ranked[0].design_id].design_config
  default_duration_days = (
      recommended_config.experiment_duration.days
      if recommended_config is not None
      else (schedule.duration_days if schedule is not None else 0)
  )
  candidates: list[_Candidate] = []
  for summary, metrics in zip(ranked, all_metrics, strict=True):
    design = design_set.designs[summary.design_id]
    config = design.design_config
    spend_label, spend_help = report_text.spend_definition(
        _single_cell_type(summary), has_go_dark=_has_go_dark([summary])
    )
    candidates.append(
        _Candidate(
            summary=summary,
            metrics=metrics,
            design=design,
            goals=goals,
            text=text,
            changes=report_data.spend_changes(design),
            split=report_data.geo_split(design),
            duration_days=(
                config.experiment_duration.days
                if config is not None
                else default_duration_days
            ),
            is_weekly=report_data.is_weekly_design(design),
            spend_label=spend_label,
            spend_help=spend_help,
            has_holdback=_has_holdback(summary),
            has_target_cpic=has_target_cpic,
        )
    )
  return candidates, effective_ramp, effective_cooldown


def _evaluate_fit(cand: _Candidate) -> tuple[bool | None, str, str] | None:
  """Evaluates pretest R²; returns `(fit_ok, text, detail)` or `None`."""
  metrics = cand.metrics
  if metrics.r2 is None:
    return None
  detail = report_text.fit_detail(metrics.r2, metrics.min_r2)
  fit_ok = metrics.fit_passed
  if fit_ok is not None:
    return fit_ok, report_text.FIT_VALUE[fit_ok][1], detail
  return None, 'Pretest fit could not be evaluated.', detail


def _evaluate_aa(cand: _Candidate) -> tuple[bool | None, str, str] | None:
  """Evaluates pre-test AA p-value; returns `(aa_ok, text, detail)` or `None`."""
  metrics = cand.metrics
  if metrics.aa_p_value is None:
    return None
  detail = report_text.aa_detail(metrics.aa_p_value, metrics.alpha)
  aa_ok = metrics.aa_passed
  if aa_ok is not None:
    return (
        aa_ok,
        report_text.aa_text(aa_ok, report_data.aa_window(cand.design)),
        detail,
    )
  return None, 'Pre-test AA check could not be evaluated.', detail


def _spend_callout(
    cand: _Candidate,
    *,
    report_view: formatter.ReportView = 'all_views',
) -> formatter.CalloutSpec:
  """Builds the spend-definition glossary callout for one candidate."""
  return formatter.CalloutSpec(
      title=cand.spend_label,
      text=cand.spend_help,
      tone='info',
      links=(('Experiment types', report_text.DOCS_EXPERIMENT_TYPES),),
      report_view=report_view,
      candidate=cand.summary.design_id,
  )


def _candidate_timing(
    cand: _Candidate,
    schedule: report_data.DesignSchedule | None,
    ramp_days: int,
) -> tuple[int, datetime.date | None]:
  """Returns `(effective_ramp_days, start_date)` when `ramp_days` fits."""
  if cand.duration_days <= 0 or ramp_days > cand.duration_days:
    return 0, None
  return ramp_days, schedule.start if schedule is not None else None


def _candidate_launch_steps(
    cand: _Candidate,
    *,
    schedule: report_data.DesignSchedule | None,
    ramp_days: int,
    cooldown_days: int,
    readout_step: str | None = None,
) -> tuple[str, ...]:
  """Builds launch-plan step strings for one candidate."""
  cand_ramp, cand_start = _candidate_timing(cand, schedule, ramp_days)
  cell_actions = [
      (
          cell.label,
          cell.experiment_type,
          len(cand.design.designs[cell.cell].treatment_geos),
          amount,
          planned,
      )
      for cell, (_, _, amount, planned) in zip(
          cand.summary.cells.values(), cand.changes, strict=True
      )
  ]
  return report_text.launch_plan_steps(
      cell_actions=cell_actions,
      n_control=cand.split.n_control,
      duration_days=cand.duration_days,
      ramp_days=cand_ramp,
      cooldown_days=cooldown_days,
      start=cand_start,
      chance=cand.metrics.chance,
      currency_symbol=cand.text.currency_symbol,
      is_weekly=cand.is_weekly,
      readout_step=readout_step,
  )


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
  candidates, effective_ramp, effective_cooldown = _prepare_candidates(
      design_set,
      goals=goals,
      summaries=summaries,
      schedule=schedule,
      ramp_days=ramp_days,
      cooldown_days=cooldown_days,
      currency_symbol=currency_symbol,
  )
  has_explicit_goals = _has_explicit_goals(goals)
  n_feasible = sum(1 for cand in candidates if cand.summary.feasible)
  banners: list[formatter.Spec] = []
  exec_blocks: list[formatter.Spec] = []

  for cand in candidates:
    banners.append(
        _candidate_banner(
            cand,
            has_explicit_goals=has_explicit_goals,
            n_feasible=n_feasible,
            n_candidates=len(candidates),
        )
    )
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
    cand_ramp, cand_start = _candidate_timing(cand, schedule, effective_ramp)
    dated = schedule if cand_start is not None else None
    takeaway = report_text.schedule_takeaway(
        duration_days=cand.duration_days,
        ramp_days=cand_ramp,
        cooldown_days=effective_cooldown,
        pretest=pretests[cand.summary.design_id],
        start=cand_start,
        is_weekly=cand.is_weekly,
    )
    stats = [
        _candidate_stats_section(item, aside=dated is not None)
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
  """Short `dates`, e.g. 'Jan 1, 2024, Jan 8, 2024, and 3 more'.

  Matches `_geo_list`, so long exclusions (such as a multi-week outage) stay
  short in the banners; the copyable constraints keep every date.

  Args:
    dates: Dates to list, in order.

  Returns:
    The list, or '' if `dates` is empty.
  """
  shown = [
      report_text.short_date(date, include_year=True)
      for date in dates[:_MAX_FINDING_NAMES]
  ]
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
  anomalies = report_data.geo_week_anomalies(
      conversions, report_data.marked_weeks(design, quality)
  )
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
        report_text.short_date(date, include_year=True),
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


def _format_geo_list(
    locations: Iterable[str],
    geo_metadata: Mapping[str, str],
    *,
    include_ids: bool = False,
) -> str:
  """Formats sorted, deduplicated geo display names with truncation."""
  unique = sorted(
      {str(loc) for loc in locations},
      key=lambda loc: (geo_metadata.get(loc, loc), loc),
  )
  labels = []
  for loc in unique:
    name = geo_metadata.get(loc, loc)
    labels.append(f'{name} ({loc})' if include_ids and name != loc else name)
  return report_text.format_name_sample(labels)


def _candidate_checks(
    cand: _Candidate,
    *,
    geo_metadata: Mapping[str, str],
    coverage: summarizer_base.BoundaryCoverage | None,
) -> formatter.SectionSpec:
  """Builds the technical `Design checks` checklist for one candidate."""
  summary, design, goals = cand.summary, cand.design, cand.goals
  checks: list[formatter.CheckSpec] = []

  def add(
      status: formatter.CheckStatus, text: str, detail: str | None = None
  ) -> None:
    checks.append(formatter.CheckSpec(status=status, text=text, detail=detail))

  fit = _evaluate_fit(cand)
  if fit is not None:
    fit_ok, fit_text, fit_detail = fit
    add('pass' if fit_ok else 'warn', fit_text, fit_detail)
  aa = _evaluate_aa(cand)
  if aa is not None:
    aa_ok, aa_text, aa_detail = aa
    aa_status: formatter.CheckStatus = (
        'warn' if aa_ok is None else ('pass' if aa_ok else 'fail')
    )
    add(aa_status, aa_text, aa_detail)
  if goals.target_mde is not None and summary.meets_mde is not None:
    if math.isfinite(summary.max_mde):
      add(
          'pass' if summary.meets_mde else 'warn',
          f'MDE {report_text.format_percent(summary.max_mde)} vs. goal'
          f' {report_text.format_percent(goals.target_mde)}',
      )
    else:
      add('warn', 'MDE could not be evaluated.')
  if goals.target_budget is not None and summary.meets_budget is not None:
    if not math.isfinite(summary.holdback_spend):
      add('warn', 'Campaign spend could not be evaluated.')
    elif (
        not summary.meets_budget
        and summary.holdback_spend <= goals.target_budget
    ):
      add(
          'warn',
          f'Campaign spend {cand.text.short(summary.holdback_spend)} exceeds a'
          f' cell budget (total goal {cand.text.short(goals.target_budget)})',
      )
    else:
      add(
          'pass' if summary.meets_budget else 'warn',
          f'Campaign spend {cand.text.short(summary.holdback_spend)} vs.'
          f' budget goal {cand.text.short(goals.target_budget)}',
      )
  if goals.target_cpic is not None and summary.meets_cpic is not None:
    verb = 'Meets' if summary.meets_cpic else 'Misses'
    add(
        'pass' if summary.meets_cpic else 'warn',
        f'{verb} target CpIC goal ({cand.text.money(goals.target_cpic, 2)})',
    )

  scope_check = report_data.national_budget_scope(summary, design, goals)
  if scope_check is not None:
    add(
        'info',
        report_text.national_budget_note(
            scope_check.budget,
            scope_check.treatment_spend,
            scope_check.treatment_share,
            scope_check.chance,
            currency_symbol=cand.text.currency_symbol,
        ),
    )

  non_holdback = [
      c for c in cand.changes if c[1] != api.ExperimentType.HOLDBACK
  ]
  if non_holdback:
    market_bau = report_data.market_bau_spend(design)
    if market_bau is not None and market_bau > 0:
      add(
          'info',
          cand.text.market_spend_check(
              non_holdback,
              market_bau,
              cand.duration_days,
              is_weekly=cand.is_weekly,
          ),
      )

  share = cand.split.treatment_share
  if share is not None:
    add(
        'info',
        f'Treatment geos hold {report_text.format_percent(share)} of pretest'
        ' conversions',
    )

  if coverage is not None:
    total = len(coverage.matched) + len(coverage.missing)
    if total > 0:
      missing_detail = None
      if coverage.missing:
        missing_geos = _format_geo_list(
            coverage.missing, geo_metadata, include_ids=True
        )
        missing_detail = f'missing: {missing_geos}'
      add(
          'warn' if coverage.missing else 'pass',
          f'{len(coverage.matched)} of {total} geos matched a boundary polygon',
          missing_detail,
      )

  qc = design.quality_check_result
  outlier_geos = (
      {str(geo) for geo in qc.outlier_geos} if qc is not None else set()
  )
  if design.constraints is not None:
    manual_excluded = {str(geo) for geo in design.constraints.excluded_geos}
  else:
    manual_excluded = {str(geo) for geo in design.excluded_geos}
    if qc is not None and qc.quality_check_config.exclude_geos_no_response:
      manual_excluded -= outlier_geos
  flagged_geos = outlier_geos - manual_excluded
  if manual_excluded:
    add(
        'info',
        f'Excluded by you: {_format_geo_list(manual_excluded, geo_metadata)}',
    )
  if flagged_geos:
    add(
        'warn',
        f'{report_text.plural(len(flagged_geos), "geo")} flagged by data'
        ' quality checks',
        _format_geo_list(flagged_geos, geo_metadata),
    )

  excluded_dates = set(design.excluded_dates)
  flagged_dates = (
      set(qc.outlier_dates) if qc is not None else set()
  ) - excluded_dates
  if excluded_dates:
    add(
        'warn',
        f'{report_text.plural(len(excluded_dates), "pretest date")} excluded',
    )
  if flagged_dates:
    add(
        'warn',
        f'{report_text.plural(len(flagged_dates), "pretest date")} flagged by'
        ' data quality checks',
    )
  if not excluded_dates and not flagged_dates:
    add('pass', 'No pretest dates excluded')

  return formatter.SectionSpec(
      title='Design checks', checks=checks, candidate=summary.design_id
  )


def _candidate_next_steps(
    cand: _Candidate,
    *,
    schedule: report_data.DesignSchedule | None,
    ramp_days: int,
    cooldown_days: int,
) -> formatter.SectionSpec:
  """Builds the technical `Next steps` list and inline Copy ID button."""
  summary = cand.summary
  _, cand_start = _candidate_timing(cand, schedule, ramp_days)
  if cand_start is not None:
    granularity = (
        cand.design.design_config.time_granularity
        if cand.design.design_config is not None
        else api.TimeGranularity.DAILY
    )
    interval_days = api.GRANULARITY_SPECS[granularity].interval_days
    # Weekly rows are keyed by period start date, so step to the final
    # included period start rather than the last calendar day.
    end_offset_days = (
        (cand.duration_days - 1 + cooldown_days) // interval_days
    ) * interval_days
    analysis_end = cand_start + datetime.timedelta(days=end_offset_days)
    readout_step = (
        'Then run analyze() with an AnalysisConfig using this design,'
        f" analysis_start_date='{cand_start.isoformat()}', and"
        f" analysis_end_date='{analysis_end.isoformat()}'."
    )
  else:
    readout_step = (
        'Then run analyze() with an AnalysisConfig using this design,'
        ' analysis_start_date, and analysis_end_date.'
    )
  core_steps = _candidate_launch_steps(
      cand,
      schedule=schedule,
      ramp_days=ramp_days,
      cooldown_days=cooldown_days,
      readout_step=readout_step,
  )
  return formatter.SectionSpec(
      title='Next steps',
      paragraphs=(
          formatter.ParagraphSpec(
              text=f'1. Save the design ID of {summary.name}:',
              buttons=(
                  formatter.Button(
                      'Copy design ID', summary.design_id, action='copy'
                  ),
              ),
          ),
          *(
              formatter.ParagraphSpec(text=f'{idx}. {step}')
              for idx, step in enumerate(core_steps, start=2)
          ),
      ),
      candidate=summary.design_id,
  )


def design_checks_card(
    design_set: api.DesignSet,
    *,
    goals: report_data.DesignGoals,
    summaries: Sequence[report_data.CandidateSummary] | None = None,
    schedule: report_data.DesignSchedule | None = None,
    ramp_days: int = 0,
    cooldown_days: int = 0,
    currency_symbol: str = '',
    geo_metadata: Mapping[str, str] | None = None,
    map_config: maps.MapConfig | None = None,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 4 (`Design checks and next steps`) for a `DesignSet`."""
  candidates, effective_ramp, effective_cooldown = _prepare_candidates(
      design_set,
      goals=goals,
      summaries=summaries,
      schedule=schedule,
      ramp_days=ramp_days,
      cooldown_days=cooldown_days,
      currency_symbol=currency_symbol,
  )
  coverage_by_locs: dict[frozenset[str], summarizer_base.BoundaryCoverage] = {}
  if map_config is not None:
    for locs in {report_data.design_geos(c.design) for c in candidates}:
      coverage_by_locs[locs] = summarizer_base.boundary_coverage(
          locs, map_config
      )
  names = geo_metadata or {}
  blocks: list[formatter.Spec] = []
  for cand in candidates:
    blocks.append(_spend_callout(cand))
    blocks.append(
        formatter.RowSpec(
            specs=(
                _candidate_checks(
                    cand,
                    geo_metadata=names,
                    coverage=coverage_by_locs.get(
                        report_data.design_geos(cand.design)
                    ),
                ),
                _candidate_next_steps(
                    cand,
                    schedule=schedule,
                    ramp_days=effective_ramp,
                    cooldown_days=effective_cooldown,
                ),
            ),
            candidate=cand.summary.design_id,
        )
    )
  return (
      formatter.CardSpec(
          id='design-details',
          title=report_text.DESIGN_CHECKS_TITLE,
          report_view='full_only',
      ),
      tuple(blocks),
  )


def _filename_tags(candidates: Sequence[_Candidate]) -> list[str]:
  """Returns unique ASCII-safe filename tags, using 8-char prefixes if unique."""
  safe_ids = [
      ''.join(
          ch
          for ch in c.summary.design_id
          if ch.isascii() and (ch.isalnum() or ch in ('-', '_'))
      )
      for c in candidates
  ]
  short_tags = [
      safe[:8] or f'option_{c.summary.rank}'
      for c, safe in zip(candidates, safe_ids, strict=True)
  ]
  if len(set(short_tags)) == len(short_tags):
    return short_tags
  full_tags = [
      safe or f'option_{c.summary.rank}'
      for c, safe in zip(candidates, safe_ids, strict=True)
  ]
  if len(set(full_tags)) == len(full_tags):
    return full_tags
  return [
      f'{tag}_{c.summary.rank}'
      for c, tag in zip(candidates, full_tags, strict=True)
  ]


def _candidate_roster_blocks(
    cand: _Candidate,
    *,
    geo_metadata: Mapping[str, str],
    include_note: bool = True,
) -> tuple[formatter.Spec, ...]:
  """Builds the collapsible geo roster and optional note for one candidate."""
  summary = cand.summary
  roster_rows: list[list[str]] = []
  for group in report_data.geo_roster(cand.design):
    ordered = sorted(
        group.locations, key=lambda loc: (geo_metadata.get(loc, loc), loc)
    )
    geo_names = ', '.join(geo_metadata.get(loc, loc) for loc in ordered)
    roster_rows.append([
        group.label,
        str(len(group.locations)),
        report_text.format_percent(group.share),
        geo_names,
    ])
  table = formatter.TableSpec(
      id=f'roster-table-{summary.rank}',
      title=report_text.roster_title(summary.name),
      column_headers=(
          'Group',
          'Count',
          'Share of pretest conversions',
          'Geos (A–Z)',
      ),
      row_values=roster_rows,
      collapsed_summary=report_text.SHOW_ALL_GEOS_SUMMARY,
      candidate=summary.design_id,
  )
  if not include_note:
    return (table,)
  note = formatter.TextSpec(
      report_text.roster_note(summary.name, summary.rank),
      detail=True,
      candidate=summary.design_id,
  )
  return note, table


def candidate_details_card(
    design_set: api.DesignSet,
    *,
    goals: report_data.DesignGoals,
    summaries: Sequence[report_data.CandidateSummary] | None = None,
    currency_symbol: str = '',
    geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
    targeting_map: pd.DataFrame | report_data.TargetingIndex | None = None,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 5 (`Candidate details and export`) for a `DesignSet`."""
  candidates, _, _ = _prepare_candidates(
      design_set,
      goals=goals,
      summaries=summaries,
      schedule=None,
      ramp_days=0,
      cooldown_days=0,
      currency_symbol=currency_symbol,
  )
  targeting_index = (
      targeting_map
      if isinstance(targeting_map, report_data.TargetingIndex)
      else report_data.index_targeting_map(targeting_map)
  )
  names = report_data.normalize_geo_metadata(geo_metadata)

  blocks: list[formatter.Spec] = []
  goal_statuses = [
      report_text.candidate_goals_status(
          c.summary.meets_mde, c.summary.meets_budget, c.summary.meets_cpic
      )
      for c in candidates
  ]
  multiple = len(candidates) > 1
  for cand in candidates:
    blocks.extend(
        _candidate_roster_blocks(
            cand, geo_metadata=names, include_note=multiple
        )
    )

  has_chance = any(c.metrics.chance is not None for c in candidates)
  has_goals = any(goal_statuses)
  spend_labels = {c.spend_label for c in candidates}
  if len(spend_labels) == 1:
    spend_header = next(iter(spend_labels))
  else:
    spend_header = report_text.spend_terms(
        None, has_go_dark=_has_go_dark(c.summary for c in candidates)
    ).label

  headers: list[str] = ['Option']
  if has_chance:
    headers.append('Chance')
  headers.extend(('MDE', spend_header, 'Treatment geos'))
  if has_goals:
    headers.append('Goals')

  table_rows: list[list[str | formatter.Badge]] = []
  row_ids: list[str] = []
  row_tones: list[formatter.Tone] = []
  row_buttons: list[list[formatter.Button]] = []
  any_targeting = False

  for cand, goal_status, tag in zip(
      candidates, goal_statuses, _filename_tags(candidates), strict=True
  ):
    summary = cand.summary
    row: list[str | formatter.Badge] = [summary.name]
    if has_chance:
      chance = cand.metrics.chance
      chance_label = report_text.chance_cell(chance)
      if chance is not None:
        row.append(
            formatter.Badge(
                chance_label,
                tone=_CHANCE_TONES[report_text.chance_tier(chance)],
            )
        )
      else:
        row.append(chance_label)
    row.extend((
        report_text.format_percent(summary.max_mde),
        cand.text.candidate_spend_cell(cand.changes, summary.total_spend),
        str(cand.split.n_treatment),
    ))
    if has_goals:
      row.append(goal_status)
      if not goal_status:
        row_tones.append('neutral')
      else:
        row_tones.append('success' if summary.feasible else 'warning')
    table_rows.append(row)
    row_ids.append(summary.design_id)

    geos_csv = formatter.to_csv(
        report_data.geo_csv_rows(cand.design, names),
        report_data.GEO_CSV_COLUMNS,
    )
    buttons = [
        formatter.Button(
            report_text.COPY_DESIGN_ID_LABEL, summary.design_id, action='copy'
        ),
        formatter.Button(
            report_text.GEOS_CSV_LABEL,
            geos_csv,
            filename=f'geox_design_{tag}.csv',
        ),
    ]
    if targeting_index is not None:
      t_cols, t_rows = report_data.targeting_csv_rows(
          cand.design, targeting_index, names
      )
      if t_rows:
        any_targeting = True
        buttons.append(
            formatter.Button(
                report_text.TARGETING_CSV_LABEL,
                formatter.to_csv(t_rows, t_cols),
                filename=f'geox_targeting_{tag}.csv',
            )
        )
    row_buttons.append(buttons)

  targeting_warnings: tuple[str, ...] | None = None
  if targeting_index is not None and not any_targeting:
    targeting_warnings = (
        'No targeting_map rows matched any geo in these designs, so Targeting'
        ' CSV exports were omitted.',
    )
  blocks.append(
      formatter.TableSpec(
          id='candidates-table',
          title=report_text.CANDIDATES_TABLE_TITLE,
          column_headers=headers,
          row_values=table_rows,
          row_ids=row_ids if multiple else None,
          selectable=multiple,
          row_tones=row_tones if has_goals else None,
          row_buttons=row_buttons,
          warnings=targeting_warnings,
          description=report_text.candidates_table_description(
              has_chance=has_chance, has_targeting=any_targeting
          ),
      )
  )
  return (
      formatter.CardSpec(
          id='candidates',
          title=report_text.CANDIDATE_DETAILS_TITLE,
          report_view='full_only',
      ),
      tuple(blocks),
  )


def executive_visuals_card(
    design_set: api.DesignSet,
    *,
    goals: report_data.DesignGoals,
    summaries: Sequence[report_data.CandidateSummary] | None = None,
    geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
    map_config: maps.MapConfig | None = None,
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 2 (`Where the test runs and what it can detect`)."""
  ranked = list(
      summaries
      if summaries is not None
      else report_data.design_summaries(design_set, goals)
  )
  if not ranked:
    raise ValueError('design_set must contain at least one scored candidate.')

  names = report_data.normalize_geo_metadata(geo_metadata)
  designs_by_id = {
      summary.design_id: design_set.designs[summary.design_id]
      for summary in ranked
  }
  takeaways: dict[str, str] = {}
  excluded_by_candidate: list[tuple[str, str | None]] = []
  legends: list[formatter.LegendSpec] = []
  sensitivity_blocks: list[formatter.Spec] = []

  for summary in ranked:
    design = designs_by_id[summary.design_id]
    if map_config is not None:
      cell_splits = report_data.treatment_cell_splits(design, names)
      takeaways[summary.design_id] = report_text.geo_map_takeaway(
          [
              (c.label, c.n_geos, c.share, c.largest_geo, c.largest_share)
              for c in cell_splits
          ],
          n_control=len({str(g) for g in design.control_geos}),
      )
    excluded_note = None
    if design.excluded_geos:
      excluded_list = summarizer_base.format_geo_list(
          design.excluded_geos, names, max_items=5
      )
      excluded_note = f'Excluded geos: {excluded_list}'
    excluded_by_candidate.append((summary.design_id, excluded_note))
    legends.append(
        maps.assignment_legend(design, names, candidate=summary.design_id)
    )
    curve = report_data.sensitivity_curve(summary, design, goals)
    if curve is not None:
      subtitle = None
      if len(summary.cells) > 1:
        bottlenecks = [
            c.label
            for c in summary.cells.values()
            if math.isfinite(c.mde)
            and math.isclose(c.mde, curve.mde, rel_tol=1e-9, abs_tol=0.0)
        ]
        if len(bottlenecks) == 1:
          subtitle = f'Least-sensitive cell: {bottlenecks[0]}'
        elif bottlenecks:
          subtitle = f'Least-sensitive cells: {", ".join(bottlenecks)}'
      framing = charts.Framing(
          title=report_text.SENSITIVITY_TITLE,
          subtitle=subtitle,
          reading_guide=report_text.sensitivity_reading_guide(
              curve.mde,
              curve.target_power,
              curve.target_mde,
              curve.meets_mde,
          ),
          takeaway=report_text.sensitivity_takeaway(
              curve.mde,
              curve.target_power,
              curve.target_mde,
              curve.meets_mde,
          ),
      )
      sensitivity_blocks.append(
          summarizer_base.chart_spec(
              f'exec-sensitivity-{summary.rank}',
              design_charts.sensitivity_curve_chart(curve),
              framing,
              candidate=summary.design_id,
          )
      )
    else:
      sensitivity_blocks.append(
          formatter.CalloutSpec(
              title=report_text.SENSITIVITY_TITLE,
              text=(
                  'Sensitivity curve unavailable: MDE could not be evaluated'
                  ' for this candidate.'
              ),
              tone='warning',
              candidate=summary.design_id,
          )
      )

  unique_excluded = {note for _, note in excluded_by_candidate}
  if len(unique_excluded) == 1:
    shared_excluded = next(iter(unique_excluded))
    candidate_excluded_notes: list[formatter.Spec] = []
  else:
    shared_excluded = None
    candidate_excluded_notes = [
        formatter.TextSpec(note, detail=True, candidate=cand_id)
        for cand_id, note in excluded_by_candidate
        if note is not None
    ]

  blocks: list[formatter.Spec] = [
      formatter.CalloutSpec(report_text.EXECUTIVE_VISUALS_INTRO, tone='neutral')
  ]
  if map_config is None:
    blocks.append(
        formatter.CalloutSpec(
            title='Map boundaries not configured',
            text=(
                'Pass map_config and geo_metadata from'
                ' map_config_from_table(...) to render the region boundary map.'
            ),
        )
    )
    blocks.append(formatter.RowSpec([*legends, *sensitivity_blocks]))
    if shared_excluded is not None:
      blocks.append(formatter.TextSpec(shared_excluded, detail=True))
    blocks.extend(candidate_excluded_notes)
  else:
    map_chart = maps.assignment_map(
        designs_by_id,
        map_config,
        names,
        selected_design_id=ranked[0].design_id,
    )
    all_locations = set().union(
        *(report_data.design_geos(d) for d in designs_by_id.values())
    )
    missing_warning = summarizer_base.missing_boundaries_warning(
        all_locations, map_config, names
    )
    warnings = [missing_warning] if missing_warning else None
    has_pretest = any(
        not report_data.design_geos(d).isdisjoint(
            report_data.conversion_totals_by_geo(d.data, d.excluded_dates)
        )
        for d in designs_by_id.values()
    )
    map_guide = report_text.geo_map_reading_guide(has_pretest_data=has_pretest)
    unique_takeaways = set(takeaways.values())
    if len(unique_takeaways) == 1:
      map_framing = charts.Framing(
          title=report_text.GEO_MAP_TITLE,
          reading_guide=map_guide,
          takeaway=next(iter(unique_takeaways)),
      )
      candidate_descriptions = None
    else:
      map_framing = charts.Framing(
          title=report_text.GEO_MAP_TITLE,
          reading_guide=map_guide,
      )
      candidate_descriptions = takeaways
    map_spec = summarizer_base.chart_spec(
        'exec-geo-map',
        map_chart,
        map_framing,
        candidate_descriptions=candidate_descriptions,
        legends=legends,
    )
    infos = [shared_excluded] if shared_excluded else None
    blocks.append(
        formatter.RowSpec(
            [map_spec, *sensitivity_blocks],
            warnings=warnings,
            infos=infos,
        )
    )
    blocks.extend(candidate_excluded_notes)

  return (
      formatter.CardSpec(
          id='executive-visuals',
          title=report_text.EXECUTIVE_VISUALS_TITLE,
          report_view='executive_only',
      ),
      tuple(blocks),
  )


def _shared_experiment_type(
    summaries: Sequence[report_data.CandidateSummary],
) -> api.ExperimentType | None:
  """Experiment type shared by all single-cell candidates, else None."""
  experiment_types = {_single_cell_type(summary) for summary in summaries}
  return experiment_types.pop() if len(experiment_types) == 1 else None


def _ranked_table(
    metrics: Sequence[report_data.CandidateMetrics],
    goals: report_data.DesignGoals,
    spend_label: str,
    currency_symbol: str,
) -> formatter.TableSpec:
  """The ranked candidates, one selectable row each."""
  with_chance = any(m.chance is not None for m in metrics)
  has_target_cpic = _has_target_cpic(goals)
  any_budget = goals.target_budget is not None and any(
      _has_holdback(m.summary) for m in metrics
  )
  rows = []
  for m in metrics:
    chance = (report_text.chance_cell(m.chance),) if with_chance else ()
    rows.append((
        report_text.option_label(m.summary.rank),
        *chance,
        *report_text.candidate_cells(
            mde=m.summary.max_mde,
            spend=m.summary.total_spend,
            max_cpic=m.max_cpic,
            treatment_share=m.treatment_share,
            r2=m.r2,
            min_r2=m.min_r2,
            currency_symbol=currency_symbol,
        ),
        report_text.AA_CELLS[m.aa_passed],
    ))
  return formatter.TableSpec(
      column_headers=report_text.ranked_table_headers(
          spend_label, with_chance=with_chance
      ),
      row_values=rows,
      title=report_text.RANKED_TABLE_TITLE,
      id='candidate-table',
      row_ids=[m.summary.design_id for m in metrics],
      selectable=True,
      # The tones colour the last column, the AA check.
      row_tones=[_GOAL_TONES[m.aa_passed] or 'neutral' for m in metrics],
      candidate_descriptions={
          m.summary.design_id: report_text.inspect_takeaway(
              m.summary.rank,
              m.chance,
              has_budget=(
                  goals.target_budget is not None and _has_holdback(m.summary)
              ),
              has_target_cpic=has_target_cpic,
          )
          for m in metrics
      },
      reading_guide=report_text.ranked_table_guide(
          with_chance=with_chance,
          has_budget=any_budget,
          has_target_cpic=has_target_cpic,
      ),
  )


def _tradeoff_spec(
    metrics: Sequence[report_data.CandidateMetrics],
    goals: report_data.DesignGoals,
    *,
    spend_label: str,
    spend_help: str,
    currency_symbol: str,
) -> formatter.ChartSpec | None:
  """The tradeoff chart (under its view toggle if any), or None if empty."""
  # An iCPA filled in from the design isn't the user's goal.
  target_cpic = goals.explicit_target_cpic
  chart = design_charts.tradeoff_chart(
      metrics,
      spend_label=spend_label,
      selected_design_id=metrics[0].summary.design_id,
      target_mde=goals.target_mde,
      target_cpic=target_cpic,
      currency_symbol=currency_symbol,
  )
  if chart is None:
    return None
  # The guide explains only the parts that the chart draws.
  parts = design_charts.tradeoff_parts(
      metrics,
      target_mde=goals.target_mde,
      target_cpic=target_cpic,
  )
  takeaways = {}
  for m in metrics:
    takeaways[m.summary.design_id] = report_text.tradeoff_takeaway(
        m.summary.rank,
        mde=m.summary.max_mde,
        spend=m.summary.total_spend,
        spend_label=spend_label,
        # Like the ideal zone, only the user's own goals are named.
        meets_goals=_meets_explicit_goals(m.summary, goals),
        currency_symbol=currency_symbol,
    )
  return summarizer_base.chart_spec(
      'tradeoff-chart',
      chart,
      charts.Framing(
          title=report_text.TRADEOFF_TITLE,
          reading_guide=report_text.tradeoff_guide(
              spend_label,
              spend_help,
              cpic_view=parts.cpic_view,
              mde_zone=parts.mde_zone,
              cpic_zone=parts.cpic_zone,
              cpic_partial=parts.cpic_partial,
          ),
      ),
      candidate_descriptions=takeaways,
  )


def _largest_geos_spec(
    designs: Mapping[str, api.Design],
    metrics: Sequence[report_data.CandidateMetrics],
    names: Mapping[str, str],
) -> formatter.ChartSpec | None:
  """The largest geos chart, or None without pretest conversions."""
  geos = {
      design_id: report_data.largest_geos(design)
      for design_id, design in designs.items()
  }
  if all(frame.empty for frame in geos.values()):
    return None
  labels = {
      design_id: list(report_data.group_labels(design).values())
      for design_id, design in designs.items()
  }
  has_spend = any(frame['spend_share'].notna().any() for frame in geos.values())
  # The takeaways name geos as the chart's y axis does.
  geo_names = design_charts.geo_labels(
      list(
          itertools.chain.from_iterable(
              frame['location'] for frame in geos.values()
          )
      ),
      names,
  )
  takeaways = {}
  for m in metrics:
    design_id = m.summary.design_id
    frame = geos[design_id]
    if frame.empty:
      continue
    spend_gaps: list[tuple[str, float]] | None = None
    if frame['spend_share'].notna().any():
      gaps = frame[frame['spend_gap']]
      spend_gaps = [
          (geo_names[location], ratio)
          for location, ratio in zip(gaps['location'], gaps['spend_ratio'])
      ]
    takeaways[design_id] = report_text.largest_geos_takeaway(
        m.summary.rank,
        n_treatment=int(frame['group'].isin(labels[design_id]).sum()),
        n_geos=len(frame),
        gaps=spend_gaps,
    )
  chart = design_charts.largest_geos_chart(
      geos,
      names,
      treatment_labels=list(labels.values()),
      selected_design_id=metrics[0].summary.design_id,
      has_spend=has_spend,
  )
  return summarizer_base.chart_spec(
      'largest-geos',
      chart,
      charts.Framing(
          title=report_text.largest_geos_title(has_spend),
          reading_guide=report_text.largest_geos_guide(
              max(len(frame) for frame in geos.values()),
              has_spend,
              report_data.SPEND_GAP_RATIO,
          ),
      ),
      candidate_descriptions=takeaways,
  )


def _aa_drift_spec(
    designs: Mapping[str, api.Design],
    metrics: Sequence[report_data.CandidateMetrics],
    *,
    multi_cell: bool,
    is_weekly: bool,
) -> formatter.ChartSpec | None:
  """The AA drift chart, or None if no candidate has an AA drift."""
  drifts = {
      design_id: report_data.aa_drift(design)
      for design_id, design in designs.items()
  }
  takeaways = {}
  without_series = []
  guide = None
  for m in metrics:
    design = designs[m.summary.design_id]
    cells = drifts[m.summary.design_id]
    # Only designs with a config have an AA drift.
    config = design.design_config
    if config is None:
      continue
    if not cells:
      without_series.append(m.summary.design_id)
      continue
    dates = cells[0].frame['date']
    takeaways[m.summary.design_id] = report_text.aa_drift_takeaway(
        m.summary.rank,
        (dates.iloc[0].date(), dates.iloc[-1].date()),
        [(c.cell, c.drift, c.share_of_mde, c.p_value) for c in cells],
        m.aa_passed,
        m.alpha,
    )
    # The guide describes the AA window of the best-ranked candidate.
    if guide is None:
      guide = report_text.aa_chart_guide(
          report_text.duration_label(
              config.experiment_duration.days,
              is_weekly=report_data.is_weekly_design(design),
          ),
          m.alpha,
          multi_cell,
      )
  if not takeaways:
    return None
  # Candidates without the series (e.g. loaded from JSON) say why their chart
  # is empty.
  for design_id in without_series:
    takeaways[design_id] = report_text.NO_PRETEST_SERIES_NOTE
  return summarizer_base.chart_spec(
      'aa-drift',
      design_charts.aa_drift_chart(
          drifts,
          selected_design_id=metrics[0].summary.design_id,
          multi_cell=multi_cell,
          is_weekly=is_weekly,
      ),
      charts.Framing(title=report_text.AA_CHART_TITLE, reading_guide=guide),
      candidate_descriptions=takeaways,
  )


def _fit_takeaway(
    metrics: report_data.CandidateMetrics, fit: pd.DataFrame
) -> str:
  """Pretest fit takeaway of a candidate, or why its fit chart is empty."""
  # Candidates without the series (e.g. loaded from JSON) say why.
  if fit.empty:
    return report_text.NO_PRETEST_SERIES_NOTE
  return report_text.fit_takeaway(
      metrics.summary.rank,
      r2=metrics.r2,
      min_r2=metrics.min_r2,
      passed=metrics.fit_passed,
  )


def _pretest_check_blocks(
    designs: Mapping[str, api.Design],
    metrics: Sequence[report_data.CandidateMetrics],
) -> list[formatter.Spec]:
  """The pretest fit and AA drift charts, or a note without their series."""
  fits = {
      design_id: report_data.pretest_fit(design)
      for design_id, design in designs.items()
  }
  if all(frame.empty for frame in fits.values()):
    return [formatter.TextSpec(report_text.NO_PRETEST_SERIES_NOTE, detail=True)]
  multi_cell = any(len(m.summary.cells) > 1 for m in metrics)
  is_weekly = any(map(report_data.is_weekly_design, designs.values()))
  fit_spec = summarizer_base.chart_spec(
      'pretest-fit',
      design_charts.pretest_fit_chart(
          fits,
          selected_design_id=metrics[0].summary.design_id,
          multi_cell=multi_cell,
          is_weekly=is_weekly,
      ),
      charts.Framing(
          title=report_text.FIT_CHART_TITLE,
          reading_guide=report_text.fit_chart_guide(multi_cell),
      ),
      candidate_descriptions={
          m.summary.design_id: _fit_takeaway(m, fits[m.summary.design_id])
          for m in metrics
      },
  )
  return [
      formatter.RowSpec([
          fit_spec,
          _aa_drift_spec(
              designs, metrics, multi_cell=multi_cell, is_weekly=is_weekly
          ),
      ])
  ]


def _power_simulator_blocks(
    design_set: api.DesignSet,
    *,
    goals: report_data.DesignGoals,
    summaries: Sequence[report_data.CandidateSummary],
    currency_symbol: str,
) -> tuple[formatter.Spec, ...]:
  """Builds the `What if the spend or target CpIC changes?` blocks.

  Args:
    design_set: Output of `run_design`.
    goals: The goals that `summaries` were ranked against.
    summaries: Ranked candidates from `report_data.design_summaries`.
    currency_symbol: Currency prefix of spends and iCPAs.

  Returns:
    The `full_only` heading, a note for each candidate the simulator skips
    (shown only while that candidate is selected, since its chart is empty),
    the simulator chart, and the target-iCPA tip; or `()` when no candidate
    has usable simulator inputs. The heading comes first so the simulator
    controls sit under it.
  """
  simulator = report_data.power_simulator(design_set, summaries, goals)
  if simulator is None:
    return ()
  chart = design_charts.power_simulator_chart(
      simulator, currency_symbol=currency_symbol
  )
  simulated = {cell.design_id for cell in simulator.cells}
  skipped = tuple(
      summary.design_id
      for summary in summaries
      if summary.design_id not in simulated
  )
  skipped_notes = tuple(
      formatter.CalloutSpec(
          text=report_text.SIMULATOR_UNAVAILABLE_NOTE,
          tone='info',
          candidate=design_id,
          report_view='full_only',
      )
      for design_id in skipped
  )
  return (
      formatter.SectionSpec(
          title=report_text.SIMULATOR_TITLE, report_view='full_only'
      ),
      # A skipped candidate shows only its note; the chart and tip hide
      # while it is selected.
      *skipped_notes,
      formatter.ChartSpec(
          id='power-simulator',
          chart_json=charts.to_json(chart),
          reading_guide=report_text.SIMULATOR_GUIDE,
          css_class='geox-simulator',
          report_view='full_only',
          hidden_for=skipped,
      ),
      formatter.CalloutSpec(
          title=report_text.SIMULATOR_TIP_TITLE,
          text=report_text.simulator_icpa_tip(
              has_heavy_up=simulator.has_heavy_up
          ),
          tone='warning',
          links=(
              (
                  report_text.SIMULATOR_CHOOSE_LINK_LABEL,
                  report_text.DOCS_TROUBLESHOOTING,
              ),
              (
                  report_text.SIMULATOR_GLOSSARY_LINK_LABEL,
                  report_text.DOCS_GLOSSARY_CPIC,
              ),
          ),
          report_view='full_only',
          hidden_for=skipped,
      ),
  )


def candidate_comparison_card(
    design_set: api.DesignSet,
    *,
    goals: report_data.DesignGoals,
    summaries: Sequence[report_data.CandidateSummary],
    names: Mapping[str, str],
    map_blocks: Sequence[formatter.Spec] = (),
    currency_symbol: str = '',
) -> tuple[formatter.CardSpec, tuple[formatter.Spec, ...]]:
  """Builds Card 3 (`Compare candidate designs`) of the design report.

  Every block follows the candidate selected in the ranked table or the
  tradeoff chart. A single candidate has nothing to compare, so its card has
  no cue, ranked table, or tradeoff chart. The power simulator (Card 3b)
  ends the card so users can test what-if spend and iCPA values for the
  selected candidate after reviewing it.

  Args:
    design_set: Output of `run_design`.
    goals: The goals that `summaries` were ranked against.
    summaries: Ranked candidates from `report_data.design_summaries`; the
      first is selected when the page opens.
    names: Display name per geo location.
    map_blocks: Assignment map and legend blocks of the candidates, shown
      beside the largest geos.
    currency_symbol: Currency prefix of spends and iCPAs.

  Returns:
    `(card_spec, blocks)` ready for `BaseSummarizer._render_html(...)`.

  Raises:
    ValueError: If `summaries` is empty.
  """
  if not summaries:
    raise ValueError('summaries must contain at least one candidate.')
  metrics = report_data.candidate_metrics(design_set, summaries, goals)
  designs = {s.design_id: design_set.designs[s.design_id] for s in summaries}
  spend_label, spend_help = report_text.spend_definition(
      _shared_experiment_type(summaries), has_go_dark=_has_go_dark(summaries)
  )
  # A single candidate has nothing to compare or select, so its card skips
  # the ranked table and the tradeoff chart.
  comparison: formatter.RowSpec | None = None
  if len(metrics) > 1:
    comparison = formatter.RowSpec([
        _ranked_table(metrics, goals, spend_label, currency_symbol),
        _tradeoff_spec(
            metrics,
            goals,
            spend_label=spend_label,
            spend_help=spend_help,
            currency_symbol=currency_symbol,
        ),
    ])
  # The map and its legend stack in one column beside the largest geos.
  geo_blocks = [
      formatter.RowSpec(map_blocks) if map_blocks else None,
      _largest_geos_spec(designs, metrics, names),
  ]
  blocks: list[formatter.Spec | None] = [
      comparison,
      formatter.RowSpec(geo_blocks) if any(geo_blocks) else None,
      *_pretest_check_blocks(designs, metrics),
      # The what-if simulator (Card 3b) closes the card.
      *_power_simulator_blocks(
          design_set,
          goals=goals,
          summaries=summaries,
          currency_symbol=currency_symbol,
      ),
  ]
  return (
      formatter.CardSpec(
          id='comparison',
          title=report_text.COMPARISON_TITLE,
          report_view='full_only',
          cue=None if comparison is None else report_text.COMPARISON_CUE,
      ),
      tuple(block for block in blocks if block is not None),
  )
