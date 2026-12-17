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

"""Base HTML report summarizer and shared geo/card helpers."""

import base64
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import json
from typing import Any, overload

import altair as alt
from meridian_geox import api
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations.templates import formatter
import pandas as pd

_MAX_MISSING_GEOS = 5


def _design_locations(design: api.Design) -> set[str]:
  """Returns all geo locations referenced by `design`."""
  locations = {str(geo) for geo in design.control_geos}
  locations.update(str(geo) for geo in design.excluded_geos)
  for cell_design in design.designs.values():
    locations.update(str(geo) for geo in cell_design.treatment_geos)
  return locations


@dataclasses.dataclass(frozen=True)
class BoundaryCoverage:
  """Coverage of geo locations by a `MapConfig`'s polygons."""

  matched: tuple[str, ...]
  missing: tuple[str, ...]


def boundary_coverage(
    locations: Iterable[str], map_config: maps.MapConfig
) -> BoundaryCoverage:
  """Splits `locations` into those matched and missing in `map_config`."""
  data_uri_prefix = 'data:application/json;base64,'
  uri = map_config.feature_collection_uri
  feature_locations: set[str] = set()
  if uri.startswith(data_uri_prefix):
    try:
      collection = json.loads(
          base64.b64decode(uri.removeprefix(data_uri_prefix))
      )
      feature_locations = {
          str(feature['properties']['location'])
          for feature in collection.get('features', ())
      }
    except (AttributeError, KeyError, TypeError, ValueError):
      # Malformed or non-GeoJSON data URIs have no extractable polygons.
      feature_locations = set()
  unique_locations = sorted({str(location) for location in locations})
  return BoundaryCoverage(
      matched=tuple(
          location
          for location in unique_locations
          if location in feature_locations
      ),
      missing=tuple(
          location
          for location in unique_locations
          if location not in feature_locations
      ),
  )


def format_geo_list(
    locations: Iterable[str],
    names: Mapping[str, str],
    *,
    include_ids: bool = False,
    max_items: int | None = None,
) -> str:
  """Formats sorted, deduplicated geo display names as a comma list.

  Args:
    locations: Geo locations.
    names: Display name per location; geos without one show their location.
    include_ids: Whether to add the location after each display name.
    max_items: Most geos to name; the others are counted as 'and N more'.

  Returns:
    The list, e.g. 'Berlin (1), Ulm (2), and 3 more'.
  """
  unique_locations = sorted(
      {str(location) for location in locations},
      key=lambda loc: (names.get(loc, loc), loc),
  )
  shown = unique_locations[:max_items]
  formatted_geos = []
  for location in shown:
    name = names.get(location, location)
    formatted_geos.append(
        f'{name} ({location})' if include_ids and name != location else name
    )
  if len(unique_locations) > len(shown):
    formatted_geos.append(f'and {len(unique_locations) - len(shown)} more')
  return ', '.join(formatted_geos)


def missing_boundaries_warning(
    locations: Iterable[str],
    map_config: maps.MapConfig,
    names: Mapping[str, str],
) -> str | None:
  """Warning naming the geos of `locations` without a boundary polygon.

  Args:
    locations: Geo locations drawn on the map.
    map_config: The map's boundary polygons.
    names: Display name per location.

  Returns:
    The warning, or None if every location has a polygon.
  """
  missing = boundary_coverage(locations, map_config).missing
  if not missing:
    return None
  return report_text.missing_boundaries_warning(
      len(missing),
      format_geo_list(
          missing, names, include_ids=True, max_items=_MAX_MISSING_GEOS
      ),
  )


@overload
def chart_spec(
    chart_id: str,
    chart: alt.TopLevelMixin,
    framing: charts.Framing,
    **kwargs: Any,
) -> formatter.ChartSpec:
  ...


@overload
def chart_spec(
    chart_id: str,
    chart: alt.TopLevelMixin | None,
    framing: charts.Framing,
    **kwargs: Any,
) -> formatter.ChartSpec | None:
  ...


def chart_spec(
    chart_id: str,
    chart: alt.TopLevelMixin | None,
    framing: charts.Framing,
    **kwargs: Any,
) -> formatter.ChartSpec | None:
  """Converts an optional Altair chart and `Framing` into a `ChartSpec`."""
  if chart is None:
    return None
  return formatter.ChartSpec(
      id=chart_id,
      chart_json=charts.to_json(chart, framing),
      description=framing.takeaway,
      reading_guide=framing.reading_guide,
      **kwargs,
  )


def _clean_messages(messages: Sequence[str], name: str) -> tuple[str, ...]:
  if isinstance(messages, (str, bytes, Mapping)):
    raise TypeError(
        f'{name} must be a sequence of strings, not {type(messages).__name__}.'
    )
  return tuple(msg for msg in messages if msg.strip())


def geo_assignment_blocks(
    designs: api.Design | Mapping[str, api.Design],
    *,
    chart_id: str,
    framing: charts.Framing,
    geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
    map_config: maps.MapConfig | None = None,
    data: pd.DataFrame | None = None,
    selected_design_id: str | None = None,
    report_view: formatter.ReportView = 'all_views',
    response_is_value: bool = False,
    currency_symbol: str = '',
    extra_warnings: Sequence[str] = (),
    extra_infos: Sequence[str] = (),
) -> Sequence[formatter.Spec]:
  """Builds geo-assignment map (or setup note) and legend blocks."""
  normalized_metadata = report_data.normalize_geo_metadata(geo_metadata)
  clean_warnings = _clean_messages(extra_warnings, 'extra_warnings')
  clean_infos = _clean_messages(extra_infos, 'extra_infos')
  if isinstance(designs, api.Design):
    if selected_design_id is not None:
      raise ValueError(
          'selected_design_id applies only when `designs` is a mapping.'
      )
    design_items: list[tuple[str | None, api.Design]] = [(None, designs)]
  else:
    if not designs:
      raise ValueError('designs mapping cannot be empty.')
    if selected_design_id is not None and selected_design_id not in designs:
      raise ValueError(
          f'selected_design_id {selected_design_id!r} not found in designs.'
      )
    design_items = list(designs.items())

  excluded_by_candidate: list[tuple[str | None, str | None]] = []
  legends = []
  for candidate_id, design in design_items:
    note = None
    if design.excluded_geos:
      geos = format_geo_list(design.excluded_geos, normalized_metadata)
      note = f'Excluded geos: {geos}'
    excluded_by_candidate.append((candidate_id, note))
    legends.append(
        maps.assignment_legend(
            design,
            normalized_metadata,
            data=data,
            candidate=candidate_id,
            report_view=report_view,
            response_is_value=response_is_value,
        )
    )

  unique_notes = {note for _, note in excluded_by_candidate}
  if len(unique_notes) == 1:
    excluded_note = next(iter(unique_notes))
    candidate_notes: list[formatter.Spec] = []
  else:
    excluded_note = None
    candidate_notes = [
        formatter.TextSpec(
            note,
            detail=True,
            candidate=candidate_id,
            report_view=report_view,
        )
        for candidate_id, note in excluded_by_candidate
        if note is not None
    ]

  if map_config is None:
    blocks: list[formatter.Spec] = [
        formatter.CalloutSpec(
            title='Map boundaries not configured',
            text=(
                'Pass `map_config` and `geo_metadata` from'
                ' `map_config_from_table(...)` to render the region boundary'
                ' map.'
            ),
            report_view=report_view,
        ),
    ]
    for warning in clean_warnings:
      blocks.append(
          formatter.CalloutSpec(
              warning, tone='warning', report_view=report_view
          )
      )
    if excluded_note is not None:
      blocks.append(
          formatter.TextSpec(
              excluded_note, detail=True, report_view=report_view
          )
      )
    for info in clean_infos:
      blocks.append(
          formatter.TextSpec(info, detail=True, report_view=report_view)
      )
    blocks.extend(candidate_notes)
    blocks.extend(legends)
    if framing.takeaway and len(design_items) == 1:
      blocks.append(
          formatter.TextSpec(
              framing.takeaway,
              takeaway=True,
              candidate=design_items[0][0],
              report_view=report_view,
          )
      )
    return blocks

  map_chart = maps.assignment_map(
      designs,
      map_config,
      normalized_metadata,
      data=data,
      selected_design_id=selected_design_id,
      response_is_value=response_is_value,
      currency_symbol=currency_symbol,
  )
  all_locations: set[str] = set()
  for _, design in design_items:
    all_locations.update(_design_locations(design))
  warnings: list[str] = []
  missing_warning = missing_boundaries_warning(
      all_locations, map_config, normalized_metadata
  )
  if missing_warning is not None:
    warnings.append(missing_warning)
  warnings.extend(clean_warnings)
  infos = (
      [excluded_note, *clean_infos]
      if excluded_note is not None
      else list(clean_infos)
  )
  map_spec = chart_spec(
      chart_id,
      map_chart,
      framing,
      warnings=warnings or None,
      infos=infos or None,
      report_view=report_view,
  )
  return [
      formatter.RowSpec([map_spec, *legends], report_view=report_view),
      *candidate_notes,
  ]


class BaseSummarizer:
  """Shared foundation for the GeoX design and analysis HTML summarizers."""

  def __init__(
      self,
      *,
      geo_metadata: Mapping[str, str] | pd.DataFrame | None = None,
      map_config: maps.MapConfig | None = None,
  ):
    """Stores normalized geo metadata and optional map configuration."""
    self._geo_metadata = report_data.normalize_geo_metadata(geo_metadata)
    self._map_config = map_config

  def _render_html(
      self,
      *,
      title: str,
      subtitle: str,
      chips: Sequence[formatter.ChipSpec],
      cards: Sequence[
          tuple[formatter.CardSpec, Sequence[formatter.Spec | None]] | None
      ],
      default_candidate: str | None = None,
  ) -> str:
    """Renders non-`None` cards and page metadata into one HTML string."""
    template_env = formatter.create_template_env()
    rendered_cards = [
        formatter.create_card_html(template_env, *entry)
        for entry in cards
        if entry is not None
    ]
    return formatter.create_summary_html(
        template_env,
        title,
        rendered_cards,
        subtitle=subtitle,
        chips=chips,
        default_candidate=default_candidate,
    )

  def _chart_spec(
      self,
      chart_id: str,
      chart: alt.TopLevelMixin,
      framing: charts.Framing,
      **kwargs: Any,
  ) -> formatter.ChartSpec:
    return chart_spec(chart_id, chart, framing, **kwargs)

  def _region_chip(
      self, design: api.Design | None = None
  ) -> formatter.ChipSpec | None:
    """Returns Region chip using `design` or map count, or `None`."""
    if self._map_config is None:
      return None
    n_geos = (
        len(_design_locations(design))
        if design is not None
        else self._map_config.n_geos
    )
    count = f'{n_geos} geo' if n_geos == 1 else f'{n_geos} geos'
    value = (
        f'{self._map_config.region_name} ({count})'
        if self._map_config.region_name
        else count
    )
    return formatter.ChipSpec('Region', value)

  def _experiment_type_chip(self, design: api.Design) -> formatter.ChipSpec:
    """Returns a header chip describing single- or multi-cell test types."""
    types_by_cell = report_data.experiment_types(design)
    if len(types_by_cell) == 1:
      terms = report_text.spend_terms(next(iter(types_by_cell.values())))
      return formatter.ChipSpec(
          'Type', f'{terms.type_label} · {terms.explanation}'
      )
    labels = report_data.group_labels(design)
    cell_descriptions = [
        f'{report_text.short_label(labels[cell])} '
        f'{report_text.spend_terms(experiment_type).type_label.lower()}'
        for cell, experiment_type in types_by_cell.items()
    ]
    return formatter.ChipSpec('Types', ', '.join(cell_descriptions))

  def _geo_assignment_blocks(
      self,
      designs: api.Design | Mapping[str, api.Design],
      *,
      chart_id: str,
      framing: charts.Framing,
      data: pd.DataFrame | None = None,
      selected_design_id: str | None = None,
      report_view: formatter.ReportView = 'all_views',
      response_is_value: bool = False,
      extra_warnings: Sequence[str] = (),
      extra_infos: Sequence[str] = (),
  ) -> Sequence[formatter.Spec]:
    """Builds the geo-assignment map (or setup note) and legend blocks."""
    return geo_assignment_blocks(
        designs,
        chart_id=chart_id,
        framing=framing,
        geo_metadata=self._geo_metadata,
        map_config=self._map_config,
        data=data,
        selected_design_id=selected_design_id,
        report_view=report_view,
        response_is_value=response_is_value,
        extra_warnings=extra_warnings,
        extra_infos=extra_infos,
    )
