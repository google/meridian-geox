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

  def _geo_name(self, location: str) -> str:
    location_key = str(location)
    return self._geo_metadata.get(location_key, location_key)

  def _format_geo_list(
      self,
      locations: Iterable[str],
      *,
      include_ids: bool = False,
      max_items: int | None = None,
  ) -> str:
    """Formats sorted, deduplicated geo display names as a comma list."""
    unique_locations = sorted(
        {str(location) for location in locations},
        key=lambda loc: (self._geo_name(loc), loc),
    )
    shown = unique_locations[:max_items]
    formatted_geos = []
    for location in shown:
      name = self._geo_name(location)
      formatted_geos.append(
          f'{name} ({location})' if include_ids and name != location else name
      )
    if len(unique_locations) > len(shown):
      formatted_geos.append(f'and {len(unique_locations) - len(shown)} more')
    return ', '.join(formatted_geos)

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
  ) -> Sequence[formatter.Spec]:
    """Builds the geo-assignment map (or setup note) and legend blocks."""
    design_items: list[tuple[str | None, api.Design]] = (
        [(None, designs)]
        if isinstance(designs, api.Design)
        else list(designs.items())
    )
    if not design_items:
      raise ValueError('designs mapping cannot be empty.')

    excluded_by_candidate: list[tuple[str | None, str | None]] = []
    legends = []
    for candidate_id, design in design_items:
      excluded_by_candidate.append((
          candidate_id,
          f'Excluded geos: {self._format_geo_list(design.excluded_geos)}'
          if design.excluded_geos
          else None,
      ))
      legends.append(
          maps.assignment_legend(
              design,
              self._geo_metadata,
              data=data,
              candidate=candidate_id,
              report_view=report_view,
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

    if self._map_config is None:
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
      if excluded_note is not None:
        blocks.append(
            formatter.TextSpec(
                excluded_note, detail=True, report_view=report_view
            )
        )
      blocks.extend(candidate_notes)
      return blocks + legends

    map_chart = maps.assignment_map(
        designs,
        self._map_config,
        self._geo_metadata,
        data=data,
        selected_design_id=selected_design_id,
    )
    all_locations: set[str] = set()
    for _, design in design_items:
      all_locations.update(_design_locations(design))
    coverage = boundary_coverage(all_locations, self._map_config)
    warnings = None
    if coverage.missing:
      noun = 'geo has' if len(coverage.missing) == 1 else 'geos have'
      missing_geos = self._format_geo_list(
          coverage.missing, include_ids=True, max_items=_MAX_MISSING_GEOS
      )
      warnings = [
          f'{len(coverage.missing)} {noun} no matching boundary polygon and'
          f' will be omitted from the map: {missing_geos}.'
      ]
    map_spec = self._chart_spec(
        chart_id,
        map_chart,
        framing,
        warnings=warnings,
        infos=[excluded_note] if excluded_note else None,
        report_view=report_view,
    )
    return [
        formatter.RowSpec([map_spec, *legends], report_view=report_view),
        *candidate_notes,
    ]
