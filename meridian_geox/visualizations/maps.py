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

"""Shared GeoJSON map and geo-assignment legend helpers for GeoX reports."""

import base64
from collections.abc import Collection, Mapping, Sequence
import dataclasses
import json
import math
import os
import types
from typing import Any, Literal

import altair as alt
from meridian_geox import api
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_text
from meridian_geox.visualizations.templates import formatter
import pandas as pd

DEFAULT_WIDTH = 440
DEFAULT_HEIGHT = 260

US_STATES_URL = 'https://cdn.jsdelivr.net/npm/us-atlas@3/states-10m.json'
WORLD_COUNTRIES_URL = (
    'https://cdn.jsdelivr.net/npm/world-atlas@2/countries-50m.json'
)

_MERCATOR_PADDING = 0.84
_MAX_MERCATOR_LAT = 85.05112878
_MIN_SPAN_RAD = 1e-4
_MAX_LEGEND_NAMES = 3


@dataclasses.dataclass(frozen=True)
class MapConfig:
  """GeoJSON boundary resource and projection framing for report maps.

  Attributes:
    feature_collection_uri: Base64-encoded GeoJSON FeatureCollection URI.
    projection: Vega-Lite projection (`'albersUsa'` or `'mercator'`).
    bounds: Geographic bounding box `(lon_min, lon_max, lat_min, lat_max)`.
    n_geos: Number of geo polygons loaded from the boundary table.
    region_name: Optional human-readable market/region name.
    highlight_id: Optional ISO numeric code (`datum.id`) highlighted on
      `'mercator'` world basemaps.
    highlight_name: Optional country name (`datum.properties.name`) highlighted
      on `'mercator'` world basemaps when `highlight_id` is unset.
  """

  feature_collection_uri: str
  projection: Literal['albersUsa', 'mercator']
  bounds: tuple[float, float, float, float]
  n_geos: int
  region_name: str | None = None
  highlight_id: str | None = None
  highlight_name: str | None = None


def _is_finite_number(value: Any) -> bool:
  """Returns whether `value` is a finite non-boolean int or float."""
  return (
      not isinstance(value, bool)
      and isinstance(value, (int, float))
      and math.isfinite(value)
  )


def _signed_ring_area(ring: Sequence[Sequence[float]]) -> float:
  """Returns 2x signed planar shoelace area in `(lon, lat)`; >0 is CCW."""
  if len(ring) < 3:
    return 0.0
  x0, y0 = ring[0]
  return sum(
      (a[0] - x0) * (b[1] - y0) - (b[0] - x0) * (a[1] - y0)
      for a, b in zip(ring, [*ring[1:], ring[0]])
  )


def _parse_polygon(
    raw: Any, location: str
) -> tuple[dict[str, Any], list[float], float, float]:
  """Validates and normalizes a Polygon, MultiPolygon, or Feature GeoJSON."""
  if isinstance(raw, str):
    try:
      parsed = json.loads(raw)
    except json.JSONDecodeError as err:
      raise ValueError(
          f'Invalid geometry JSON for location {location!r}: {err}.'
      ) from err
  else:
    parsed = raw
  if not isinstance(parsed, Mapping):
    raise ValueError(f'Invalid geometry_geojson for location {location!r}.')
  geom = parsed.get('geometry') if parsed.get('type') == 'Feature' else parsed
  geom_type = geom.get('type') if isinstance(geom, Mapping) else None
  coords = geom.get('coordinates') if isinstance(geom, Mapping) else None
  if (
      geom_type not in ('Polygon', 'MultiPolygon')
      or not isinstance(coords, list)
      or not coords
  ):
    raise ValueError(
        f'geometry_geojson for location {location!r} must be a non-empty '
        f'Polygon or MultiPolygon, got {geom_type!r}.'
    )

  lons: list[float] = []
  lat_min, lat_max = math.inf, -math.inf
  polys = [coords] if geom_type == 'Polygon' else coords
  norm_polys = []
  for poly in polys:
    if not isinstance(poly, list) or not poly:
      raise ValueError(
          f'Invalid GeoJSON coordinates for location {location!r}.'
      )
    norm_rings = []
    for ring_idx, ring in enumerate(poly):
      if not isinstance(ring, list) or not ring:
        raise ValueError(
            f'Invalid GeoJSON coordinates for location {location!r}.'
        )
      norm_pts = []
      for pt in ring:
        if (
            isinstance(pt, (str, bytes, bytearray))
            or not isinstance(pt, Sequence)
            or len(pt) < 2
            or not all(_is_finite_number(v) for v in pt)
        ):
          raise ValueError(
              f'Invalid GeoJSON coordinates for location {location!r}.'
          )
        lon, lat = float(pt[0]), float(pt[1])
        if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
          raise ValueError(
              f'Out-of-range or empty coordinates for location {location!r}.'
          )
        lons.append(lon)
        lat_min, lat_max = min(lat_min, lat), max(lat_max, lat)
        norm_pts.append([lon, lat])
      # Vega d3-geo expects CW exterior rings, CCW holes (opposite RFC 7946).
      area = _signed_ring_area(norm_pts)
      if (ring_idx == 0 and area > 0.0) or (ring_idx > 0 and area < 0.0):
        norm_pts.reverse()
      norm_rings.append(norm_pts)
    norm_polys.append(norm_rings)

  norm_coords = norm_polys[0] if geom_type == 'Polygon' else norm_polys
  return {'type': geom_type, 'coordinates': norm_coords}, lons, lat_min, lat_max


def map_config_from_table(
    table: str | os.PathLike[str] | pd.DataFrame,
    *,
    region_name: str | None = None,
    projection: str | None = None,
    highlight_id: str | int | None = None,
) -> tuple[MapConfig, Mapping[str, str]]:
  """Builds a `MapConfig` and `{location: geo_name}` lookup from boundaries."""
  if isinstance(table, (str, os.PathLike)):
    # Preserve leading zeros in codes (e.g. '01234') and literal 'NA'.
    df = pd.read_csv(table, dtype=str, keep_default_na=False)
  elif isinstance(table, pd.DataFrame):
    df = table
  else:
    raise TypeError(
        f'table must be a CSV path or DataFrame, got {type(table).__name__}.'
    )
  required = ('location', 'geo_name', 'geometry_geojson')
  if df.empty or any(col not in df.columns for col in required):
    raise ValueError(
        f'Boundary table must be non-empty with columns {required}.'
    )

  clean_region = region_name.strip() or None if region_name else None
  resolved_projection: Literal['albersUsa', 'mercator'] = 'mercator'
  if projection == 'albersUsa' or (
      projection is None
      and (clean_region or '').lower()
      in ('us', 'usa', 'united states', 'united states of america')
  ):
    resolved_projection = 'albersUsa'
  elif projection not in (None, 'mercator'):
    raise ValueError(
        f'projection must be "albersUsa" or "mercator", got {projection!r}.'
    )

  resolved_id: str | None = None
  resolved_name: str | None = None
  if resolved_projection == 'mercator':
    if highlight_id is not None:
      raw_id = (
          '' if isinstance(highlight_id, bool) else str(highlight_id).strip()
      )
      if not raw_id:
        raise ValueError(f'Invalid highlight_id: {highlight_id!r}.')
      resolved_id = raw_id.zfill(3) if raw_id.isdigit() else raw_id
    else:
      resolved_name = clean_region

  geo_metadata: dict[str, str] = {}
  features: list[dict[str, Any]] = []
  all_lons: list[float] = []
  lat_min, lat_max = math.inf, -math.inf

  for raw_loc, raw_name, raw_geom in zip(
      df['location'], df['geo_name'], df['geometry_geojson'], strict=True
  ):
    loc = (
        ''
        if (pd.isna(raw_loc) or isinstance(raw_loc, bool))
        else str(raw_loc).strip()
    )
    if not loc or loc in geo_metadata:
      raise ValueError(f'Invalid or duplicate location {raw_loc!r}.')
    geometry, geom_lons, geom_lat_min, geom_lat_max = _parse_polygon(
        raw_geom, loc
    )
    all_lons.extend(geom_lons)
    lat_min, lat_max = min(lat_min, geom_lat_min), max(lat_max, geom_lat_max)

    name = '' if pd.isna(raw_name) else str(raw_name).strip()
    geo_name = name or loc
    geo_metadata[loc] = geo_name
    features.append({
        'type': 'Feature',
        'id': loc,
        'properties': {'location': loc, 'geo_name': geo_name},
        'geometry': geometry,
    })

  lon_min, lon_max = min(all_lons), max(all_lons)
  shifted = [lon % 360.0 for lon in all_lons]
  mod_min, mod_max = min(shifted), max(shifted)
  if 0.0 < mod_max - mod_min < lon_max - lon_min:
    lon_min, lon_max = mod_min, mod_max - 360.0
  payload = json.dumps(
      {'type': 'FeatureCollection', 'features': features},
      separators=(',', ':'),
      allow_nan=False,
  ).encode('utf-8')
  encoded = base64.b64encode(payload).decode('ascii')
  return (
      MapConfig(
          feature_collection_uri=f'data:application/json;base64,{encoded}',
          projection=resolved_projection,
          bounds=(lon_min, lon_max, lat_min, lat_max),
          n_geos=len(features),
          region_name=clean_region,
          highlight_id=resolved_id,
          highlight_name=resolved_name,
      ),
      geo_metadata,
  )


def _mercator_y(lat: float) -> float:
  """Web Mercator projected y coordinate for a latitude in degrees."""
  clamped = max(min(lat, _MAX_MERCATOR_LAT), -_MAX_MERCATOR_LAT)
  return math.log(math.tan(math.pi / 4.0 + math.radians(clamped) / 2.0))


def _projection_spec(
    map_config: MapConfig, width: int, height: int
) -> alt.Projection:
  """Returns the Vega-Lite projection configured for `map_config`."""
  if map_config.projection == 'albersUsa':
    return alt.Projection(type='albersUsa')
  lon_min, lon_max, lat_min, lat_max = map_config.bounds
  lon_span = (
      (lon_max - lon_min) % 360.0 if lon_min > lon_max else lon_max - lon_min
  )
  raw_center = lon_min + lon_span / 2.0
  lon_center = raw_center - 360.0 if raw_center > 180.0 else raw_center
  y_min, y_max = _mercator_y(lat_min), _mercator_y(lat_max)
  lat_center = math.degrees(
      2.0 * math.atan(math.exp((y_min + y_max) / 2.0)) - math.pi / 2.0
  )
  dx = max(math.radians(lon_span), _MIN_SPAN_RAD)
  dy = max(y_max - y_min, _MIN_SPAN_RAD)
  scale = min(width * _MERCATOR_PADDING / dx, height * _MERCATOR_PADDING / dy)
  return alt.Projection(
      type='mercator',
      center=[lon_center, lat_center],
      scale=scale,
      translate=[width / 2.0, height / 2.0],
  )


def _pretest_conversion_totals(
    data: pd.DataFrame | None, excluded_dates: Collection[Any]
) -> dict[str, float]:
  """Returns `{location: total_conversions}` excluding `excluded_dates`."""
  if (
      data is None
      or data.empty
      or api.LOCATION not in data.columns
      or api.CONVERSIONS not in data.columns
  ):
    return {}
  frame = data
  if excluded_dates and api.DATE in data.columns:
    dates = pd.to_datetime(data[api.DATE])
    frame = data[~dates.isin(pd.to_datetime(list(excluded_dates)))]
  grouped = (
      frame.groupby(frame[api.LOCATION].astype(str))[api.CONVERSIONS].sum()
  )
  return {str(loc): float(val) for loc, val in grouped.items()}


def _design_groups(
    design: api.Design,
) -> list[tuple[int | None, str, list[str]]]:
  """Returns `(cell_index, group_label, sorted_locations)` in display order."""
  groups: list[tuple[int | None, str, list[str]]] = [
      (idx, label, sorted(str(g) for g in design.designs[cell].treatment_geos))
      for idx, (cell, label) in enumerate(
          report_data.group_labels(design).items()
      )
  ]
  groups.append(
      (None, charts.CONTROL_LABEL, sorted(str(g) for g in design.control_geos))
  )
  if design.excluded_geos:
    groups.append((
        None,
        charts.EXCLUDED_LABEL,
        sorted(str(g) for g in design.excluded_geos),
    ))
  return groups


def _format_geo_names(
    locs: Sequence[str],
    geo_metadata: Mapping[str, str],
    geo_totals: Mapping[str, float],
) -> str:
  """Formats top geo names by conversion volume plus remaining count."""
  ordered = sorted(
      locs, key=lambda l: (-geo_totals.get(l, 0.0), geo_metadata.get(l, l))
  )
  names = [geo_metadata.get(loc, loc) for loc in ordered[:_MAX_LEGEND_NAMES]]
  if len(ordered) <= _MAX_LEGEND_NAMES:
    return ', '.join(names)
  return f"{', '.join(names)}, and {len(ordered) - _MAX_LEGEND_NAMES} more"


def choropleth(
    frame: pd.DataFrame,
    map_config: MapConfig,
    *,
    color: alt.Color,
    tooltip: Sequence[alt.Tooltip] = (),
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    data_filter: str | None = None,
) -> alt.LayerChart:
  """Colours the geos of `frame` on the boundary map of `map_config`.

  Rows join the boundary polygons on `location`; boundary geos without a row
  stay grey. Mercator maps draw world countries underneath (highlighting the
  configured country) and `albersUsa` maps draw US state borders on top.

  Args:
    frame: One row per drawn geo (or per geo and design) with a `location`
      column and the fields that `color` and `tooltip` encode. Locations must
      be strings that match the `MapConfig` locations, as
      `map_config_from_table` writes them: the join compares values exactly,
      so `501` doesn't match `'501'`.
    map_config: Boundary polygons and projection of the map.
    color: Colour encoding of the geo polygons.
    tooltip: Optional tooltip fields of the geo polygons.
    width: Chart width in pixels.
    height: Chart height in pixels.
    data_filter: Optional Vega expression selecting the `frame` rows to draw,
      for example the rows of the selected design.

  Returns:
    The layered map chart.

  Raises:
    ValueError: If `width` or `height` isn't positive, or if `frame` has no
      `location` column of strings.
  """
  for dim, val in (('width', width), ('height', height)):
    if not _is_finite_number(val) or val <= 0:
      raise ValueError(f'{dim} must be positive, got {val!r}.')
  if 'location' not in frame.columns:
    raise ValueError('frame needs a location column.')
  if not all(isinstance(location, str) for location in frame['location']):
    raise ValueError(
        "frame['location'] must hold strings that match the MapConfig"
        ' locations.'
    )
  geojson_data = alt.UrlData(
      url=map_config.feature_collection_uri,
      format=alt.JsonDataFormat(type='json', property='features'),
  )
  layers: list[alt.Chart] = []
  if map_config.projection == 'mercator':
    countries = alt.topo_feature(WORLD_COUNTRIES_URL, 'countries')
    layers.append(
        alt.Chart(countries).mark_geoshape(
            clip=True, fill='#F8F9FA', stroke=charts.GREY_300, strokeWidth=0.5
        )
    )
    if map_config.highlight_id is not None:
      highlight_expr = f'datum.id == {json.dumps(map_config.highlight_id)}'
    elif map_config.highlight_name is not None:
      highlight_expr = (
          f'datum.properties.name == {json.dumps(map_config.highlight_name)}'
      )
    else:
      highlight_expr = None
    if highlight_expr is not None:
      layers.append(
          alt.Chart(countries)
          .transform_filter(highlight_expr)
          .mark_geoshape(
              clip=True,
              fill=charts.GREY_200,
              stroke=charts.GREY_500,
              strokeWidth=0.7,
          )
      )

  # Silhouette underneath keeps unassigned boundary geos visible.
  layers.append(
      alt.Chart(geojson_data).mark_geoshape(
          clip=True,
          fill=charts.GREY_100,
          stroke=charts.GREY_300,
          strokeWidth=0.5,
      )
  )

  data_layer = alt.Chart(frame)
  if data_filter is not None:
    data_layer = data_layer.transform_filter(data_filter)
  data_layer = (
      data_layer.transform_lookup(
          lookup='location',
          from_=alt.LookupData(data=geojson_data, key='properties.location'),
          as_='geo',
      )
      .mark_geoshape(clip=True, stroke='white', strokeWidth=0.65)
      .encode(shape=alt.Shape('geo:G'), color=color)
  )
  if tooltip:
    data_layer = data_layer.encode(tooltip=list(tooltip))
  layers.append(data_layer)

  if map_config.projection == 'albersUsa':
    layers.append(
        alt.Chart(alt.topo_feature(US_STATES_URL, 'states')).mark_geoshape(
            clip=True,
            fill=None,
            stroke=charts.GREY_900,
            strokeOpacity=0.22,
            strokeWidth=0.7,
        )
    )

  return alt.layer(*layers).properties(
      width=width,
      height=height,
      projection=_projection_spec(map_config, width, height),
  )


def assignment_map(
    designs: api.Design | Mapping[str, api.Design],
    map_config: MapConfig,
    geo_metadata: Mapping[str, str] = types.MappingProxyType({}),
    *,
    data: pd.DataFrame | None = None,
    selected_design_id: str | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> alt.LayerChart:
  """Builds a GeoJSON geo-assignment map for a design or candidate mapping."""
  if isinstance(designs, api.Design):
    if selected_design_id is not None:
      raise ValueError(
          'selected_design_id applies only when `designs` is a mapping.'
      )
    design_items: list[tuple[str | None, api.Design]] = [(None, designs)]
    active_design_id: str | None = None
  else:
    if not designs:
      raise ValueError('designs mapping cannot be empty.')
    active_design_id = (
        next(iter(designs))
        if selected_design_id is None
        else selected_design_id
    )
    if active_design_id not in designs:
      raise ValueError(
          f'selected_design_id {active_design_id!r} not found in designs.'
      )
    design_items = list(designs.items())

  treatment_indices: dict[str, int] = {}
  all_rows: list[dict[str, Any]] = []
  for design_id, design in design_items:
    source_data = data if data is not None else design.data
    totals = _pretest_conversion_totals(source_data, design.excluded_dates)
    for cell_index, group_label, locs in _design_groups(design):
      if cell_index is not None:
        treatment_indices.setdefault(group_label, cell_index)
      for loc in locs:
        row: dict[str, Any] = {
            'location': loc,
            'geo_name': geo_metadata.get(loc, loc),
            'group_label': group_label,
            'total_conversions': totals.get(loc),
        }
        if design_id is not None:
          row['design_id'] = design_id
        all_rows.append(row)

  df = pd.DataFrame(all_rows)
  tooltips = [
      alt.Tooltip('geo_name:N', title='Geo'),
      alt.Tooltip('location:N', title='Location'),
      alt.Tooltip('group_label:N', title='Group'),
  ]
  if any(pd.notna(row['total_conversions']) for row in all_rows):
    tooltips.append(
        alt.Tooltip(
            'total_conversions:Q', title='Pretest conversions', format=',.0f'
        )
    )

  colors = {
      **{
          label: charts.treatment_color(i)
          for label, i in treatment_indices.items()
      },
      charts.CONTROL_LABEL: charts.CONTROL_COLOR,
      charts.EXCLUDED_LABEL: charts.EXCLUDED_COLOR,
      charts.NOT_IN_TEST_LABEL: charts.GREY_100,
  }
  scale = alt.Scale(domain=list(colors), range=list(colors.values()))

  chart = choropleth(
      df,
      map_config,
      color=alt.Color('group_label:N', scale=scale, legend=None),
      tooltip=tooltips,
      width=width,
      height=height,
      data_filter=(
          f'datum["design_id"] == {charts.DESIGN_SELECTION}'
          if active_design_id is not None
          else None
      ),
  )
  if active_design_id is not None:
    chart = chart.add_params(charts.design_selection_param(active_design_id))
  return chart


def assignment_legend(
    design: api.Design,
    geo_metadata: Mapping[str, str] = types.MappingProxyType({}),
    *,
    data: pd.DataFrame | None = None,
    candidate: str | None = None,
    report_view: formatter.ReportView = 'all_views',
) -> formatter.LegendSpec:
  """Builds a `formatter.LegendSpec` summarizing geo counts and shares."""
  source_data = data if data is not None else design.data
  geo_totals = _pretest_conversion_totals(source_data, design.excluded_dates)
  groups = _design_groups(design)
  color_map = charts.group_color_map(
      [label for cell_idx, label, _ in groups if cell_idx is not None]
  )
  group_totals = [
      (label, locs, sum(geo_totals.get(loc, 0.0) for loc in locs))
      for _, label, locs in groups
  ]
  total_conversions = sum(group_sum for _, _, group_sum in group_totals)

  items = [
      formatter.LegendItem(
          color=color_map[group_label],
          title=group_label,
          count=len(locs),
          share=report_text.format_percent(
              group_sum / total_conversions if total_conversions > 0 else None,
              digits=0,
          ),
          names=_format_geo_names(locs, geo_metadata, geo_totals),
      )
      for group_label, locs, group_sum in group_totals
  ]
  return formatter.LegendSpec(
      items=items, report_view=report_view, candidate=candidate
  )
