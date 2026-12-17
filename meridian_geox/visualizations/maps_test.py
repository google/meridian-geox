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

"""Tests for shared GeoX GeoJSON map and geo-assignment legend helpers."""

import base64
import dataclasses
import json
import math
import pathlib
import tempfile
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
import altair as alt
from meridian_geox import api
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations.templates import formatter
import pandas as pd


def _decoded_features(cfg: maps.MapConfig) -> list[dict[str, Any]]:
  raw = cfg.feature_collection_uri.removeprefix('data:application/json;base64,')
  return json.loads(base64.b64decode(raw).decode('utf-8'))['features']


def _bad_coords_case(
    name: str, coords: Any, match: str = 'Invalid GeoJSON coordinates'
) -> dict[str, Any]:
  return dict(
      testcase_name=name,
      df=pd.DataFrame({
          'location': ['501'],
          'geo_name': ['NYC'],
          'geometry_geojson': [{'type': 'Polygon', 'coordinates': coords}],
      }),
      match=match,
  )


def _poly(lon0: float, lat0: float, size: float = 1.0) -> str:
  pts = [
      [lon0, lat0],
      [lon0 + size, lat0],
      [lon0 + size, lat0 + size],
      [lon0, lat0],
  ]
  return json.dumps({'type': 'Polygon', 'coordinates': [pts]})


def _us_df() -> pd.DataFrame:
  mp = {
      'type': 'MultiPolygon',
      'coordinates': [[
          [[-88.0, 41.5], [-87.0, 41.5], [-87.0, 42.5], [-88.0, 41.5]],
      ]],
  }
  return pd.DataFrame({
      'location': ['501', '803', '602'],
      'geo_name': ['New York, NY', 'Los Angeles, CA', 'Chicago, IL'],
      'geometry_geojson': [_poly(-74.5, 40.5), _poly(-118.5, 33.8), mp],
  })


def _de_df() -> pd.DataFrame:
  wrapped = {
      'type': 'Feature',
      'geometry': json.loads(_poly(9.8, 48.3, size=0.4)),
  }
  return pd.DataFrame({
      'location': ['Berlin', 'Ulm'],
      'geo_name': ['Berlin', 'Ulm'],
      'geometry_geojson': [_poly(13.1, 52.3, size=0.6), json.dumps(wrapped)],
  })


def _design(
    *, excluded_geos: set[str] | None = None, multi_cell: bool = False
) -> tuple[api.Design, dict[str, str]]:
  geos = ['501', '803', '602', '807']
  metadata = {
      '501': 'New York, NY',
      '803': 'Los Angeles, CA',
      '602': 'Chicago, IL',
      '807': 'San Francisco, CA',
  }
  dates = pd.date_range('2020-01-01', periods=5)
  excluded_date = dates[-1]
  conv = {'501': 100.0, '803': 200.0, '602': 50.0, '807': 150.0}
  rows = []
  for d in dates:
    for g in geos:
      rows.append({
          'date': d,
          'location': g,
          'conversions': 10_000.0 if d == excluded_date else conv[g],
      })
  data = pd.DataFrame(rows)
  if multi_cell:
    tx = {'cell_1': ['501'], 'cell_2': ['602']}
    et = {
        'cell_1': api.ExperimentType.GO_DARK,
        'cell_2': api.ExperimentType.HEAVY_UP,
    }
  else:
    tx = {'cell_1': ['501']}
    et = {'cell_1': api.ExperimentType.HOLDBACK}
  excluded = set(excluded_geos or ())
  d = report_test_utils.make_design(
      [g for g in geos if g not in excluded], tx, experiment_types=et, data=data
  )
  return (
      dataclasses.replace(
          d, excluded_geos=excluded, excluded_dates={excluded_date}, data=data
      ),
      metadata,
  )


class MapConfigFromTableTest(parameterized.TestCase):

  def test_us_albers_usa_multipolygon_and_bounds(self):
    config, metadata = maps.map_config_from_table(
        _us_df(), region_name='United States'
    )
    self.assertEqual(config.projection, 'albersUsa')
    self.assertEqual(config.region_name, 'United States')
    self.assertEqual(config.n_geos, 3)
    self.assertIsNone(config.highlight_id)
    self.assertIsNone(config.highlight_name)
    self.assertEqual(config.bounds, (-118.5, -73.5, 33.8, 42.5))
    self.assertEqual(
        metadata,
        {'501': 'New York, NY', '803': 'Los Angeles, CA', '602': 'Chicago, IL'},
    )
    prefix = 'data:application/json;base64,'
    self.assertStartsWith(config.feature_collection_uri, prefix)
    raw = config.feature_collection_uri.removeprefix(prefix)
    features = json.loads(base64.b64decode(raw).decode('utf-8'))['features']
    self.assertEqual(features[0]['id'], '501')
    self.assertEqual(features[2]['geometry']['type'], 'MultiPolygon')

  def test_mercator_feature_unwrap_and_highlights(self):
    cfg, meta = maps.map_config_from_table(_de_df(), region_name='Germany')
    self.assertEqual(cfg.projection, 'mercator')
    self.assertIsNone(cfg.highlight_id)
    self.assertEqual(cfg.highlight_name, 'Germany')
    self.assertEqual(meta, {'Berlin': 'Berlin', 'Ulm': 'Ulm'})

    id_cfg, _ = maps.map_config_from_table(
        _de_df(), region_name='Germany', highlight_id=4
    )
    self.assertEqual(id_cfg.highlight_id, '004')
    self.assertIsNone(id_cfg.highlight_name)
    plain_cfg, _ = maps.map_config_from_table(_de_df())
    self.assertIsNone(plain_cfg.highlight_id)
    self.assertIsNone(plain_cfg.highlight_name)
    blank_cfg, _ = maps.map_config_from_table(_de_df(), region_name='   ')
    self.assertIsNone(blank_cfg.region_name)
    self.assertIsNone(blank_cfg.highlight_name)

  def test_explicit_mercator_overrides_us_and_strips_3d(self):
    pts_3d = [[-74.5, 40.5, 10.0], [-73.5, 41.5, 0.0], [-73.5, 40.5, 12.0]]
    df = pd.DataFrame({
        'location': ['501'],
        'geo_name': ['New York, NY'],
        'geometry_geojson': [{'type': 'Polygon', 'coordinates': [pts_3d]}],
    })
    cfg, _ = maps.map_config_from_table(
        df, region_name='United States', projection='mercator'
    )
    self.assertEqual(cfg.projection, 'mercator')
    self.assertEqual(cfg.highlight_name, 'United States')
    self.assertEqual(
        _decoded_features(cfg)[0]['geometry']['coordinates'][0],
        [[-74.5, 40.5], [-73.5, 41.5], [-73.5, 40.5]],
    )
    spec = json.loads(charts.to_json(maps.assignment_map(_design()[0], cfg)))
    self.assertEqual(spec['projection']['type'], 'mercator')
    self.assertEqual(spec['layer'][0]['data']['url'], maps.WORLD_COUNTRIES_URL)

  def test_normalizes_winding_order_idempotently(self):
    ccw_ext = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]
    cw_hole = [[2.0, 2.0], [2.0, 5.0], [5.0, 5.0], [5.0, 2.0], [2.0, 2.0]]
    cw_ext, ccw_hole = list(reversed(ccw_ext)), list(reversed(cw_hole))
    df = pd.DataFrame({
        'location': ['ccw', 'cw', 'mp'],
        'geo_name': ['CCW', 'CW', 'MP'],
        'geometry_geojson': [
            {'type': 'Polygon', 'coordinates': [ccw_ext, cw_hole]},
            {'type': 'Polygon', 'coordinates': [cw_ext, ccw_hole]},
            {'type': 'MultiPolygon', 'coordinates': [[ccw_ext], [cw_ext]]},
        ],
    })
    cfg, _ = maps.map_config_from_table(df)
    features = {f['id']: f['geometry'] for f in _decoded_features(cfg)}
    self.assertEqual(features['ccw']['coordinates'], [cw_ext, ccw_hole])
    self.assertEqual(features['cw']['coordinates'], [cw_ext, ccw_hole])
    self.assertEqual(features['mp']['coordinates'], [[cw_ext], [cw_ext]])

  def test_prime_meridian_bounds(self):
    uk_df = pd.DataFrame({
        'location': ['UK'],
        'geo_name': ['United Kingdom'],
        'geometry_geojson': [_poly(-8.0, 50.0, 10.0)],
    })
    uk_cfg, _ = maps.map_config_from_table(uk_df, region_name='United Kingdom')
    self.assertEqual(uk_cfg.bounds, (-8.0, 2.0, 50.0, 60.0))

  def test_reads_csv_preserving_leading_zeros_and_na_tokens(self):
    tmp = self.enter_context(tempfile.TemporaryDirectory())
    csv_path = pathlib.Path(tmp) / 'boundaries.csv'
    w = _poly(-71.1, 42.3).replace('"', '""')
    na = _poly(17.0, -22.5).replace('"', '""')
    csv_path.write_text(
        f'location,geo_name,geometry_geojson\n01234,Boston,"{w}"\nNA,,"{na}"\n'
    )
    cfg, meta = maps.map_config_from_table(csv_path, region_name='Namibia')
    self.assertEqual(cfg.n_geos, 2)
    self.assertEqual(meta, {'01234': 'Boston', 'NA': 'NA'})

  @parameterized.named_parameters(
      dict(
          testcase_name='missing_column',
          df=pd.DataFrame({'location': ['501'], 'geo_name': ['NYC']}),
          match='Boundary table',
      ),
      dict(
          testcase_name='duplicate_location',
          df=pd.DataFrame({
              'location': ['501', '501'],
              'geo_name': ['A', 'B'],
              'geometry_geojson': [_poly(-74, 40), _poly(-75, 40)],
          }),
          match='Invalid or duplicate',
      ),
      dict(
          testcase_name='bad_json',
          df=pd.DataFrame({
              'location': ['501'],
              'geo_name': ['NYC'],
              'geometry_geojson': ['{bad'],
          }),
          match='Invalid geometry JSON',
      ),
      dict(
          testcase_name='not_a_mapping',
          df=pd.DataFrame({
              'location': ['501'],
              'geo_name': ['NYC'],
              'geometry_geojson': ['[1, 2]'],
          }),
          match='Invalid geometry_geojson',
      ),
      dict(
          testcase_name='bad_geom_type',
          df=pd.DataFrame({
              'location': ['501'],
              'geo_name': ['NYC'],
              'geometry_geojson': [{'type': 'Point', 'coordinates': [0, 0]}],
          }),
          match='Polygon or MultiPolygon',
      ),
      dict(
          testcase_name='bad_coords',
          df=pd.DataFrame({
              'location': ['501'],
              'geo_name': ['NYC'],
              'geometry_geojson': [{
                  'type': 'Polygon',
                  'coordinates': [[['bad', 1.0]]],
              }],
          }),
          match='Invalid GeoJSON coordinates',
      ),
      _bad_coords_case('nan_after_finite', [[[1.0, 2.0], [float('nan'), 3.0]]]),
      _bad_coords_case('nan_in_z', [[[10.0, 20.0, float('nan')]]]),
      _bad_coords_case('string_coords', [[['12', '34'], ['13', '34']]]),
      _bad_coords_case('bool_coords', [[[True, False], [1.0, 0.0]]]),
      _bad_coords_case('empty_sub_ring', [[[0.0, 0.0], [1.0, 0.0]], []]),
      dict(
          testcase_name='out_of_range',
          df=pd.DataFrame({
              'location': ['501'],
              'geo_name': ['NYC'],
              'geometry_geojson': [_poly(-74.0, 95.0)],
          }),
          match='Out-of-range',
      ),
  )
  def test_rejects_invalid_tables(self, df: pd.DataFrame, match: str):
    with self.assertRaisesRegex(ValueError, match):
      maps.map_config_from_table(df)

  def test_rejects_invalid_options(self):
    with self.assertRaisesRegex(ValueError, 'projection'):
      maps.map_config_from_table(_us_df(), projection='equalEarth')
    with self.assertRaisesRegex(ValueError, 'highlight_id'):
      maps.map_config_from_table(_de_df(), highlight_id=' ')
    with self.assertRaisesRegex(TypeError, 'CSV path or DataFrame'):
      maps.map_config_from_table(123)  # type: ignore[arg-type]


class ChoroplethTest(parameterized.TestCase):

  def test_custom_encodings_on_us_map(self):
    cfg, _ = maps.map_config_from_table(_us_df(), region_name='United States')
    frame = pd.DataFrame({'location': ['501', '803'], 'status': ['A', 'B']})
    chart = maps.choropleth(
        frame,
        cfg,
        color=alt.Color('status:N', legend=None),
        tooltip=[alt.Tooltip('status:N', title='Status')],
        width=300,
        height=200,
    )
    spec = json.loads(charts.to_json(chart))

    self.assertEqual(spec['projection'], {'type': 'albersUsa'})
    self.assertEqual((spec['width'], spec['height']), (300, 200))
    self.assertLen(spec['layer'], 3)
    silhouette, data_layer, states = spec['layer']
    self.assertEqual(silhouette['mark']['fill'], charts.GREY_100)
    self.assertEqual(silhouette['data']['url'], cfg.feature_collection_uri)
    self.assertLen(data_layer['transform'], 1)
    lookup = data_layer['transform'][0]
    self.assertEqual(lookup['lookup'], 'location')
    self.assertEqual(lookup['from']['data']['url'], cfg.feature_collection_uri)
    self.assertEqual(lookup['from']['key'], 'properties.location')
    self.assertEqual(data_layer['encoding']['color']['field'], 'status')
    self.assertEqual(
        [t['title'] for t in data_layer['encoding']['tooltip']], ['Status']
    )
    self.assertEqual(states['data']['url'], maps.US_STATES_URL)

  def test_data_filter_precedes_lookup(self):
    cfg, _ = maps.map_config_from_table(_de_df(), region_name='Germany')
    frame = pd.DataFrame({'location': ['Berlin'], 'design_id': ['c1']})
    chart = maps.choropleth(
        frame,
        cfg,
        color=alt.Color('design_id:N'),
        data_filter='datum.design_id == "c1"',
    )
    spec = json.loads(charts.to_json(chart))

    self.assertLen(spec['layer'], 4)
    transforms = spec['layer'][3]['transform']
    self.assertEqual(transforms[0], {'filter': 'datum.design_id == "c1"'})
    self.assertIn('lookup', transforms[1])
    self.assertNotIn('tooltip', spec['layer'][3]['encoding'])

  @parameterized.named_parameters(
      ('zero_width', 0, 200),
      ('negative_width', -1, 200),
      ('zero_height', 300, 0),
      ('bool_height', 300, True),
  )
  def test_rejects_non_positive_dimensions(self, width, height):
    cfg, _ = maps.map_config_from_table(_us_df(), region_name='United States')
    frame = pd.DataFrame({'location': ['501']})
    with self.assertRaisesRegex(ValueError, 'must be positive'):
      maps.choropleth(
          frame,
          cfg,
          color=alt.Color('location:N'),
          width=width,
          height=height,
      )

  @parameterized.named_parameters(
      ('no_location_column', {'geo': ['501']}, 'location column'),
      ('numeric_locations', {'location': [501]}, 'must hold strings'),
  )
  def test_rejects_frames_without_string_locations(self, columns, message):
    cfg, _ = maps.map_config_from_table(_us_df(), region_name='United States')
    with self.assertRaisesRegex(ValueError, message):
      maps.choropleth(
          pd.DataFrame(columns), cfg, color=alt.Color('location:N')
      )


class AssignmentHelpersTest(parameterized.TestCase):

  def test_us_map_hoisting_and_legend(self):
    large_poly = json.dumps({
        'type': 'Polygon',
        'coordinates': [
            [[float(i % 5) - 100.0, float(i % 5) + 35.0] for i in range(80)]
        ],
    })
    table = pd.concat(
        [
            _us_df(),
            pd.DataFrame({
                'location': ['807'],
                'geo_name': ['San Francisco, CA'],
                'geometry_geojson': [large_poly],
            }),
        ],
        ignore_index=True,
    )
    cfg, meta = maps.map_config_from_table(table, region_name='United States')
    design, _ = _design(excluded_geos={'807'})
    spec_json = charts.to_json(maps.assignment_map(design, cfg, meta))
    spec = json.loads(
        spec_json,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
    )
    self.assertEqual(spec['projection'], {'type': 'albersUsa'})
    self.assertLen(spec['layer'], 3)
    self.assertNotIn('params', spec)
    self.assertEmpty(
        [t for t in spec['layer'][1]['transform'] if 'filter' in t]
    )
    self.assertEqual(spec['layer'][2]['data']['url'], maps.US_STATES_URL)
    self.assertEqual(
        [t['title'] for t in spec['layer'][1]['encoding']['tooltip']],
        ['Geo', 'Location', 'Group', 'Pretest conversions'],
    )
    rows = next(
        v
        for v in spec['datasets'].values()
        if v and isinstance(v[0], dict) and 'location' in v[0]
    )
    by_loc = {r['location']: r for r in rows}
    self.assertAlmostEqual(by_loc['501']['total_conversions'], 400.0)
    self.assertEqual(by_loc['807']['group_label'], charts.EXCLUDED_LABEL)

    env = formatter.create_template_env()
    card = formatter.create_card_html(
        env, formatter.CardSpec('m', 'M'), [formatter.ChartSpec('s', spec_json)]
    )
    html = formatter.create_summary_html(
        env, 'R', [card], subtitle='S', chips=[]
    )
    self.assertEqual(
        html.count('<script type="application/json" id="geox-resource-'), 1
    )

    legend = maps.assignment_legend(design, meta, report_view='all_views')
    self.assertEqual([i.share for i in legend.items], ['20%', '50%', '30%'])
    self.assertEqual(legend.items[1].names, 'Los Angeles, CA, Chicago, IL')

  def test_mercator_layers_highlight_and_fitted_projection(self):
    design = report_test_utils.make_design(
        ['Berlin', 'Ulm'], {'cell_1': ['Berlin']}
    )
    cfg, _ = maps.map_config_from_table(
        _de_df(), region_name='Germany', highlight_id='276'
    )
    spec = json.loads(charts.to_json(maps.assignment_map(design, cfg)))
    self.assertLen(spec['layer'], 4)
    self.assertEqual(spec['layer'][0]['data']['url'], maps.WORLD_COUNTRIES_URL)
    self.assertEqual(
        spec['layer'][1]['transform'], [{'filter': 'datum.id == "276"'}]
    )
    self.assertEqual(spec['projection']['type'], 'mercator')
    self.assertAlmostEqual(spec['projection']['center'][0], 11.75)
    self.assertAlmostEqual(spec['projection']['center'][1], 50.66, places=2)
    self.assertAlmostEqual(spec['projection']['scale'], 1724.82, delta=1.0)
    self.assertEqual(spec['projection']['translate'], [220.0, 130.0])

    name_cfg, _ = maps.map_config_from_table(_de_df(), region_name='Germany')
    name_spec = json.loads(
        charts.to_json(maps.assignment_map(design, name_cfg))
    )
    self.assertLen(name_spec['layer'], 4)
    self.assertEqual(
        name_spec['layer'][1]['transform'],
        [{'filter': 'datum.properties.name == "Germany"'}],
    )

    plain_cfg, _ = maps.map_config_from_table(_de_df())
    plain_spec = json.loads(
        charts.to_json(
            maps.assignment_map(design, plain_cfg, width=100, height=400)
        )
    )
    self.assertLen(plain_spec['layer'], 3)
    self.assertAlmostEqual(
        plain_spec['projection']['scale'], 1234.06, delta=1.0
    )

    polar_table = pd.DataFrame({
        'location': ['Berlin', 'Ulm'],
        'geo_name': ['North', 'South'],
        'geometry_geojson': [
            _poly(-10.0, 80.0, 10.0),
            _poly(0.0, -90.0, 10.0),
        ],
    })
    polar_cfg, _ = maps.map_config_from_table(polar_table)
    polar_spec = json.loads(
        charts.to_json(maps.assignment_map(design, polar_cfg))
    )
    self.assertAlmostEqual(polar_spec['projection']['center'][0], 0.0)
    self.assertAlmostEqual(polar_spec['projection']['center'][1], 0.0)
    self.assertAlmostEqual(polar_spec['projection']['scale'], 34.76, delta=0.1)

    # Antimeridian-crossing Fiji wraps raw_center > 180 to -179.0 deg.
    fiji_df = pd.DataFrame({
        'location': ['FJ_W', 'FJ_E'],
        'geo_name': ['Viti Levu', 'Lau'],
        'geometry_geojson': [_poly(178.5, -18.5), _poly(-177.5, -18.5)],
    })
    fiji_cfg, _ = maps.map_config_from_table(fiji_df, region_name='Fiji')
    self.assertEqual(fiji_cfg.bounds, (178.5, -176.5, -18.5, -17.5))
    fiji_design = report_test_utils.make_design(
        ['FJ_W', 'FJ_E'], {'cell_1': ['FJ_W']}
    )
    fiji_spec = json.loads(
        charts.to_json(maps.assignment_map(fiji_design, fiji_cfg))
    )
    self.assertAlmostEqual(fiji_spec['projection']['center'][0], -179.0)
    self.assertGreater(fiji_spec['projection']['scale'], 3000.0)

  def test_multi_candidate_selection_map(self):
    cfg, meta = maps.map_config_from_table(
        _us_df(), region_name='United States'
    )
    c1, _ = _design(multi_cell=True)
    c2, _ = _design(multi_cell=False)
    default_spec = json.loads(
        charts.to_json(maps.assignment_map({'c1': c1, 'c2': c2}, cfg, meta))
    )
    self.assertEqual(
        default_spec['params'],
        [{'name': charts.DESIGN_SELECTION, 'value': 'c1'}],
    )
    spec = json.loads(
        charts.to_json(
            maps.assignment_map(
                {'c1': c1, 'c2': c2}, cfg, meta, selected_design_id='c2'
            )
        )
    )
    self.assertEqual(
        spec['params'], [{'name': charts.DESIGN_SELECTION, 'value': 'c2'}]
    )
    self.assertEqual(
        spec['layer'][1]['transform'][0],
        {'filter': f'datum["design_id"] == {charts.DESIGN_SELECTION}'},
    )
    scale = spec['layer'][1]['encoding']['color']['scale']
    colors = dict(zip(scale['domain'], scale['range'], strict=True))
    self.assertEqual(
        colors['Treatment 1 · ads paused'], charts.treatment_color(0)
    )
    self.assertEqual(
        colors['Treatment 2 · spend increased'], charts.treatment_color(1)
    )
    self.assertEqual(colors['Treatment'], charts.treatment_color(0))

  def test_fallbacks_and_legend_volume_ordering(self):
    cfg, _ = maps.map_config_from_table(_us_df(), region_name='United States')
    design = report_test_utils.make_design(
        ['501', '803', '602', '807', '504'],
        {'cell_1': ['501', '803', '602', '807']},
    )
    spec = json.loads(charts.to_json(maps.assignment_map(design, cfg)))
    self.assertEqual(
        [t['title'] for t in spec['layer'][1]['encoding']['tooltip']],
        ['Geo', 'Location', 'Group'],
    )
    no_data = maps.assignment_legend(
        design, candidate='c1', report_view='full_only'
    )
    self.assertEqual(no_data.items[0].share, 'n/a')
    self.assertEqual(no_data.items[0].names, '501, 602, 803, and 1 more')

    data = pd.DataFrame([
        {'date': '2020-01-01', 'location': k, 'conversions': v}
        for k, v in {
            '501': 10.0, '803': 400.0, '602': 200.0, '807': 50.0, '504': 340.0
        }.items()
    ])
    meta = {'501': 'NY', '803': 'LA', '602': 'CHI', '807': 'SF', '504': 'PHL'}
    ordered = maps.assignment_legend(design, meta, data=data)
    self.assertEqual(ordered.items[0].share, '66%')
    self.assertEqual(ordered.items[0].names, 'LA, CHI, SF, and 1 more')

    excl_design, _ = _design()
    excl_only = pd.DataFrame([
        {'date': d, 'location': '501', 'conversions': 99.0}
        for d in excl_design.excluded_dates
    ])
    excl_legend = maps.assignment_legend(excl_design, data=excl_only)
    self.assertEqual([i.share for i in excl_legend.items], ['n/a', 'n/a'])
    excl_spec = json.loads(
        charts.to_json(maps.assignment_map(excl_design, cfg, data=excl_only))
    )
    self.assertEqual(
        [t['title'] for t in excl_spec['layer'][1]['encoding']['tooltip']],
        ['Geo', 'Location', 'Group'],
    )
    dateless = excl_only[['location', 'conversions']]
    dateless_legend = maps.assignment_legend(excl_design, data=dateless)
    self.assertEqual([i.share for i in dateless_legend.items], ['100%', '0%'])

  def test_assignment_map_validation_errors(self):
    cfg, _ = maps.map_config_from_table(_us_df(), region_name='United States')
    design, _ = _design()
    with self.assertRaisesRegex(ValueError, 'empty'):
      maps.assignment_map({}, cfg)
    with self.assertRaisesRegex(ValueError, 'not found'):
      maps.assignment_map({'c1': design}, cfg, selected_design_id='bad')
    with self.assertRaisesRegex(ValueError, 'mapping'):
      maps.assignment_map(design, cfg, selected_design_id='c1')
    for bad_w, bad_h in ((0, 100), (-1, 100), (100, 0), (100, -5), (True, 10)):
      with self.assertRaisesRegex(ValueError, 'positive'):
        maps.assignment_map(design, cfg, width=bad_w, height=bad_h)

  @parameterized.named_parameters(
      ('default_conversions', False, 'Pretest conversions', 'conversions'),
      ('value_mode', True, 'Pretest conversion value', 'conversion value'),
  )
  def test_assignment_map_and_legend_value_mode(
      self, response_is_value: bool, expected_tooltip: str, expected_label: str
  ):
    cfg, meta = maps.map_config_from_table(
        _us_df(), region_name='United States'
    )
    design, _ = _design()
    spec = json.loads(
        charts.to_json(
            maps.assignment_map(
                design,
                cfg,
                meta,
                response_is_value=response_is_value,
                currency_symbol='$',
            )
        )
    )
    self.assertEqual(
        [t['title'] for t in spec['layer'][1]['encoding']['tooltip']],
        ['Geo', 'Location', 'Group', expected_tooltip],
    )
    # Only conversion value carries the currency.
    rows = next(
        v
        for v in spec['datasets'].values()
        if v and isinstance(v[0], dict) and 'total_label' in v[0]
    )
    labels = {
        row['total_label'][0] == '$'
        for row in rows
        if row['total_conversions'] is not None
    }
    self.assertEqual(labels, {response_is_value})
    legend = maps.assignment_legend(
        design, meta, response_is_value=response_is_value
    )
    self.assertEqual(legend.share_label, expected_label)

  def test_assignment_map_and_legend_coercion_uppercase_and_negative_shares(
      self,
  ):
    cfg, meta = maps.map_config_from_table(
        _us_df(), region_name='United States'
    )
    base = report_test_utils.make_design(
        ['501', '803', '602'], {'cell_1': ['501']}
    )
    design = dataclasses.replace(
        base,
        excluded_dates=cast(
            set[pd.Timestamp], {pd.Timestamp('2020-01-02'), pd.NaT}
        ),
    )
    coerced_df = pd.DataFrame({
        'Date': [
            '2020-01-01',
            '2020-01-01',
            '2020-01-01',
            '2020-01-02',
        ],
        'Location': ['501', '803', '602', '501'],
        'Conversions': pd.Series(
            ['150.0', 'bad', math.inf, '99999.0'], dtype=object
        ),
    })
    legend = maps.assignment_legend(design, meta, data=coerced_df)
    self.assertEqual([item.share for item in legend.items], ['100%', '0%'])
    spec = json.loads(
        charts.to_json(maps.assignment_map(design, cfg, meta, data=coerced_df))
    )
    rows = next(
        v
        for v in spec['datasets'].values()
        if v and isinstance(v[0], dict) and 'location' in v[0]
    )
    totals_by_loc = {r['location']: r['total_conversions'] for r in rows}
    self.assertEqual(totals_by_loc, {'501': 150.0, '803': 0.0, '602': 0.0})

    negative_df = pd.DataFrame({
        'location': ['501', '803', '602'],
        'conversions': [200.0, -50.0, 0.0],
    })
    neg_legend = maps.assignment_legend(design, meta, data=negative_df)
    self.assertEqual([item.share for item in neg_legend.items], ['n/a', 'n/a'])


if __name__ == '__main__':
  absltest.main()
