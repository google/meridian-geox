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

"""Tests for BaseSummarizer and shared report blocks."""

import base64
import dataclasses
import json

from absl.testing import absltest
import altair as alt
from meridian_geox import api
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import summarizer_base
from meridian_geox.visualizations.templates import formatter
import pandas as pd


def _map_config() -> tuple[maps.MapConfig, dict[str, str]]:
  polygons = [
      json.dumps({
          'type': 'Polygon',
          'coordinates': [[[x, y], [x + 1, y], [x + 1, y + 1], [x, y]]],
      })
      for x, y in ((-74.5, 40.5), (-118.5, 33.8), (-88.0, 41.5))
  ]
  table = pd.DataFrame({
      'location': ['501', '803', '602'],
      'geo_name': ['New York, NY', 'Los Angeles, CA', 'Chicago, IL'],
      'geometry_geojson': polygons,
  })
  map_config, geo_metadata = maps.map_config_from_table(
      table, region_name='United States'
  )
  return map_config, dict(geo_metadata)


class SummarizerBaseTest(absltest.TestCase):

  def _render(
      self,
      designs: api.Design | dict[str, api.Design],
      *,
      default_candidate: str | None = None,
      geo_metadata=None,
      map_config=None,
  ) -> str:
    summarizer = summarizer_base.BaseSummarizer(
        geo_metadata=geo_metadata, map_config=map_config
    )
    sample_design = (
        designs
        if isinstance(designs, api.Design)
        else next(iter(designs.values()))
    )
    region_chip = summarizer._region_chip()
    chips = ([region_chip] if region_chip else []) + [
        summarizer._experiment_type_chip(sample_design)
    ]
    line = alt.Chart(pd.DataFrame({'x': [1], 'y': [2]})).mark_point()
    framing = charts.Framing(
        'Trend', takeaway='Steady growth.', reading_guide='Read left to right.'
    )
    cards = [
        (
            formatter.CardSpec('summary', 'Summary'),
            [summarizer._chart_spec('line', line, framing)],
        ),
        None,
        (
            formatter.CardSpec('geos', 'Where the test runs'),
            summarizer._geo_assignment_blocks(
                designs,
                chart_id='geo-map',
                framing=charts.Framing('Where does the test run?'),
                selected_design_id=default_candidate,
            ),
        ),
    ]
    return summarizer._render_html(
        title='Stub GeoX Report',
        subtitle='Subtitle line',
        chips=chips,
        cards=cards,
        default_candidate=default_candidate,
    )

  def _design(self, *, excluded=(), multi_cell=False) -> api.Design:
    if multi_cell:
      treatment_geos = {'cell_1': ['501'], 'cell_2': ['602']}
      experiment_types = {
          'cell_1': api.ExperimentType.GO_DARK,
          'cell_2': api.ExperimentType.HEAVY_UP,
      }
    else:
      treatment_geos = {'cell_1': ['501']}
      experiment_types = {'cell_1': api.ExperimentType.HOLDBACK}
    active_geos = [geo for geo in ('501', '803', '602') if geo not in excluded]
    return dataclasses.replace(
        report_test_utils.make_design(
            active_geos, treatment_geos, experiment_types=experiment_types
        ),
        excluded_geos=set(excluded),
    )

  def test_boundary_coverage(self):
    map_config, _ = _map_config()
    coverage = summarizer_base.boundary_coverage(
        ['803', '999', '501', '501'], map_config
    )
    self.assertEqual(coverage.matched, ('501', '803'))
    self.assertEqual(coverage.missing, ('999',))
    for bad_uri in (
        'https://example.com/geos.json',
        'data:application/json;base64,!!!',
        'data:application/json;base64,' + base64.b64encode(b'[1]').decode(),
        'data:application/json;base64,'
        + base64.b64encode(b'{"features": null}').decode(),
    ):
      bad_config = dataclasses.replace(
          map_config, feature_collection_uri=bad_uri
      )
      self.assertEqual(
          summarizer_base.boundary_coverage(['501'], bad_config).missing,
          ('501',),
      )

  def test_renders_html_chips_and_warnings(self):
    map_config, geo_metadata = _map_config()
    html = self._render(
        self._design(excluded={'602'}),
        geo_metadata=geo_metadata,
        map_config=map_config,
    )
    for text in (
        'Stub GeoX Report',
        'United States (3 geos)',
        'Holdback · ads show only in treatment geos',
        'Excluded geos: Chicago, IL',
        'Steady growth.',
        'Read left to right.',
        '<ul class="geox-legend">',
    ):
      self.assertIn(text, html)

    unnamed_html = self._render(
        self._design(),
        geo_metadata=geo_metadata,
        map_config=dataclasses.replace(map_config, region_name=None),
    )
    self.assertIn('3 geos', unnamed_html)
    self.assertNotIn('(3 geos)', unnamed_html)

    geo_metadata['807'] = 'San Francisco, CA'
    for treatment_geos, prefix, expected_list in (
        (['807'], '1 geo has', 'San Francisco, CA (807)'),
        (['807', '999'], '2 geos have', '999, San Francisco, CA (807)'),
    ):
      warn_html = self._render(
          report_test_utils.make_design(
              ['501', *treatment_geos], {'cell_1': treatment_geos}
          ),
          geo_metadata=geo_metadata,
          map_config=map_config,
      )
      self.assertIn(f'{prefix} no matching boundary polygon', warn_html)
      self.assertIn(expected_list, warn_html)

  def test_fallback_without_map_and_multi_candidate_selection(self):
    no_map_html = self._render(
        self._design(excluded={'602'}, multi_cell=True),
        geo_metadata={'501': 'NYC', '602': 'Chicago'},
    )
    for text in (
        'Map boundaries not configured',
        'Excluded geos: Chicago',
        'Treatment 1 go dark, Treatment 2 heavy-up',
        '<ul class="geox-legend">',
        'NYC',
    ):
      self.assertIn(text, no_map_html)
    self.assertNotIn('<span>Region:</span>', no_map_html)

    no_excluded_html = self._render(self._design())
    self.assertNotIn('Excluded geos:', no_excluded_html)
    with self.assertRaisesRegex(ValueError, 'empty'):
      summarizer_base.BaseSummarizer()._geo_assignment_blocks(
          {}, chart_id='geo-map', framing=charts.Framing('Map')
      )

    map_config, geo_metadata = _map_config()
    candidate_html = self._render(
        {'cand-1': self._design(), 'cand-2': self._design(multi_cell=True)},
        default_candidate='cand-2',
        geo_metadata=geo_metadata,
        map_config=map_config,
    )
    self.assertIn('data-candidate="cand-1"', candidate_html)
    self.assertIn('data-candidate="cand-2"', candidate_html)
    specs_marker = '<script type="application/json" id="geox-specs">'
    chart_specs = json.loads(
        candidate_html.split(specs_marker)[1].split('</script>')[0]
    )
    self.assertEqual(
        chart_specs['geo-map']['params'],
        [{'name': charts.DESIGN_SELECTION, 'value': 'cand-2'}],
    )

  def test_region_chip_study_count_and_singular(self):
    map_config, _ = _map_config()
    summarizer = summarizer_base.BaseSummarizer(
        map_config=dataclasses.replace(map_config, n_geos=10)
    )
    self.assertEqual(
        summarizer._region_chip(self._design(excluded={'602'})),
        formatter.ChipSpec('Region', 'United States (3 geos)'),
    )
    one_geo = summarizer_base.BaseSummarizer(
        map_config=dataclasses.replace(map_config, n_geos=1)
    )
    self.assertEqual(
        one_geo._region_chip(),
        formatter.ChipSpec('Region', 'United States (1 geo)'),
    )

  def test_missing_polygon_sort_stability_and_cap(self):
    map_config, geo_metadata = _map_config()
    geo_metadata.update({loc: 'Austin' for loc in ('904', '903', '902', '901')})
    missing = ['904', '903', '902', '901', 'z0', 'z1', 'z2']
    warn_html = self._render(
        report_test_utils.make_design(['501', *missing], {'cell_1': missing}),
        geo_metadata=geo_metadata,
        map_config=map_config,
    )
    self.assertIn(
        '7 geos have no matching boundary polygon and will be omitted from'
        ' the map: Austin (901), Austin (902), Austin (903), Austin (904),'
        ' z0, and 2 more.',
        warn_html,
    )

  def test_candidate_scoped_excluded_notes(self):
    map_config, geo_metadata = _map_config()
    designs = {
        'cand-1': self._design(excluded={'602'}),
        'cand-2': self._design(),
    }
    note_pattern = (
        r'data-candidate="cand-1"[^>]*>\s*'
        r'<p class="geox-detail">Excluded geos: Chicago, IL</p>'
    )
    with_map = self._render(
        designs,
        default_candidate='cand-1',
        geo_metadata=geo_metadata,
        map_config=map_config,
    )
    self.assertRegex(with_map, note_pattern)
    self.assertEqual(with_map.count('Excluded geos:'), 1)
    self.assertNotIn('class="info-text"', with_map)

    without_map = self._render(
        designs, default_candidate='cand-1', geo_metadata=geo_metadata
    )
    self.assertRegex(without_map, note_pattern)
    self.assertEqual(without_map.count('Excluded geos:'), 1)


if __name__ == '__main__':
  absltest.main()
