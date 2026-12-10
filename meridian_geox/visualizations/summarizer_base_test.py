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
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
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


class SummarizerBaseTest(parameterized.TestCase):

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

  def test_missing_boundaries_warning(self):
    map_config, _ = _map_config()
    names = {'999': 'Nowhere', '998': '998'}

    self.assertIsNone(
        summarizer_base.missing_boundaries_warning(['501'], map_config, names)
    )
    # Named geos show their location too; the list is sorted by name.
    self.assertEqual(
        summarizer_base.missing_boundaries_warning(
            ['999', '501', '998'], map_config, names
        ),
        '2 geos have no matching boundary polygon and will be omitted from the'
        ' map: 998, Nowhere (999).',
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

  def _pretest_data(self) -> pd.DataFrame:
    return pd.DataFrame({
        'date': '2020-01-01',
        'location': ['501', '803'],
        'conversions': [100.0, 200.0],
    })

  def _unpack_map_row(
      self, blocks: Any
  ) -> tuple[formatter.ChartSpec, formatter.LegendSpec]:
    self.assertLen(blocks, 1)
    row = blocks[0]
    self.assertIsInstance(row, formatter.RowSpec)
    assert isinstance(row, formatter.RowSpec)
    self.assertLen(row.specs, 2)
    map_spec, legend = row.specs
    assert isinstance(map_spec, formatter.ChartSpec)
    assert isinstance(legend, formatter.LegendSpec)
    return map_spec, legend

  @parameterized.named_parameters(
      ('via_wrapper', True),
      ('via_base_summarizer', False),
  )
  def test_geo_assignment_blocks_stacks_messages_and_value_mode(
      self, via_wrapper: bool
  ):
    map_config, geo_metadata = _map_config()
    design = dataclasses.replace(
        report_test_utils.make_design(
            ['501', '803', '999'], {'cell_1': ['501']}
        ),
        excluded_geos={'602'},
    )
    kwargs: dict[str, Any] = dict(
        chart_id='geo-map',
        framing=charts.Framing('Where?', takeaway='Split looks balanced.'),
        data=self._pretest_data(),
        report_view='full_only',
        response_is_value=True,
        extra_warnings=['', '   ', 'Low pretest volume.'],
        extra_infos=['', '\t\n', 'Data covers 90 days.'],
    )
    if via_wrapper:
      blocks = summarizer_base.geo_assignment_blocks(
          design, geo_metadata=geo_metadata, map_config=map_config, **kwargs
      )
    else:
      blocks = summarizer_base.BaseSummarizer(
          geo_metadata=geo_metadata, map_config=map_config
      )._geo_assignment_blocks(design, **kwargs)
    map_spec, legend = self._unpack_map_row(blocks)
    self.assertEqual(map_spec.report_view, 'full_only')
    self.assertEqual(
        list(map_spec.warnings or ()),
        [
            (
                '1 geo has no matching boundary polygon and will be omitted'
                ' from the map: 999.'
            ),
            'Low pretest volume.',
        ],
    )
    self.assertEqual(
        list(map_spec.infos or ()),
        ['Excluded geos: Chicago, IL', 'Data covers 90 days.'],
    )
    chart_json = json.loads(map_spec.chart_json)
    self.assertIn(
        'Pretest conversion value',
        [t['title'] for t in chart_json['layer'][1]['encoding']['tooltip']],
    )
    self.assertEqual(legend.report_view, 'full_only')
    self.assertEqual(legend.share_label, 'conversion value')

  @parameterized.named_parameters(
      (
          'single_design',
          'single',
          [
              ('Excluded geos: Chicago', None),
              ('90-day pretest window.', None),
          ],
          [None],
          [
              formatter.TextSpec(
                  'Split is balanced.',
                  takeaway=True,
                  candidate=None,
                  report_view='full_only',
              ),
          ],
      ),
      (
          'single_entry_mapping',
          'single_mapping',
          [
              ('Excluded geos: Chicago', None),
              ('90-day pretest window.', None),
          ],
          ['cand-1'],
          [
              formatter.TextSpec(
                  'Split is balanced.',
                  takeaway=True,
                  candidate='cand-1',
                  report_view='full_only',
              ),
          ],
      ),
      (
          'multi_design_differing_excluded',
          'multi',
          [
              ('90-day pretest window.', None),
              ('Excluded geos: Chicago', 'cand-1'),
          ],
          ['cand-1', 'cand-2'],
          [],
      ),
  )
  def test_geo_assignment_blocks_no_map_fallback(
      self,
      mode: str,
      expected_details: list[tuple[str, str | None]],
      expected_candidates: list[str | None],
      expected_takeaways: list[formatter.TextSpec],
  ):
    if mode == 'single':
      designs: api.Design | dict[str, api.Design] = self._design(
          excluded={'602'}
      )
    elif mode == 'single_mapping':
      designs = {'cand-1': self._design(excluded={'602'})}
    else:
      designs = {
          'cand-1': self._design(excluded={'602'}),
          'cand-2': self._design(),
      }
    blocks = summarizer_base.geo_assignment_blocks(
        designs,
        chart_id='geo-map',
        framing=charts.Framing('Where?', takeaway='Split is balanced.'),
        geo_metadata={'501': 'NYC', '602': 'Chicago', '803': 'LA'},
        map_config=None,
        report_view='full_only',
        response_is_value=True,
        extra_warnings=['', '   ', 'Check overlap.'],
        extra_infos=['', '\t', '90-day pretest window.'],
    )
    self.assertEqual(
        blocks[:2],
        [
            formatter.CalloutSpec(
                title='Map boundaries not configured',
                text=(
                    'Pass `map_config` and `geo_metadata` from'
                    ' `map_config_from_table(...)` to render the region'
                    ' boundary map.'
                ),
                report_view='full_only',
            ),
            formatter.CalloutSpec(
                'Check overlap.', tone='warning', report_view='full_only'
            ),
        ],
    )
    expected_texts = [
        formatter.TextSpec(
            txt, detail=True, candidate=cand, report_view='full_only'
        )
        for txt, cand in expected_details
    ]
    self.assertEqual(
        [b for b in blocks if isinstance(b, formatter.TextSpec)],
        [*expected_texts, *expected_takeaways],
    )
    legends = [b for b in blocks if isinstance(b, formatter.LegendSpec)]
    self.assertEqual([leg.candidate for leg in legends], expected_candidates)
    self.assertEqual(legends[0].share_label, 'conversion value')

  @parameterized.named_parameters(
      ('warnings_str', 'extra_warnings', 'warn'),
      ('warnings_bytes', 'extra_warnings', b'warn'),
      ('warnings_mapping', 'extra_warnings', {'msg': 'warn'}),
      ('infos_str', 'extra_infos', 'warn'),
      ('infos_bytes', 'extra_infos', b'warn'),
      ('infos_mapping', 'extra_infos', {'msg': 'warn'}),
  )
  def test_geo_assignment_blocks_rejects_invalid_message_containers(
      self, param_name: str, bad_value: Any
  ):
    with self.assertRaisesRegex(TypeError, param_name):
      summarizer_base.geo_assignment_blocks(
          self._design(),
          chart_id='geo-map',
          framing=charts.Framing('Map'),
          **{param_name: bad_value},
      )

  def test_geo_assignment_blocks_dataframe_metadata(self):
    map_config, _ = _map_config()
    metadata_df = pd.DataFrame({
        'location': ['501', '803', '602'],
        'geo_name': ['New York, NY', 'Los Angeles, CA', 'Chicago, IL'],
    })
    blocks = summarizer_base.geo_assignment_blocks(
        self._design(excluded={'602'}),
        chart_id='geo-map',
        framing=charts.Framing('Where?'),
        geo_metadata=metadata_df,
        map_config=map_config,
    )
    map_spec, legend = self._unpack_map_row(blocks)
    self.assertEqual(list(map_spec.infos or ()), ['Excluded geos: Chicago, IL'])
    self.assertIn('New York, NY', legend.items[0].names)

  @parameterized.named_parameters(
      ('single_design_no_map', False, False, 'selected_design_id'),
      ('single_design_with_map', False, True, 'selected_design_id'),
      ('missing_id_no_map', True, False, 'missing-id'),
      ('missing_id_with_map', True, True, 'missing-id'),
  )
  def test_geo_assignment_blocks_invalid_selected_design_id(
      self, use_mapping: bool, with_map: bool, err_regex: str
  ):
    map_config, _ = _map_config()
    designs = (
        {'cand-1': self._design(), 'cand-2': self._design()}
        if use_mapping
        else self._design()
    )
    with self.assertRaisesRegex(ValueError, err_regex):
      summarizer_base.geo_assignment_blocks(
          designs,
          chart_id='geo-map',
          framing=charts.Framing('Where?'),
          map_config=map_config if with_map else None,
          selected_design_id='missing-id' if use_mapping else 'cand-1',
      )


if __name__ == '__main__':
  absltest.main()
