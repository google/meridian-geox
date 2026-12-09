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

"""Tests for GeoX design report charts."""

import dataclasses
import datetime
import itertools
import json
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import design_charts
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils


def _reject_non_finite(token: str) -> None:
  raise ValueError(f'Non-finite value in chart JSON: {token}')


def _finite_spec(chart: Any) -> dict[str, Any]:
  """Returns the chart's spec, failing on NaN or infinite values."""
  return json.loads(charts.to_json(chart), parse_constant=_reject_non_finite)


def _rows(spec: dict[str, Any], field: str) -> list[dict[str, Any]]:
  """Returns the rows of the inline dataset whose rows have `field`."""
  return next(
      rows
      for rows in spec['datasets'].values()
      if rows and isinstance(rows[0], dict) and field in rows[0]
  )


class DesignChartsTest(absltest.TestCase):

  def _datasets(self, spec: dict[str, object]) -> list[list[dict[str, object]]]:
    datasets = spec.get('datasets', {})
    assert isinstance(datasets, dict)
    return list(datasets.values())

  def test_calendar_chart_with_ramp_and_cooldown(self):
    schedule = report_data.design_schedule(
        '2020-04-01',
        datetime.timedelta(days=30),
        ramp_days=5,
        cooldown_days=7,
    )
    chart = design_charts.test_calendar_chart(schedule)
    spec = json.loads(
        charts.to_json(chart, charts.Framing('When does the test run?'))
    )

    hconcat = spec['hconcat']
    self.assertLen(hconcat, 2)
    self.assertEqual(hconcat[0]['title']['text'], 'April 2020')
    self.assertEqual(hconcat[0]['height'], 150)
    self.assertEqual(hconcat[1]['title']['text'], 'May 2020')
    self.assertEqual(spec['config']['legend']['symbolType'], 'square')

    rows = list(itertools.chain.from_iterable(self._datasets(spec)))
    by_day = {row['day_label']: row for row in rows}
    self.assertEqual(by_day['Wed, Apr 1, 2020']['phase'], 'Ramp-up')
    self.assertEqual(by_day['Wed, Apr 1, 2020']['week'], 0)
    self.assertEqual(by_day['Sun, Apr 5, 2020']['phase'], 'Ramp-up')
    self.assertEqual(by_day['Sun, Apr 5, 2020']['week'], 0)
    self.assertEqual(by_day['Mon, Apr 6, 2020']['phase'], 'Test')
    self.assertEqual(by_day['Mon, Apr 6, 2020']['week'], 1)
    self.assertEqual(by_day['Thu, Apr 30, 2020']['phase'], 'Test')
    self.assertEqual(by_day['Fri, May 1, 2020']['phase'], 'Cooldown')
    self.assertEqual(by_day['Thu, May 7, 2020']['phase'], 'Cooldown')
    self.assertEqual(
        by_day['Fri, May 8, 2020']['phase'], charts.NOT_IN_TEST_LABEL
    )

    shaded_scale = hconcat[0]['layer'][1]['encoding']['color']['scale']
    self.assertEqual(shaded_scale['domain'], ['Ramp-up', 'Test', 'Cooldown'])

  def test_calendar_chart_without_ramp_or_cooldown(self):
    schedule = report_data.design_schedule(
        '2020-08-01', datetime.timedelta(days=31)
    )
    chart = design_charts.test_calendar_chart(schedule)
    spec = json.loads(
        charts.to_json(chart, charts.Framing('When does the test run?'))
    )

    # Framing sets the outer title while preserving the single month header.
    self.assertEqual(spec['title']['text'], 'When does the test run?')
    panel = spec['hconcat'][0]
    # August 2020 starts on Saturday and needs 6 week rows (0..5).
    self.assertEqual(panel['title']['text'], 'August 2020')
    self.assertEqual(panel['width'], 210)
    self.assertEqual(panel['height'], 180)
    self.assertEqual(
        panel['layer'][0]['encoding']['x']['axis'],
        {'domain': False, 'labelAngle': 0, 'orient': 'top', 'ticks': False},
    )
    y_domain = panel['layer'][0]['encoding']['y']['scale']['domain']
    self.assertEqual(y_domain, [0, 1, 2, 3, 4, 5])
    shaded_scale = panel['layer'][1]['encoding']['color']['scale']
    self.assertEqual(shaded_scale['domain'], ['Test'])

  def test_calendar_chart_full_ramp_omits_test_phase(self):
    schedule = report_data.design_schedule(
        '2020-04-01', datetime.timedelta(days=7), ramp_days=7
    )
    chart = design_charts.test_calendar_chart(schedule)
    spec = json.loads(charts.to_json(chart))

    panel = spec['hconcat'][0]
    shaded_scale = panel['layer'][1]['encoding']['color']['scale']
    self.assertEqual(shaded_scale['domain'], ['Ramp-up'])

  def test_calendar_chart_wraps_more_than_three_months(self):
    schedule = report_data.design_schedule(
        '2020-11-15', datetime.timedelta(days=90), cooldown_days=7
    )
    chart = design_charts.test_calendar_chart(schedule)
    spec = json.loads(charts.to_json(chart))

    self.assertIn('vconcat', spec)
    self.assertLen(spec['vconcat'], 2)
    self.assertLen(spec['vconcat'][0]['hconcat'], 3)
    self.assertEqual(
        [panel['title']['text'] for panel in spec['vconcat'][0]['hconcat']],
        ['November 2020', 'December 2020', 'January 2021'],
    )
    self.assertEqual(
        spec['vconcat'][1]['hconcat'][0]['title']['text'], 'February 2021'
    )


class DataQualityChartsTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # No test mutates these, so they are built once.
    cls.design = report_test_utils.make_quality_design()
    quality = report_data.pretest_quality(cls.design)
    assert quality is not None
    cls.quality = quality
    cls.map_config, cls.names = maps.map_config_from_table(
        report_test_utils.boundary_table(cls.quality.geos),
        region_name='United States',
    )
    cls.anomalies = report_data.geo_week_anomalies(
        report_data.weekly_geo_conversions(cls.design, cls.quality)
    )

  @parameterized.named_parameters(
      ('daily', False, 'Avg daily conversions'),
      ('weekly', True, 'Avg weekly conversions'),
  )
  def test_usable_geos_map(self, is_weekly, average_title):
    geo_frame = report_data.geo_quality_frame(self.design, self.quality)
    chart = design_charts.usable_geos_map(
        geo_frame, self.map_config, self.names, is_weekly=is_weekly
    )
    spec = _finite_spec(chart)

    self.assertEqual(spec['projection'], {'type': 'albersUsa'})
    encoding = spec['layer'][1]['encoding']
    self.assertEqual(
        encoding['color']['scale'],
        {
            'domain': [
                'Has data',
                'Flagged by quality checks',
                'No conversions',
                'Excluded by you',
            ],
            'range': [
                charts.DARK_BLUE,
                '#F29900',
                charts.RED,
                charts.GREY_700,
            ],
        },
    )
    self.assertEqual(
        [tooltip['title'] for tooltip in encoding['tooltip']],
        [
            'Geo',
            'Location',
            'Status',
            'Stratum',
            average_title,
            'Volatility (CV %)',
        ],
    )
    rows = {row['location']: row for row in _rows(spec, 'status')}
    self.assertLen(rows, len(self.quality.geos))
    self.assertEqual(
        rows[report_test_utils.FLAGGED_GEO]['status'],
        'Flagged by quality checks',
    )
    self.assertEqual(rows[report_test_utils.FLAGGED_GEO]['stratum'], '')
    self.assertEqual(rows['200501']['stratum'], 'Stratum 1')
    self.assertEqual(rows['200501']['geo_name'], 'Geo 200501')
    # The CV shows as a percentage.
    cv = geo_frame.set_index('location')['cv']
    self.assertAlmostEqual(rows['200501']['cv_pct'], cv['200501'] * 100)
    self.assertIsNone(rows[report_test_utils.EMPTY_GEO]['cv_pct'])

  def test_usable_geos_map_handles_float_strata_and_none_cv(self):
    geo_frame = report_data.geo_quality_frame(self.design, self.quality)
    geo_frame['stratum'] = [
        float(stratum) if stratum is not None else float('nan')
        for stratum in geo_frame['stratum']
    ]
    geo_frame['cv'] = geo_frame['cv'].astype(object)
    geo_frame.loc[
        geo_frame['location'] == report_test_utils.EMPTY_GEO, 'cv'
    ] = None
    spec = _finite_spec(
        design_charts.usable_geos_map(geo_frame, self.map_config, self.names)
    )

    rows = {row['location']: row for row in _rows(spec, 'status')}
    self.assertEqual(rows['200501']['stratum'], 'Stratum 1')
    self.assertEqual(rows[report_test_utils.FLAGGED_GEO]['stratum'], '')
    self.assertIsNone(rows[report_test_utils.EMPTY_GEO]['cv_pct'])

  def test_usable_geos_map_omits_empty_stratum_tooltip(self):
    design = dataclasses.replace(self.design, geo_stratum_labels=None)
    spec = _finite_spec(
        design_charts.usable_geos_map(
            report_data.geo_quality_frame(design, self.quality),
            self.map_config,
            self.names,
        )
    )

    tooltip_titles = [
        tooltip['title'] for tooltip in spec['layer'][1]['encoding']['tooltip']
    ]
    self.assertNotIn('Stratum', tooltip_titles)

  @parameterized.named_parameters(
      ('with_currency', '$', 'Daily spend ($)'),
      ('default_currency', '', 'Daily spend'),
  )
  def test_pretest_totals_chart_with_spend(self, currency_symbol, spend_title):
    totals = report_data.pretest_totals(self.design, self.quality)
    spec = _finite_spec(
        design_charts.pretest_totals_chart(
            totals, currency_symbol=currency_symbol
        )
    )

    spend_panel, conversions_panel = spec['vconcat']
    self.assertEqual(
        spend_panel['layer'][0]['encoding']['y']['title'], spend_title
    )
    # Both panels zoom in on the totals instead of starting at zero.
    for panel in (spend_panel, conversions_panel):
      self.assertEqual(
          panel['layer'][0]['encoding']['y']['scale'], {'zero': False}
      )
    self.assertEqual(
        spend_panel['layer'][0]['encoding']['x']['axis'],
        {'labels': False, 'ticks': False},
    )
    self.assertEqual(spend_panel['layer'][0]['mark']['point'], 'transparent')
    self.assertEqual(
        spend_panel['layer'][1]['transform'], [{'filter': 'datum.marked'}]
    )
    self.assertEqual(
        conversions_panel['layer'][0]['mark']['color'], charts.ORANGE
    )
    self.assertEqual(
        conversions_panel['layer'][0]['mark']['point'], 'transparent'
    )
    self.assertNotIn('axis', conversions_panel['layer'][0]['encoding']['x'])
    self.assertEqual(conversions_panel['height'], 110)

  def test_pretest_totals_chart_without_spend(self):
    totals = report_data.pretest_totals(self.design, self.quality).drop(
        columns=['spend']
    )
    spec = _finite_spec(
        design_charts.pretest_totals_chart(totals, is_weekly=True)
    )

    self.assertNotIn('vconcat', spec)
    self.assertEqual(spec['height'], 220)
    self.assertEqual(
        spec['layer'][0]['encoding']['y']['title'], 'Weekly conversions'
    )
    self.assertEqual(spec['layer'][0]['mark']['point'], 'transparent')

  def test_geo_week_heatmaps(self):
    geos = report_data.heatmap_geos(self.anomalies, max_geos=6)
    names = {report_test_utils.GAP_GEO: 'Gap city'}
    order = [names.get(geo, geo) for geo in geos]

    gaps = _finite_spec(
        design_charts.tracking_gaps_heatmap(self.anomalies, geos, names)
    )
    cells, zeros = gaps['layer']
    self.assertEqual(cells['encoding']['y']['sort'], order)
    self.assertEqual(gaps['height'], 15 * len(geos))
    self.assertEqual(
        cells['encoding']['color']['condition']['value'], '#FCE8E6'
    )
    gaps_scale = cells['encoding']['color']['scale']
    self.assertEqual(gaps_scale['type'], 'sqrt')
    self.assertTrue(gaps_scale['clamp'])
    self.assertEqual(gaps_scale['domain'][0], 0.0)
    self.assertGreater(gaps_scale['domain'][1], 0.0)
    self.assertEqual(zeros['transform'], [{'filter': 'datum.conversions <= 0'}])
    self.assertEqual(zeros['mark']['fontSize'], 10)
    self.assertEqual(zeros['encoding']['tooltip'], cells['encoding']['tooltip'])
    rows = _rows(gaps, 'geo_name')
    self.assertCountEqual({row['geo_name'] for row in rows}, order)
    gap_label = f'{report_test_utils.GAP_WEEK_START:%Y-%m-%d}'
    gap_week = next(
        row
        for row in rows
        if row['geo_name'] == 'Gap city' and row['week'] == gap_label
    )
    self.assertEqual(gap_week['conversions'], 0.0)

    unusual = _finite_spec(
        design_charts.unusual_weeks_heatmap(self.anomalies, geos, names)
    )
    self.assertEqual(unusual['encoding']['y']['sort'], order)
    # Reversed, redblue colours spikes (high z) red and drops blue.
    self.assertEqual(
        unusual['encoding']['color']['scale'],
        {
            'scheme': 'redblue',
            'reverse': True,
            'domain': [-3.0, 3.0],
            'clamp': True,
        },
    )

  @parameterized.named_parameters(
      (
          'disambiguates_duplicate_names',
          ('200501', '200803'),
          {'200501': 'X', '200803': 'X'},
          ['X (200501)', 'X (200803)'],
      ),
      (
          'deduplicates_geos',
          ('200501', '200501'),
          {'200501': 'New York'},
          ['New York'],
      ),
  )
  def test_heatmap_y_labels(self, geos, names, expected_sort):
    spec = _finite_spec(
        design_charts.unusual_weeks_heatmap(self.anomalies, geos, names)
    )
    self.assertEqual(spec['encoding']['y']['sort'], expected_sort)

  def test_heatmaps_guard_empty_geos_height(self):
    gaps = _finite_spec(
        design_charts.tracking_gaps_heatmap(self.anomalies, (), {})
    )
    unusual = _finite_spec(
        design_charts.unusual_weeks_heatmap(self.anomalies, (), {})
    )
    self.assertEqual(gaps['height'], 15)
    self.assertEqual(unusual['height'], 15)


if __name__ == '__main__':
  absltest.main()
