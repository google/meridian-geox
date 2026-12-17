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

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import itertools
import json
import math
import re
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from meridian_geox import api
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import design_charts
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_data
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations import report_text
import pandas as pd

_SELECTED = f'datum.design_id == {charts.DESIGN_SELECTION}'
# `charts.date_x()`: 'Apr 3' ticks at least a day apart; Jan 1 shows the year.
_DATE_X = {
    'field': 'date',
    'type': 'temporal',
    'title': None,
    'axis': {
        'labelExpr': charts.DATE_LABEL_EXPR,
        'labelOverlap': True,
        'tickMinStep': 86_400_000,
    },
}


_finite_spec = report_test_utils.finite_spec
_rows = report_test_utils.spec_rows
_layer = report_test_utils.spec_layer


def _params(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
  """Returns the top-level parameters of the spec by name."""
  return {param['name']: param for param in spec['params']}


def _tooltip_titles(layer: dict[str, Any]) -> list[str]:
  """Returns the tooltip titles of a chart or layer."""
  return [tooltip['title'] for tooltip in layer['encoding']['tooltip']]


def _candidate(
    rank: int,
    spend: float,
    mde: float,
    *,
    max_cpic: float = 1.5,
    share: float | None = 0.3,
    r2: float | None = 0.9,
) -> report_data.CandidateMetrics:
  """Comparison metrics of a single-cell candidate."""
  summary = report_data.CandidateSummary(
      design_id=f'cand{rank}',
      rank=rank,
      name=report_text.option_name(rank),
      cells={},
      total_spend=spend,
      holdback_spend=spend,
      max_mde=mde,
      meets_mde=None,
      meets_budget=None,
      meets_cpic=None,
  )
  return report_data.CandidateMetrics(
      summary=summary,
      chance=None,
      max_cpic=max_cpic,
      treatment_share=share,
      r2=r2,
      min_r2=0.8,
      aa_p_value=0.5,
      alpha=0.1,
  )


def _domains(expr: str) -> list[list[float]]:
  """The [low, high] domains in a tradeoff domain expression, in order."""
  return [json.loads(match) for match in re.findall(r'\[[^\]]+,[^\]]+\]', expr)]


def _plot(spec: dict[str, Any]) -> dict[str, Any]:
  """The bubbles of a tradeoff chart spec, under its view toggle if any."""
  return spec['vconcat'][-1] if 'vconcat' in spec else spec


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

  def test_sensitivity_curve_chart_with_and_without_goal(self):
    curve = report_data.SensitivityCurve(
        mde=0.0126,
        target_power=0.8,
        target_mde=0.025,
        meets_mde=True,
        x_max=0.03375,
        points=((0.0, 0.05), (0.0126, 0.8), (0.025, 0.99), (0.03375, 1.0)),
    )
    spec = _finite_spec(design_charts.sensitivity_curve_chart(curve))
    self.assertEqual(spec['width'], 440)
    self.assertEqual(spec['height'], 230)
    # 9 layers: band rect+text, power rule, shaded area, curve line,
    # goal rule+text, MDE dot+text.
    self.assertLen(spec['layer'], 9)
    # Area and line clip to domain; transparent hover points track every x.
    self.assertTrue(spec['layer'][3]['mark']['clip'])
    self.assertTrue(spec['layer'][4]['mark']['clip'])
    self.assertEqual(spec['layer'][4]['mark']['point'], 'transparent')
    self.assertEqual(
        [
            (t['field'], t['title'], t['format'])
            for t in spec['layer'][4]['encoding']['tooltip']
        ],
        [
            ('lift', 'True campaign lift', '.2%'),
            ('power', 'Chance of confirming lift', '.0%'),
        ],
    )
    self.assertEqual(
        [
            (t['field'], t['title'], t['format'])
            for t in spec['layer'][7]['encoding']['tooltip']
        ],
        [
            ('lift', 'Detectable lift (MDE)', '.2%'),
            ('power', 'Target chance', '.0%'),
        ],
    )
    # Powered area only shades lifts >= MDE.
    area_data = spec['datasets'][spec['layer'][3]['data']['name']]
    self.assertEqual(
        [row['lift'] for row in area_data], [0.0126, 0.025, 0.03375]
    )
    # Default labels sit right of their vertical markers.
    self.assertEqual(spec['layer'][6]['mark']['align'], 'left')
    self.assertGreater(spec['layer'][6]['mark']['dx'], 0)
    self.assertEqual(spec['layer'][8]['mark']['align'], 'left')
    self.assertGreater(spec['layer'][8]['mark']['dx'], 0)
    self.assertGreater(spec['layer'][8]['mark']['dy'], 0)
    x_enc = spec['layer'][0]['encoding']['x']
    self.assertEqual(x_enc['scale'], {'domain': [0.0, 0.03375], 'nice': False})
    self.assertEqual(x_enc['axis']['format'], '.1%')
    y_enc = spec['layer'][0]['encoding']['y']
    self.assertEqual(y_enc['scale']['domain'], [0, 1])
    rows = list(itertools.chain.from_iterable(self._datasets(spec)))
    labels = {row['label'] for row in rows if 'label' in row}
    self.assertEqual(
        labels,
        {
            'High-confidence zone (≥ 80% chance)',
            'Goal (2.5%)',
            'Detectable lift: 1.3%',
        },
    )

    no_goal = report_data.SensitivityCurve(
        mde=0.04,
        target_power=0.85,
        target_mde=None,
        meets_mde=None,
        x_max=0.088,
        points=((0.0, 0.05), (0.04, 0.85), (0.088, 0.999)),
    )
    no_goal_spec = _finite_spec(design_charts.sensitivity_curve_chart(no_goal))
    # Without target_mde the 2 goal layers are omitted.
    self.assertLen(no_goal_spec['layer'], 7)
    no_goal_rows = list(
        itertools.chain.from_iterable(self._datasets(no_goal_spec))
    )
    self.assertIn(
        'High-confidence zone (≥ 85% chance)',
        {row['label'] for row in no_goal_rows if 'label' in row},
    )
    # Out-of-domain target_mde omits the goal rule instead of plotting off-axis.
    for out_of_range in (0.0, 0.2, float('nan'), float('inf')):
      oob_spec = _finite_spec(
          design_charts.sensitivity_curve_chart(
              dataclasses.replace(no_goal, target_mde=out_of_range)
          )
      )
      self.assertLen(oob_spec['layer'], 7)

    # Steep low-MDE curves move the zone label to an unobstructed right slot.
    steep_curve = report_data.SensitivityCurve(
        mde=0.013,
        target_power=0.8,
        target_mde=0.08,
        meets_mde=True,
        x_max=0.108,
        points=(
            (0.0, 0.05),
            (0.013, 0.8),
            (0.02, 0.96),
            (0.08, 1.0),
            (0.108, 1.0),
        ),
    )
    steep_spec = _finite_spec(
        design_charts.sensitivity_curve_chart(steep_curve)
    )
    self.assertEqual(steep_spec['layer'][1]['mark']['align'], 'right')
    steep_row = steep_spec['datasets'][
        steep_spec['layer'][1]['data']['name']
    ][0]
    self.assertEqual((steep_row['zone_x'], steep_row['zone_y']), (0.08, 0.8))

    steep_no_goal = _finite_spec(
        design_charts.sensitivity_curve_chart(
            dataclasses.replace(steep_curve, target_mde=None, meets_mde=None)
        )
    )
    self.assertEqual(steep_no_goal['layer'][1]['mark']['align'], 'right')
    steep_no_goal_row = steep_no_goal['datasets'][
        steep_no_goal['layer'][1]['data']['name']
    ][0]
    self.assertEqual(
        (steep_no_goal_row['zone_x'], steep_no_goal_row['zone_y']), (0.108, 0.8)
    )

    # A goal just right of the rising curve still leaves the right slot clear.
    near_goal = _finite_spec(
        design_charts.sensitivity_curve_chart(
            dataclasses.replace(steep_curve, target_mde=0.04)
        )
    )
    self.assertEqual(near_goal['layer'][1]['mark']['align'], 'right')
    near_goal_row = near_goal['datasets'][
        near_goal['layer'][1]['data']['name']
    ][0]
    self.assertEqual(
        (near_goal_row['zone_x'], near_goal_row['zone_y']), (0.108, 0.8)
    )

    # When target_power >= 0.9, clearance still checks midpoint inside the band.
    high_power = _finite_spec(
        design_charts.sensitivity_curve_chart(
            dataclasses.replace(steep_curve, target_power=0.92)
        )
    )
    self.assertEqual(high_power['layer'][1]['mark']['align'], 'right')

    def zone_label(curve):
      spec = _finite_spec(design_charts.sensitivity_curve_chart(curve))
      layers = [
          layer
          for layer in spec['layer']
          if layer['encoding'].get('x', {}).get('field') == 'zone_x'
      ]
      if not layers:
        return None
      (layer,) = layers
      row = spec['datasets'][layer['data']['name']][0]
      return row['label'], row['zone_x'], row['zone_y'], layer['mark']['align']

    # A slot that fits the full label gets it.
    self.assertEqual(
        zone_label(steep_curve),
        ('High-confidence zone (≥ 80% chance)', 0.08, 0.8, 'right'),
    )
    # A band too thin for a label above the rule leaves only the top-left
    # slot, which fits the short label.
    self.assertEqual(
        zone_label(
            dataclasses.replace(
                steep_curve, target_power=0.95, target_mde=None, meets_mde=None
            )
        ),
        ('≥ 95%', 0.0, 1.0, 'left'),
    )
    # With no slot wide enough for the short label either, the band stays
    # unlabelled.
    self.assertIsNone(
        zone_label(
            report_data.SensitivityCurve(
                mde=0.001,
                target_power=0.95,
                target_mde=None,
                meets_mde=None,
                x_max=0.108,
                points=((0.0, 0.05), (0.001, 0.99), (0.108, 1.0)),
            )
        )
    )
    # No slot fits the full label in a crowded chart, so it falls back to the
    # short label instead of colliding with the curve.
    crowded = report_data.SensitivityCurve(
        mde=0.01,
        target_power=0.8,
        target_mde=0.03,
        meets_mde=True,
        x_max=0.05,
        points=((0.0, 0.05), (0.01, 0.8), (0.015, 0.9), (0.05, 1.0)),
    )
    self.assertEqual(zone_label(crowded), ('≥ 80%', 0.0, 1.0, 'left'))

    # Labels near the right edge flip alignment inward to prevent clipping.
    edge_curve = report_data.SensitivityCurve(
        mde=0.08,
        target_power=0.8,
        target_mde=0.09,
        meets_mde=True,
        x_max=0.1,
        points=((0.0, 0.05), (0.08, 0.8), (0.1, 0.95)),
    )
    edge_spec = _finite_spec(design_charts.sensitivity_curve_chart(edge_curve))
    self.assertEqual(edge_spec['layer'][6]['mark']['align'], 'right')
    self.assertLess(edge_spec['layer'][6]['mark']['dx'], 0)
    self.assertEqual(edge_spec['layer'][8]['mark']['align'], 'right')
    self.assertLess(edge_spec['layer'][8]['mark']['dx'], 0)
    self.assertLess(edge_spec['layer'][8]['mark']['dy'], 0)

    # MDE just left of a nearby goal also flips inward to avoid crossing it.
    close_goal = report_data.SensitivityCurve(
        mde=0.04,
        target_power=0.8,
        target_mde=0.05,
        meets_mde=True,
        x_max=0.088,
        points=((0.0, 0.05), (0.04, 0.8), (0.05, 0.92), (0.088, 1.0)),
    )
    close_spec = _finite_spec(design_charts.sensitivity_curve_chart(close_goal))
    self.assertEqual(close_spec['layer'][6]['mark']['align'], 'left')
    self.assertEqual(close_spec['layer'][8]['mark']['align'], 'right')
    self.assertLess(close_spec['layer'][8]['mark']['dx'], 0)
    self.assertLess(close_spec['layer'][8]['mark']['dy'], 0)

    # High target_power (>= 0.85) keeps flipped MDE label below the rule.
    high_power_spec = _finite_spec(
        design_charts.sensitivity_curve_chart(
            dataclasses.replace(close_goal, target_power=0.9)
        )
    )
    self.assertEqual(high_power_spec['layer'][8]['mark']['align'], 'right')
    self.assertGreater(high_power_spec['layer'][8]['mark']['dy'], 0)

    # Missed goal (goal < mde) stays right-aligned and escalates narrow misses.
    narrow_miss = report_data.SensitivityCurve(
        mde=0.02504,
        target_power=0.8,
        target_mde=0.025,
        meets_mde=False,
        x_max=0.056,
        points=((0.0, 0.05), (0.025, 0.79), (0.02504, 0.8), (0.056, 1.0)),
    )
    miss_spec = _finite_spec(design_charts.sensitivity_curve_chart(narrow_miss))
    self.assertEqual(miss_spec['layer'][8]['mark']['align'], 'left')
    self.assertGreater(miss_spec['layer'][8]['mark']['dx'], 0)
    self.assertEqual(
        miss_spec['layer'][7]['encoding']['tooltip'][0]['format'], '.3%'
    )
    miss_labels = {
        row['label']
        for row in itertools.chain.from_iterable(self._datasets(miss_spec))
        if 'label' in row
    }
    self.assertIn('Detectable lift: 2.504%', miss_labels)
    self.assertIn('Goal (2.500%)', miss_labels)

    # Low MDE (<= 0.35 * x_max) stays right-aligned; tiny x_max uses .2%.
    low_mde_close = report_data.SensitivityCurve(
        mde=0.002,
        target_power=0.8,
        target_mde=0.0025,
        meets_mde=True,
        x_max=0.008,
        points=((0.0, 0.05), (0.002, 0.8), (0.0025, 0.9), (0.008, 1.0)),
    )
    low_spec = _finite_spec(
        design_charts.sensitivity_curve_chart(low_mde_close)
    )
    self.assertEqual(
        low_spec['layer'][0]['encoding']['x']['axis']['format'], '.2%'
    )
    self.assertEqual(low_spec['layer'][8]['mark']['align'], 'left')

  def test_sensitivity_curve_chart_validation_errors(self):
    curve = report_data.SensitivityCurve(
        mde=0.02,
        target_power=0.8,
        target_mde=None,
        meets_mde=None,
        x_max=0.044,
        points=((0.0, 0.05), (0.02, 0.8), (0.044, 0.99)),
    )
    bad_curves = (
        dataclasses.replace(curve, points=()),
        dataclasses.replace(curve, x_max=0.0),
        dataclasses.replace(curve, x_max=float('inf')),
        dataclasses.replace(curve, mde=0.0),
        dataclasses.replace(curve, mde=0.05),
        dataclasses.replace(curve, target_power=0.0),
        dataclasses.replace(curve, target_power=1.0),
        dataclasses.replace(curve, points=((0.0, float('nan')), (0.02, 0.8))),
        dataclasses.replace(curve, points=((float('inf'), 0.5), (0.02, 0.8))),
    )
    for bad in bad_curves:
      with self.assertRaisesRegex(ValueError, 'finite non-empty points'):
        design_charts.sensitivity_curve_chart(bad)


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
        report_data.weekly_geo_conversions(cls.design, cls.quality),
        report_data.marked_weeks(cls.design, cls.quality),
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
    self.assertEqual(conversions_panel['layer'][0]['encoding']['x'], _DATE_X)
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
    self.assertEqual(
        cells['encoding']['color']['legend'],
        {'format': '~s', 'labelOverlap': 'greedy', 'labelSeparation': 6},
    )
    rows = _rows(gaps, 'geo_name')
    self.assertCountEqual({row['geo_name'] for row in rows}, order)
    gap_label = report_text.short_date(
        report_test_utils.GAP_WEEK_START.date(), include_year=True
    )
    gap_axis_label = report_text.short_date(
        report_test_utils.GAP_WEEK_START.date(), include_year=False
    )
    self.assertEqual(cells['encoding']['x']['sort'][0], gap_axis_label)
    self.assertEqual(cells['encoding']['x']['axis'], {'labelAngle': -45})
    self.assertEqual(
        cells['encoding']['tooltip'][1]['field'], 'week_tooltip'
    )
    gap_week = next(
        row
        for row in rows
        if row['geo_name'] == 'Gap city' and row['week_tooltip'] == gap_label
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
    # Marked weeks, which are not scored, are grey.
    self.assertEqual(
        unusual['encoding']['color']['condition'],
        {'test': 'datum.marked', 'value': charts.GREY_300},
    )
    marked_rows = [row for row in _rows(unusual, 'marked') if row['marked']]
    self.assertNotEmpty(marked_rows)

    cross_year = self.anomalies.copy()
    cross_dates = [
        pd.Timestamp('2019-12-30') + pd.Timedelta(weeks=i)
        for i in range(len(cross_year['week'].unique()))
    ]
    week_map = dict(zip(sorted(cross_year['week'].unique()), cross_dates))
    cross_year['week'] = cross_year['week'].map(week_map)
    cross_spec = _finite_spec(
        design_charts.tracking_gaps_heatmap(cross_year, geos, names)
    )
    self.assertEqual(
        cross_spec['layer'][0]['encoding']['x']['sort'][:2],
        ['Dec 30, 2019', 'Jan 6, 2020'],
    )
    self.assertEqual({row['z'] for row in marked_rows}, {0.0})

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


def _tradeoff_spec(
    metrics: Sequence[report_data.CandidateMetrics],
    *,
    selected_design_id: str = 'cand2',
    currency_symbol: str | None = '$',
    framing: charts.Framing | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
  """Spec of `tradeoff_chart`; a None currency keeps the chart's default."""
  if currency_symbol is not None:
    kwargs['currency_symbol'] = currency_symbol
  chart = design_charts.tradeoff_chart(
      metrics,
      spend_label='Campaign spend',
      selected_design_id=selected_design_id,
      **kwargs,
  )
  if chart is None:
    raise AssertionError('tradeoff_chart returned None unexpectedly.')
  return _finite_spec(chart, framing)


class TradeoffChartTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Options 1 and 2 overlap in both views, and option 4 joins them in the
    # iCPA view only.
    cls.metrics = (
        _candidate(1, 8_000.0, 0.02),
        _candidate(2, 8_000.0, 0.02, share=0.25, r2=None),
        _candidate(3, 12_000.0, 0.03, max_cpic=1.0, share=0.2, r2=0.7),
        _candidate(4, 8_000.0, 0.03),
    )
    cls.spec = _tradeoff_spec(
        cls.metrics, target_mde=0.025, target_cpic=1.2
    )
    cls.toggle, cls.plot = cls.spec['vconcat']

  def test_bubbles(self):
    self.assertEqual((self.plot['width'], self.plot['height']), (380, 260))
    self.assertEqual(self.toggle['height'], 26)
    bubble_layer = _layer(self.plot, 'circle')
    self.assertIn('invalid', bubble_layer['mark'])
    self.assertIsNone(bubble_layer['mark']['invalid'])
    bubbles = bubble_layer['encoding']
    self.assertEqual(
        bubbles['x']['scale'], {'domain': [7_600.0, 12_400.0], 'nice': False}
    )
    self.assertEqual(bubbles['x']['axis']['labelExpr'], '"$" + datum.label')
    self.assertTrue(bubbles['x']['axis']['labelOverlap'])
    self.assertEqual(bubbles['x']['axis']['labelSeparation'], 8)
    self.assertEqual(bubbles['x']['axis']['tickCount'], 5)
    self.assertIs(bubbles['y']['scale']['nice'], False)
    self.assertIs(bubbles['y']['scale']['zero'], False)
    self.assertEqual(
        bubbles['size']['condition']['scale'],
        {'domain': [0.0, 0.3], 'range': [40, 640]},
    )
    self.assertEqual(bubbles['fill']['condition']['test'], 'isValid(datum.r2)')
    self.assertEqual(
        bubbles['fill']['condition']['scale'],
        {
            'scheme': {'name': 'blues', 'extent': [0.3, 1.0]},
            'domain': [0.8, 1.0],
            'clamp': True,
        },
    )
    self.assertEqual(bubbles['fill']['value'], charts.GREY_300)
    for channel, selected in (('opacity', 1.0), ('strokeWidth', 3.0)):
      self.assertEqual(
          bubbles[channel]['condition'], {'test': _SELECTED, 'value': selected}
      )
    # The selected bubble draws on top of any bubble that it overlaps.
    self.assertEqual(
        bubbles['order'], {'field': 'on_top', 'type': 'quantitative'}
    )
    self.assertEqual(
        _params(self.spec)[charts.DESIGN_SELECTION]['value'], 'cand2'
    )

  def test_tooltips(self):
    self.assertEqual(
        [
            (tooltip['field'], tooltip['title'])
            for tooltip in _layer(self.plot, 'circle')['encoding']['tooltip']
        ],
        [
            ('name', 'Candidate'),
            ('spend_text', 'Campaign spend'),
            ('mde_text', 'MDE'),
            ('cpic_text', report_text.TRADEOFF_VIEW_LABELS[1]),
            ('share_text', 'Treatment share'),
            ('fit_text', 'Fit R²'),
        ],
    )
    self.assertEqual(
        [
            tuple(row[f'{name}_text'] for name in ('spend', 'mde', 'cpic'))
            + (row['share_text'], row['fit_text'])
            for row in _rows(self.spec, 'fit_text')
        ],
        [
            ('$8.0k', '2.0%', '$1.50', '30%', '0.90'),
            ('$8.0k', '2.0%', '$1.50', '25%', 'n/a'),
            ('$12.0k', '3.0%', '$1.00', '20%', '0.70'),
            ('$8.0k', '3.0%', '$1.50', '30%', '0.90'),
        ],
    )

  def test_close_bubbles_share_a_label(self):
    rows = _rows(self.spec, 'label_mde')
    self.assertEqual(
        [row['label_mde'] for row in rows],
        [
            '★ Option 1 · 30%, Option 2 · 25%',
            '',
            'Option 3 · 20%',
            'Option 4 · 30%',
        ],
    )
    self.assertEqual(
        [row['label_cpic'] for row in rows],
        [
            '★ Option 1 · 30%, Option 2 · 25%, Option 4 · 30%',
            '',
            'Option 3 · 20%',
            '',
        ],
    )

  def test_near_coincident_bubbles_share_a_label(self):
    # Identical candidates can differ by float noise; bubbles that nearly
    # cover each other still share one label.
    spec = _tradeoff_spec([
        _candidate(1, 10_000.0, 0.020),
        _candidate(2, 10_000.0003, 0.0200001),
        _candidate(3, 12_000.0, 0.030),
    ])
    self.assertEqual(
        [row['label_mde'] for row in _rows(spec, 'label_mde')],
        ['★ Option 1 · 30%, Option 2 · 30%', '', 'Option 3 · 30%'],
    )

  def test_bubble_labels_stay_inside_the_plot_and_off_other_bubbles(self):
    spec = _tradeoff_spec([
        _candidate(1, 10_000.0, 0.030),
        _candidate(2, 11_000.0, 0.020),
        _candidate(3, 11_190.0, 0.0213),
        _candidate(4, 12_000.0, 0.025),
    ])
    # Option 1 sits in the top left corner, so its label flips below and
    # starts at its bubble. Option 2 sits on the bottom border under Option
    # 3's bubble, so its label stays above but ends at its bubble, clear of
    # Option 3. Option 4's label ends at its bubble by the right border.
    self.assertEqual(
        [
            (row['label_mde'], row['below_mde'], row['align_mde'])
            for row in _rows(spec, 'label_mde')
        ],
        [
            ('★ Option 1 · 30%', True, 'left'),
            ('Option 2 · 30%', False, 'right'),
            ('Option 3 · 30%', False, 'center'),
            ('Option 4 · 30%', False, 'right'),
        ],
    )

  def test_bubble_label_may_rise_a_little_above_the_plot(self):
    # Option 1's label would end 3px above the plot. That fits the 6px
    # headroom, so it stays above rather than crossing Option 2's bubble.
    spec = _tradeoff_spec([
        _candidate(1, 11_000.0, 0.0296953),
        _candidate(2, 11_000.0, 0.0281722),
        _candidate(3, 10_000.0, 0.030),
        _candidate(4, 12_000.0, 0.020),
    ])
    row = _rows(spec, 'label_mde')[0]
    self.assertEqual(
        (row['label_mde'], row['below_mde'], row['align_mde']),
        ('★ Option 1 · 30%', False, 'center'),
    )

  def test_bubble_labels_avoid_placed_labels(self):
    spec = _tradeoff_spec([
        _candidate(1, 10_000.0, 0.025),
        _candidate(2, 10_500.0, 0.025),
        _candidate(3, 12_000.0, 0.030),
        _candidate(4, 11_000.0, 0.020),
    ])
    # Option 2's label would sit on Option 1's, so it goes below its bubble.
    self.assertEqual(
        [
            (row['label_mde'], row['below_mde'], row['align_mde'])
            for row in _rows(spec, 'label_mde')
        ][:2],
        [
            ('★ Option 1 · 30%', False, 'left'),
            ('Option 2 · 30%', True, 'center'),
        ],
    )

  def test_vertically_stacked_distinct_bubbles_keep_their_own_labels(self):
    spec = _tradeoff_spec([
        _candidate(1, 10_200.0, 0.0212),
        _candidate(2, 10_900.0, 0.0220),
        _candidate(3, 10_900.0, 0.0221, share=0.03),
    ])
    rows = _rows(spec, 'label_mde')
    # The lower of the two stacked bubbles is labelled below itself, and labels
    # near the plot borders align inward.
    self.assertEqual(
        [
            (row['label_mde'], row['below_mde'], row['align_mde'])
            for row in rows
        ],
        [
            ('★ Option 1 · 30%', False, 'left'),
            ('Option 2 · 30%', True, 'right'),
            ('Option 3 · 3%', False, 'right'),
        ],
    )
    # Each label clears its own bubble's radius (√(size / π)) by 4px.
    plot = _plot(spec)
    _, (y0, y1) = _domains(
        _layer(plot, 'circle')['encoding']['y']['scale']['domain']['expr']
    )
    px_per_mde = 260 / (y1 - y0)
    self.assertSequenceAlmostEqual(
        [(row['label_y_mde'] - row['mde']) * px_per_mde for row in rows],
        [
            math.sqrt(640 / math.pi) + 4,
            -(math.sqrt(640 / math.pi) + 4),
            math.sqrt(100 / math.pi) + 4,
        ],
        places=6,
    )
    self.assertEqual(
        [
            (
                layer['transform'][-1]['filter'],
                layer['mark']['align'],
                layer['mark']['baseline'],
                layer['encoding']['y'],
            )
            for layer in plot['layer']
            if layer['encoding'].get('text', {}).get('field') == 'label'
        ],
        [
            (
                "datum.align == 'left' && !datum.below",
                'left',
                'bottom',
                {'field': 'label_y', 'type': 'quantitative'},
            ),
            (
                "datum.align == 'right' && !datum.below",
                'right',
                'bottom',
                {'field': 'label_y', 'type': 'quantitative'},
            ),
            (
                "datum.align == 'right' && datum.below",
                'right',
                'top',
                {'field': 'label_y', 'type': 'quantitative'},
            ),
        ],
    )

  def test_pills_switch_the_y_axis(self):
    view = _params(self.spec)['geox_tradeoff_view']
    self.assertEqual(view['value'], [{'view': 'mde'}])
    self.assertEqual(view['select']['fields'], ['view'])
    self.assertFalse(view['select']['toggle'])
    self.assertEqual(
        [(row['view'], row['label']) for row in _rows(self.spec, 'label')],
        [('mde', 'MDE (%)'), ('cpic', 'Max detectable CpIC')],
    )
    selected = {'param': 'geox_tradeoff_view', 'empty': False}
    self.assertEqual(
        _layer(self.toggle, 'rect')['encoding']['fill'],
        {
            'condition': {**selected, 'value': charts.DARK_BLUE},
            'value': 'white',
        },
    )
    bubbles = _layer(self.plot, 'circle')
    pick = (
        "(geox_tradeoff_view.view && geox_tradeoff_view.view[0] == 'cpic') ? "
    )
    self.assertEqual(
        bubbles['transform'],
        [
            {'calculate': f'{pick}datum.cpic : datum.mde', 'as': 'y'},
            {
                'calculate': f'{pick}datum.label_cpic : datum.label_mde',
                'as': 'label',
            },
            {
                'calculate': f'{pick}datum.below_cpic : datum.below_mde',
                'as': 'below',
            },
            {
                'calculate': f'{pick}datum.label_y_cpic : datum.label_y_mde',
                'as': 'label_y',
            },
            {
                'calculate': f'{pick}datum.align_cpic : datum.align_mde',
                'as': 'align',
            },
            {'filter': 'isValid(datum.y) && isFinite(+datum.y)'},
            {'calculate': f'{_SELECTED} ? 1 : 0', 'as': 'on_top'},
        ],
    )
    y = bubbles['encoding']['y']
    self.assertEqual(y['axis']['format'], '~%')
    self.assertEqual(
        y['axis']['labelExpr'],
        f'{pick}"$" + format(datum.value, \',.2f\') : datum.label',
    )
    cpic_domain, mde_domain = _domains(y['scale']['domain']['expr'])
    self.assertSequenceAlmostEqual(cpic_domain, [0.95, 1.55])
    self.assertSequenceAlmostEqual(mde_domain, [0.019, 0.031])
    (axis_title,) = [
        layer
        for layer in self.plot['layer']
        if layer['encoding'].get('text', {}).get('field') == 'title'
    ]
    self.assertEqual(axis_title['transform'], [{'filter': selected}])
    self.assertEqual(
        [row['title'] for row in _rows(self.spec, 'title')],
        list(report_text.TRADEOFF_AXIS_TITLES),
    )

  def test_ideal_zone_label_corner_boxes_match_the_zone(self):
    # A bubble low in the left strip leaves the top-left corner free.
    spec = _tradeoff_spec(
        [_candidate(1, 10_000.0, 0.020), _candidate(2, 12_000.0, 0.030)],
        selected_design_id='cand1',
        target_mde=0.04,
    )
    zone_label = _layer(_plot(spec), 'text')['mark']
    self.assertEqual(
        (zone_label['align'], zone_label['baseline']), ('left', 'top')
    )
    # Bubbles on the top-left and bottom-right corners of the iCPA zone, whose
    # bottom is the goal and not the axis, leave the bottom-left corner.
    spec = _tradeoff_spec(
        [
            _candidate(1, 10_000.0, 0.020, max_cpic=2.0),
            _candidate(2, 12_000.0, 0.030, max_cpic=1.25),
            _candidate(3, 11_000.0, 0.025, max_cpic=1.0),
        ],
        selected_design_id='cand1',
        target_cpic=1.2,
    )
    zone_label = _layer(_plot(spec), 'text')['mark']
    self.assertEqual(
        (zone_label['align'], zone_label['baseline']), ('left', 'bottom')
    )

  def test_ideal_zones_follow_the_view(self):
    mde_zone, cpic_zone = _rows(self.spec, 'y_end')
    for zone in (mde_zone, cpic_zone):
      self.assertEqual((zone['spend'], zone['spend_end']), (7_600.0, 12_400.0))
    self.assertEqual((mde_zone['view'], cpic_zone['view']), ('mde', 'cpic'))
    self.assertAlmostEqual(mde_zone['y'], 0.019)
    self.assertEqual(mde_zone['y_end'], 0.025)
    self.assertEqual(cpic_zone['y'], 1.2)
    self.assertAlmostEqual(cpic_zone['y_end'], 1.55)
    self.assertEqual(
        _layer(self.plot, 'rect')['transform'],
        [{'filter': {'param': 'geox_tradeoff_view', 'empty': False}}],
    )
    zone_label = _layer(self.plot, 'text')
    self.assertEqual(zone_label['mark']['text'], report_text.IDEAL_ZONE_LABEL)
    self.assertEqual(zone_label['encoding']['x']['field'], 'label_x')
    self.assertEqual(zone_label['encoding']['y']['field'], 'label_y')

  def test_ideal_zone_label_avoids_top_left_bubble(self):
    spec = _tradeoff_spec(
        [
            _candidate(1, 152_700.0, 0.0440),
            _candidate(2, 151_700.0, 0.0448),
            _candidate(3, 158_800.0, 0.0448),
        ],
        selected_design_id='cand1',
        target_mde=0.08,
    )
    zone_label = _layer(_plot(spec), 'text')
    self.assertEqual(zone_label['mark']['align'], 'right')
    self.assertEqual(zone_label['mark']['baseline'], 'bottom')

  def test_ideal_zone_label_falls_back_to_top_left_when_all_corners_busy(self):
    spec = _tradeoff_spec(
        [
            _candidate(1, 10_000.0, 0.020),
            _candidate(2, 10_000.0, 0.025),
            _candidate(3, 15_000.0, 0.020),
            _candidate(4, 15_000.0, 0.025),
        ],
        selected_design_id='cand1',
        target_mde=0.04,
    )
    zone_label = _layer(_plot(spec), 'text')
    self.assertEqual(zone_label['mark']['align'], 'left')
    self.assertEqual(zone_label['mark']['baseline'], 'top')

  @parameterized.named_parameters(
      ('without_a_goal', None),
      ('below_every_mde', 0.001),
  )
  def test_no_zone_without_a_reachable_goal(self, target_mde):
    spec = _tradeoff_spec(self.metrics, target_mde=target_mde)
    self.assertNotIn(
        'rect', [layer['mark']['type'] for layer in _plot(spec)['layer']]
    )

  def test_zone_fills_the_axis_under_a_loose_goal(self):
    spec = _tradeoff_spec(self.metrics, target_mde=0.5)
    (zone,) = _rows(spec, 'y_end')
    domains = _domains(
        _layer(_plot(spec), 'circle')['encoding']['y']['scale']['domain'][
            'expr'
        ]
    )
    self.assertEqual([zone['y'], zone['y_end']], domains[-1])

  @parameterized.named_parameters(
      ('unknown_icpa', math.nan), ('infinite_icpa', math.inf)
  )
  def test_icpa_view_leaves_out_unknown_icpas(self, max_cpic):
    # First candidate has the bad iCPA so bare min/max would yield NaN.
    spec = _tradeoff_spec([
        _candidate(1, 8_000.0, 0.02, max_cpic=max_cpic),
        *self.metrics[1:],
    ])
    domain = _layer(_plot(spec), 'circle')['encoding']['y']['scale']['domain']
    cpic_domain, _ = _domains(domain['expr'])
    self.assertSequenceAlmostEqual(cpic_domain, [0.95, 1.55])

  def test_no_icpa_view_without_a_finite_icpa(self):
    metrics = [
        _candidate(1, 8_000.0, 0.02, max_cpic=math.nan),
        _candidate(2, 9_000.0, 0.03, max_cpic=math.inf),
    ]
    spec = _tradeoff_spec(metrics, target_mde=0.025, target_cpic=1.2)
    self.assertNotIn('vconcat', spec)
    self.assertNotIn('geox_tradeoff_view', _params(spec))
    bubbles = _layer(spec, 'circle')
    self.assertEqual(
        bubbles['transform'][0], {'calculate': 'datum.mde', 'as': 'y'}
    )
    self.assertEqual(
        bubbles['encoding']['y']['axis']['labelExpr'], 'datum.label'
    )
    self.assertEqual([zone['view'] for zone in _rows(spec, 'y_end')], ['mde'])
    self.assertNotIn('transform', _layer(spec, 'rect'))

  @parameterized.named_parameters(
      (
          'both_views_with_zones',
          dict(target_mde=0.025, target_cpic=1.2),
          design_charts.TradeoffParts(
              cpic_view=True,
              mde_zone=True,
              cpic_zone=True,
              cpic_partial=False,
          ),
      ),
      (
          'mde_zone_only',
          dict(target_mde=0.025),
          design_charts.TradeoffParts(
              cpic_view=True,
              mde_zone=True,
              cpic_zone=False,
              cpic_partial=False,
          ),
      ),
      (
          # Below every MDE and above every max detectable iCPA.
          'goals_off_the_axes',
          dict(target_mde=0.001, target_cpic=2.0),
          design_charts.TradeoffParts(
              cpic_view=True,
              mde_zone=False,
              cpic_zone=False,
              cpic_partial=False,
          ),
      ),
      (
          # The iCPA view leaves out the candidate without a finite iCPA.
          'some_without_an_icpa',
          dict(target_cpic=1.2),
          design_charts.TradeoffParts(
              cpic_view=True,
              mde_zone=False,
              cpic_zone=True,
              cpic_partial=True,
          ),
          (
              _candidate(1, 8_000.0, 0.02, max_cpic=1.5),
              _candidate(2, 9_000.0, 0.03, max_cpic=math.nan),
          ),
      ),
      (
          # As drawn by test_no_icpa_view_without_a_finite_icpa.
          'no_finite_icpa',
          dict(target_mde=0.025, target_cpic=1.2),
          design_charts.TradeoffParts(
              cpic_view=False,
              mde_zone=True,
              cpic_zone=False,
              cpic_partial=False,
          ),
          (
              _candidate(1, 8_000.0, 0.02, max_cpic=math.nan),
              _candidate(2, 9_000.0, 0.03, max_cpic=math.inf),
          ),
      ),
      (
          # As drawn (nothing) by test_without_candidates_to_plot.
          'nothing_to_plot',
          dict(target_mde=0.05),
          design_charts.TradeoffParts(
              cpic_view=False,
              mde_zone=False,
              cpic_zone=False,
              cpic_partial=False,
          ),
          (_candidate(1, math.inf, 0.02),),
      ),
  )
  def test_tradeoff_parts(self, kwargs, expected, metrics=None):
    self.assertEqual(
        design_charts.tradeoff_parts(
            self.metrics if metrics is None else metrics, **kwargs
        ),
        expected,
    )

  def test_single_candidate_domain_and_default_currency(self):
    spec = _tradeoff_spec(
        [_candidate(1, 8_000.0, 0.02)],
        selected_design_id='cand1',
        currency_symbol=None,
        framing=charts.Framing('Tradeoffs'),
    )
    self.assertEqual(spec['title']['text'], 'Tradeoffs')
    bubbles = _layer(_plot(spec), 'circle')['encoding']
    self.assertSequenceAlmostEqual(
        bubbles['x']['scale']['domain'], [7_200.0, 8_800.0]
    )
    self.assertEqual(bubbles['x']['axis']['labelExpr'], '"" + datum.label')
    _, mde_domain = _domains(bubbles['y']['scale']['domain']['expr'])
    self.assertSequenceAlmostEqual(mde_domain, [0.018, 0.022])

  def test_constant_size_with_only_zero_shares(self):
    spec = _tradeoff_spec([
        _candidate(rank, 8_000.0 + 1_000.0 * rank, 0.02, share=0.0)
        for rank in (1, 2, 3)
    ])
    self.assertEqual(
        _layer(_plot(spec), 'circle')['encoding']['size'], {'value': 200}
    )

  @parameterized.named_parameters(
      ('a_missing_share', None),
      ('an_unknown_share', math.nan),
  )
  def test_missing_share_keeps_the_default_size(self, share):
    spec = _tradeoff_spec([
        _candidate(rank, 8_000.0 + 1_000.0 * rank, 0.02, share=value)
        for rank, value in enumerate((0.3, 0.25, share), 1)
    ])
    size = _layer(_plot(spec), 'circle')['encoding']['size']
    # The other candidates are still sized by their treatment share.
    self.assertEqual(size['value'], 200)
    self.assertEqual(size['condition']['field'], 'share')
    self.assertEqual(size['condition']['scale']['domain'], [0.0, 0.3])

  def test_skips_candidates_without_spend_or_mde(self):
    spec = _tradeoff_spec([
        *self.metrics,
        _candidate(5, math.nan, 0.02),
        _candidate(6, 9_000.0, math.nan),
    ])
    self.assertEqual(
        [row['design_id'] for row in _rows(spec, 'label_mde')],
        ['cand1', 'cand2', 'cand3', 'cand4'],
    )

  def test_without_candidates_to_plot(self):
    self.assertIsNone(
        design_charts.tradeoff_chart(
            [_candidate(1, math.inf, 0.02)],
            spend_label='Campaign spend',
            selected_design_id='cand1',
        )
    )


class LargestGeosChartTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Geos 2 and 3 share a display name; rows are intentionally unsorted so the
    # y sort is exercised (test_ties_sort_by_location covers equal shares).
    cls.names = {'1': 'Alpha', '2': 'Beta', '3': 'Beta'}
    cls.geos = {
        'cand1': pd.DataFrame({
            'location': ['3', '2', '1'],
            'group': ['Excluded', 'Treatment', 'Control'],
            'conversion_share': [0.125, 0.5, 0.25],
            'spend_share': [0.5, 0.25, 0.25],
            'spend_ratio': [4.0, 0.5, 1.0],
            'spend_gap': [True, True, False],
        }),
        'cand2': pd.DataFrame({
            'location': ['2', '1'],
            'group': ['Control', 'Treatment'],
            'conversion_share': [0.5, 0.25],
            'spend_share': [0.5, 0.25],
            'spend_ratio': [1.0, 1.0],
            'spend_gap': [False, False],
        }),
    }

  def _spec(
      self, geos: Mapping[str, pd.DataFrame], has_spend: bool = True
  ) -> dict[str, Any]:
    return _finite_spec(
        design_charts.largest_geos_chart(
            geos,
            self.names,
            treatment_labels=[['Treatment'], ['Treatment']],
            selected_design_id='cand2',
            has_spend=has_spend,
        )
    )

  def test_bars_by_share_coloured_by_group(self):
    spec = self._spec(self.geos)
    bars = _layer(spec, 'bar')
    self.assertEqual(bars['transform'], [{'filter': _SELECTED}])
    self.assertEqual(
        bars['encoding']['y']['sort'], ['Beta (2)', 'Alpha', 'Beta (3)']
    )
    self.assertIsNone(bars['encoding']['color']['legend'])
    self.assertEqual(
        bars['encoding']['color']['scale'],
        {
            'domain': ['Treatment', 'Control', 'Excluded'],
            'range': [charts.BLUE, charts.CONTROL_COLOR, charts.EXCLUDED_COLOR],
        },
    )
    self.assertEqual(bars['encoding']['x']['scale'], {'domain': [0.0, 0.65]})
    # Tick-aware precision, so 0.5% steps don't repeat labels.
    self.assertEqual(bars['encoding']['x']['axis'], {'format': '~%'})
    self.assertEqual(spec['height'], 3 * 18)
    self.assertEqual(_params(spec)[charts.DESIGN_SELECTION]['value'], 'cand2')

  def test_ties_sort_by_location(self):
    # Equal shares in reverse location order: the location breaks the tie.
    geos = {
        'cand1': pd.DataFrame({
            'location': ['5', '4'],
            'group': ['Control', 'Control'],
            'conversion_share': [0.2, 0.2],
            'spend_share': [0.2, 0.2],
            'spend_ratio': [1.0, 1.0],
            'spend_gap': [False, False],
        }),
    }
    spec = _finite_spec(
        design_charts.largest_geos_chart(
            geos,
            {'4': 'Delta', '5': 'Echo'},
            treatment_labels=[['Treatment']],
            selected_design_id='cand1',
        )
    )
    self.assertEqual(
        _layer(spec, 'bar')['encoding']['y']['sort'], ['Delta', 'Echo']
    )

  def test_labels_mark_spend_gaps(self):
    rows = [
        row for row in _rows(self._spec(self.geos), 'label')
        if row['design_id'] == 'cand1'
    ]
    self.assertEqual(
        [(row['geo_name'], row['label'], row['label_x']) for row in rows],
        [
            ('Beta (3)', '12.5% ⚠', 0.5),
            ('Beta (2)', '50.0% ⚠', 0.5),
            ('Alpha', '25.0%', 0.25),
        ],
    )

  def test_diamonds_mark_spend_shares(self):
    spec = self._spec(self.geos)
    self.assertEqual(
        _layer(spec, 'point')['encoding']['x']['field'], 'spend_share'
    )
    self.assertIn('Share of spend', _tooltip_titles(_layer(spec, 'bar')))

  @parameterized.named_parameters(
      ('no_spend_data', True),
      # No ⚠ and no room for a ◆, though the frames have spend shares.
      ('spend_hidden', False),
  )
  def test_without_spend_marks(self, clear_spend):
    if clear_spend:
      geos = {
          design_id: rows.assign(
              spend_share=math.nan, spend_ratio=math.nan, spend_gap=False
          )
          for design_id, rows in self.geos.items()
      }
    else:
      geos = self.geos
    spec = self._spec(geos, has_spend=False)
    self.assertEqual(
        [layer['mark']['type'] for layer in spec['layer']], ['bar', 'text']
    )
    self.assertNotIn('Share of spend', _tooltip_titles(_layer(spec, 'bar')))
    self.assertEqual(
        [(row['label'], row['label_x']) for row in _rows(spec, 'label')],
        [
            ('12.5%', 0.125),
            ('50.0%', 0.5),
            ('25.0%', 0.25),
            ('50.0%', 0.5),
            ('25.0%', 0.25),
        ],
    )

  def test_colours_follow_each_candidates_cells(self):
    geos = {
        'cand1': self.geos['cand1'],
        'cand2': self.geos['cand2'].assign(
            group=['Control', 'Treatment 1 · ads paused']
        ),
    }
    spec = _finite_spec(
        design_charts.largest_geos_chart(
            geos,
            self.names,
            treatment_labels=[
                ['Treatment'],
                ['Treatment 1 · ads paused', 'Treatment 2 · spend increased'],
            ],
            selected_design_id='cand2',
        )
    )
    scale = _layer(spec, 'bar')['encoding']['color']['scale']
    # Like the assignment map, the first cell of each candidate is blue.
    self.assertEqual(
        dict(zip(scale['domain'], scale['range'])),
        {
            'Treatment': charts.treatment_color(0),
            'Treatment 1 · ads paused': charts.treatment_color(0),
            'Treatment 2 · spend increased': charts.treatment_color(1),
            'Control': charts.CONTROL_COLOR,
            'Excluded': charts.EXCLUDED_COLOR,
        },
    )


def _with_series(
    design_set: api.DesignSet, drift: float = 0.0
) -> dict[str, api.Design]:
  """Each candidate of `design_set` with counterfactual series."""
  return {
      design_id: report_test_utils.with_counterfactuals(design, drift)
      for design_id, design in design_set.designs.items()
  }


class PretestChartsTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    sets = {
        cells: report_test_utils.make_design_set(n_candidates=2, cells=cells)
        for cells in (1, 2)
    }
    cls.designs = {
        (1, 10.0): _with_series(sets[1], drift=10.0),
        (1, -10.0): _with_series(sets[1], drift=-10.0),
        (2, 10.0): _with_series(sets[2], drift=10.0),
    }

  def _aa_drifts(
      self, cells: int, drift: float
  ) -> dict[str, Sequence[report_data.AaDrift]]:
    return {
        design_id: report_data.aa_drift(design)
        for design_id, design in self.designs[(cells, drift)].items()
    }

  @parameterized.named_parameters(('single_cell', 1), ('multi_cell', 2))
  def test_pretest_fit_chart(self, cells):
    fits = {
        design_id: report_data.pretest_fit(design)
        for design_id, design in self.designs[(cells, 10.0)].items()
    }
    multi_cell = cells > 1
    spec = _finite_spec(
        design_charts.pretest_fit_chart(
            fits, selected_design_id=next(iter(fits)), multi_cell=multi_cell
        )
    )

    self.assertEqual((spec['width'], spec['height']), (400, 200))
    self.assertEqual(spec['transform'], [{'filter': _SELECTED}])
    self.assertEqual(spec['mark']['point'], 'transparent')
    self.assertEqual(spec['encoding']['x'], _DATE_X)
    self.assertEqual(spec['encoding']['y']['scale'], {'zero': False})
    self.assertEqual(
        spec['encoding']['color']['legend'], {'symbolType': 'stroke'}
    )
    self.assertEqual(
        spec['encoding']['color']['scale'],
        {
            'domain': ['Observed', 'Counterfactual'],
            'range': [charts.OBSERVED_COLOR, charts.GREEN],
        },
    )
    self.assertEqual('strokeDash' in spec['encoding'], multi_cell)
    if multi_cell:
      self.assertEqual(
          spec['encoding']['strokeDash'],
          {
              'field': 'cell',
              'legend': None,
              'scale': {
                  'domain': ['Treatment 1', 'Treatment 2'],
                  'range': [[1, 0], [5, 3]],
              },
              'type': 'nominal',
          },
      )
      self.assertEqual(
          spec['encoding']['detail'], {'field': 'cell', 'type': 'nominal'}
      )
    self.assertEqual('Cell' in _tooltip_titles(spec), multi_cell)
    self.assertCountEqual(
        {row['design_id'] for row in _rows(spec, 'series')}, fits
    )

  def test_weekly_pretest_fit_ticks_on_week_starts(self):
    fits = {
        design_id: report_data.pretest_fit(design)
        for design_id, design in self.designs[(1, 10.0)].items()
    }
    spec = _finite_spec(
        design_charts.pretest_fit_chart(
            fits, selected_design_id=next(iter(fits)), is_weekly=True
        )
    )
    axis = spec['encoding']['x']['axis']
    first = min(next(iter(fits.values()))['date'])
    self.assertNotIn('tickMinStep', axis)
    self.assertEqual(
        axis['values'][0],
        {'year': first.year, 'month': first.month, 'date': first.day},
    )

  def test_pretest_fit_chart_stroke_dash_keeps_only_first_cell_solid(self):
    # Mix a single-cell candidate with a 3-cell candidate whose cells aren't in
    # alphabetical or cell order: only 'Treatment' and 'Treatment 1' stay solid.
    date = pd.Timestamp('2020-01-01')
    fits = {
        'cand1': pd.DataFrame({
            'cell': ['Treatment', 'Treatment'],
            'date': [date, date],
            'series': ['Observed', 'Counterfactual'],
            'conversions': [100.0, 99.0],
        }),
        'cand2': pd.DataFrame({
            'cell': ['Treatment 2', 'Treatment 1', 'Treatment 3'],
            'date': [date, date, date],
            'series': ['Observed', 'Observed', 'Observed'],
            'conversions': [50.0, 80.0, 60.0],
        }),
    }
    spec = _finite_spec(
        design_charts.pretest_fit_chart(
            fits, selected_design_id='cand2', multi_cell=True
        )
    )
    self.assertEqual(
        spec['encoding']['strokeDash']['scale'],
        {
            'domain': [
                'Treatment',
                'Treatment 2',
                'Treatment 1',
                'Treatment 3',
            ],
            'range': [[1, 0], [5, 3], [1, 0], [5, 3]],
        },
    )

  @parameterized.named_parameters(
      ('rising', 1, 10.0, ['+300 (67% of MDE)', '+300 (50% of MDE)']),
      ('falling', 1, -10.0, ['−300 (−67% of MDE)', '−300 (−50% of MDE)']),
      (
          'multi_cell',
          2,
          10.0,
          [
              'Treatment 1: +300 (67% of MDE)',
              'Treatment 2: +300 (61% of MDE)',
              'Treatment 1: +300 (50% of MDE)',
              'Treatment 2: +300 (45% of MDE)',
          ],
      ),
  )
  def test_aa_drift_end_labels(self, cells, drift, expected):
    drifts = self._aa_drifts(cells, drift)
    spec = _finite_spec(
        design_charts.aa_drift_chart(
            drifts, selected_design_id=next(iter(drifts)), multi_cell=cells > 1
        )
    )
    labelled = [row for row in _rows(spec, 'label') if row['label']]
    self.assertEqual([row['label'] for row in labelled], expected)
    self.assertEqual(
        {row['date'] for row in labelled}, {'2020-03-30T00:00:00'}
    )
    (drift_line,) = [
        layer
        for layer in spec['layer']
        if layer['mark']['type'] == 'line'
        and layer['encoding']['y']['field'] == 'drift'
    ]
    self.assertEqual('Cell' in _tooltip_titles(drift_line), cells > 1)
    # Multi-cell lines and bands must stay split by cell.
    detail = {'field': 'cell', 'type': 'nominal'}
    self.assertEqual(drift_line['encoding']['detail'], detail)
    self.assertEqual(_layer(spec, 'area')['encoding']['detail'], detail)

  def test_aa_drift_chart(self):
    drifts = self._aa_drifts(1, 10.0)
    spec = _finite_spec(
        design_charts.aa_drift_chart(
            drifts, selected_design_id=next(iter(drifts))
        )
    )

    self.assertEqual((spec['width'], spec['height']), (400, 200))
    band = _layer(spec, 'area')
    self.assertEqual(
        band['transform'],
        [
            {'filter': _SELECTED},
            {
                'calculate': (
                    'isValid(datum.mde_effect) ? -datum.mde_effect : null'
                ),
                'as': 'lower',
            },
        ],
    )
    self.assertEqual(
        (band['encoding']['y']['field'], band['encoding']['y2']['field']),
        ('lower', 'mde_effect'),
    )
    self.assertEqual(_layer(spec, 'rule')['encoding']['y']['field'], 'zero')
    lines = {
        layer['encoding']['y']['field']: layer['mark']
        for layer in spec['layer']
        if layer['mark']['type'] == 'line'
    }
    self.assertEqual(lines['drift']['color'], charts.PURPLE)
    self.assertEqual(lines['drift']['point'], 'transparent')
    self.assertEqual(_layer(spec, 'area')['encoding']['x'], _DATE_X)
    for edge in ('mde_effect', 'lower'):
      self.assertEqual(lines[edge]['strokeDash'], [5, 4])
    self.assertEqual(
        [
            layer['transform'][-1]['filter']
            for layer in spec['layer']
            if layer['mark']['type'] == 'text'
        ],
        [
            "datum.label != '' && datum.drift >= 0",
            "datum.label != '' && datum.drift < 0",
        ],
    )
    rows = _rows(spec, 'drift_text')
    self.assertEqual(rows[-1]['drift_text'], '+300')
    self.assertEqual(rows[-1]['mde_effect_text'], '600')

  def test_aa_drift_colours_and_stacks_cells(self):
    drifts = self._aa_drifts(2, 10.0)
    spec = _finite_spec(
        design_charts.aa_drift_chart(
            drifts, selected_design_id=next(iter(drifts)), multi_cell=True
        )
    )
    (drift_line,) = [
        layer
        for layer in spec['layer']
        if layer['mark']['type'] == 'line'
        and layer['encoding']['y']['field'] == 'drift'
    ]
    # Each candidate's first cell is blue, like the assignment map.
    colors = {
        'domain': ['Treatment 1', 'Treatment 2'],
        'range': [charts.treatment_color(0), charts.treatment_color(1)],
    }
    self.assertEqual(drift_line['encoding']['color']['scale'], colors)
    self.assertEqual(
        _layer(spec, 'area')['encoding']['color']['scale'], colors
    )
    # Both cells end at +300, so their labels sit one row apart, each in its
    # cell's colour.
    rising = [
        layer['mark']
        for layer in spec['layer']
        if layer['mark']['type'] == 'text'
        and layer['mark']['baseline'] == 'bottom'
    ]
    self.assertEqual(
        [(mark['dy'], mark['color']) for mark in rising],
        [(-6, colors['range'][0]), (-20, colors['range'][1])],
    )
    # The dashed band edges use the same cell colours.
    edges = [
        layer
        for layer in spec['layer']
        if layer['mark']['type'] == 'line'
        and layer['encoding']['y']['field'] in ('mde_effect', 'lower')
    ]
    self.assertLen(edges, 2)
    for edge in edges:
      self.assertEqual(edge['encoding']['color']['scale'], colors)

  def test_aa_drift_labels_keep_rows_per_candidate_in_mixed_sets(self):
    drifts = {
        **{f'single-{k}': v for k, v in self._aa_drifts(1, 10.0).items()},
        **{f'multi-{k}': v for k, v in self._aa_drifts(2, 10.0).items()},
    }
    spec = _finite_spec(
        design_charts.aa_drift_chart(
            drifts, selected_design_id=next(iter(drifts)), multi_cell=True
        )
    )
    rising = {
        layer['transform'][-1]['filter'].rsplit('=== ', 1)[1]: layer['mark']
        for layer in spec['layer']
        if layer['mark']['type'] == 'text'
        and layer['mark']['baseline'] == 'bottom'
    }
    # The lone single-cell label wraps onto two lines and shifts up one row so
    # line 2 clears its curve; paired cells keep single-line labels.
    self.assertEqual(
        {cell: mark['dy'] for cell, mark in rising.items()},
        {'"Treatment"': -20, '"Treatment 1"': -6, '"Treatment 2"': -20},
    )

  def test_aa_drift_opposite_sign_cells_both_use_row_zero(self):
    drifts = self._aa_drifts(2, 10.0)
    cand = next(iter(drifts))
    cells = drifts[cand]
    flipped_t1 = dataclasses.replace(
        cells[0],
        frame=cells[0].frame.assign(drift=-cells[0].frame['drift']),
    )
    spec = _finite_spec(
        design_charts.aa_drift_chart(
            {cand: [flipped_t1, cells[1]]},
            selected_design_id=cand,
            multi_cell=True,
        )
    )
    dys = [
        layer['mark']['dy']
        for layer in spec['layer']
        if layer['mark']['type'] == 'text'
    ]
    self.assertEqual(dys, [-20, 6, -20, 6])
    self.assertEqual(
        [
            r['display_label']
            for r in _rows(spec, 'display_label')
            if r['label']
        ],
        ['Treatment 1:\n−300 (−67% of MDE)', 'Treatment 2:\n+300 (61% of MDE)'],
    )

  def test_aa_drift_spaced_same_side_cells_stay_single_line(self):
    drifts = self._aa_drifts(2, 10.0)
    cand = next(iter(drifts))
    cells = drifts[cand]
    # Both end positive with separation > 0.15 * span so both use row 0, yet
    # neither wraps onto two lines because two cells share the positive side.
    spaced_t2 = dataclasses.replace(
        cells[1],
        frame=cells[1].frame.assign(drift=cells[1].frame['drift'] * 1.5),
    )
    spec = _finite_spec(
        design_charts.aa_drift_chart(
            {cand: [cells[0], spaced_t2]},
            selected_design_id=cand,
            multi_cell=True,
        )
    )
    self.assertEqual(
        [
            (r['display_label'], r['label_wrapped'])
            for r in _rows(spec, 'display_label')
            if r['label']
        ],
        [
            ('Treatment 1: +300 (67% of MDE)', False),
            ('Treatment 2: +450 (91% of MDE)', False),
        ],
    )

  def test_aa_drift_lower_close_end_takes_the_inner_row(self):
    drifts = self._aa_drifts(2, 10.0)
    cand = next(iter(drifts))
    cells = drifts[cand]
    # Treatment 1 ends above Treatment 2, within 0.15 * span, so Treatment 2
    # takes row 0 and Treatment 1 stacks above it.
    higher_t1 = dataclasses.replace(
        cells[0],
        frame=cells[0].frame.assign(drift=cells[0].frame['drift'] * 1.1),
    )
    spec = _finite_spec(
        design_charts.aa_drift_chart(
            {cand: [higher_t1, cells[1]]},
            selected_design_id=cand,
            multi_cell=True,
        )
    )
    self.assertEqual(
        [
            (r['cell'], r['label_row'])
            for r in _rows(spec, 'display_label')
            if r['label']
        ],
        [('Treatment 1', 1), ('Treatment 2', 0)],
    )

  def test_aa_drift_rows_skip_cells_without_drift(self):
    drifts = self._aa_drifts(2, 10.0)
    cand = next(iter(drifts))
    cells = drifts[cand]
    empty_t1 = dataclasses.replace(
        cells[0], frame=cells[0].frame.assign(drift=math.nan)
    )
    spaced_t3 = dataclasses.replace(
        cells[1],
        cell='Treatment 3',
        frame=cells[1].frame.assign(drift=cells[1].frame['drift'] * 1.5),
    )
    chart = design_charts.aa_drift_chart(
        {cand: [empty_t1, cells[1], spaced_t3]},
        selected_design_id=cand,
        multi_cell=True,
    )
    # NaN drift can't make the span NaN, so the spaced ends share row 0.
    rows = _rows(json.loads(charts.to_json(chart)), 'display_label')
    self.assertEqual(
        [(r['cell'], r['label_row']) for r in rows if r['label']][1:],
        [('Treatment 2', 0), ('Treatment 3', 0)],
    )

  def test_aa_drift_chart_without_an_mde(self):
    drifts = {
        design_id: [
            dataclasses.replace(
                cell, frame=cell.frame.assign(mde_effect=math.nan)
            )
            for cell in cells
        ]
        for design_id, cells in self._aa_drifts(1, 10.0).items()
    }
    # Fails on NaN tokens, so the missing MDE serializes as null.
    spec = _finite_spec(
        design_charts.aa_drift_chart(
            drifts, selected_design_id=next(iter(drifts))
        )
    )
    rows = _rows(spec, 'drift_text')
    self.assertEqual(rows[-1]['mde_effect_text'], 'n/a')
    # The end label leaves out the share of the MDE.
    self.assertEqual(
        [row['label'] for row in _rows(spec, 'label') if row['label']],
        ['+300', '+300'],
    )

  def test_aa_drift_chart_needs_a_cell(self):
    with self.assertRaisesRegex(ValueError, 'at least one cell'):
      design_charts.aa_drift_chart({'cand1': []}, selected_design_id='cand1')

  def test_weekly_aa_drift_ticks_on_week_starts(self):
    drifts = self._aa_drifts(1, 10.0)
    spec = _finite_spec(
        design_charts.aa_drift_chart(
            drifts, selected_design_id=next(iter(drifts)), is_weekly=True
        )
    )
    axis = _layer(spec, 'area')['encoding']['x']['axis']
    first = min(next(iter(drifts.values()))[0].frame['date'])
    self.assertNotIn('tickMinStep', axis)
    self.assertEqual(
        axis['values'][0],
        {'year': first.year, 'month': first.month, 'date': first.day},
    )


def _collect_calcs(node: Any) -> dict[str, set[str]]:
  """Collects `{field: {calculate_expr, ...}}` across a compiled spec."""
  calcs: dict[str, set[str]] = {}
  if isinstance(node, dict):
    if 'calculate' in node and 'as' in node:
      calcs.setdefault(node['as'], set()).add(node['calculate'])
    for value in node.values():
      for key, exprs in _collect_calcs(value).items():
        calcs.setdefault(key, set()).update(exprs)
  elif isinstance(node, list):
    for item in node:
      for key, exprs in _collect_calcs(item).items():
        calcs.setdefault(key, set()).update(exprs)
  return calcs


class PowerSimulatorChartTest(parameterized.TestCase):

  def _make_simulator(
      self,
      *,
      spend_mode: report_data.SimulatorSpendMode = 'currency',
      planning_cpic: float = 1.0,
      cpic_is_user_goal: bool = True,
      has_heavy_up: bool = False,
      has_go_dark: bool | None = None,
      shared_type: api.ExperimentType | None = api.ExperimentType.HOLDBACK,
      multi_cell: bool = False,
      treatment_conversions: float | None = 500_000.0,
      alpha_options: tuple[float, ...] = (0.05, 0.1, 0.2),
      initial_alpha: float = 0.1,
      initial_test_type: api.TestType = api.TestType.TWO_SIDED,
  ) -> report_data.PowerSimulator:
    bau = 40_000.0 if spend_mode == 'bau_pct' else None
    max_pct = 100.0 if shared_type == api.ExperimentType.GO_DARK else None
    cells = [
        report_data.SimulatorCell(
            design_id='d1',
            cell='cell_1',
            se_abs=3_500.0,
            treatment_conversions=treatment_conversions,
            bau_spend=bau,
            max_bau_pct=100.0 if multi_cell else max_pct,
        ),
        report_data.SimulatorCell(
            design_id='d2',
            cell='cell_1',
            se_abs=4_000.0,
            treatment_conversions=treatment_conversions,
            bau_spend=bau,
            max_bau_pct=100.0 if multi_cell else max_pct,
        ),
    ]
    cell_options: tuple[tuple[str, str], ...] = ()
    if multi_cell:
      cells.extend([
          report_data.SimulatorCell(
              design_id='d1',
              cell='cell_2',
              se_abs=3_800.0,
              treatment_conversions=treatment_conversions,
              bau_spend=bau,
              max_bau_pct=None,
          ),
          report_data.SimulatorCell(
              design_id='d2',
              cell='cell_2',
              se_abs=4_100.0,
              treatment_conversions=treatment_conversions,
              bau_spend=bau,
              max_bau_pct=None,
          ),
      ])
      cell_options = (
          ('cell_1', 'Treatment 1 · ads paused'),
          ('cell_2', 'Treatment 2 · spend increased'),
      )
    if spend_mode == 'bau_pct':
      spend_slider = report_data.SliderRange(
          minimum=5.0, maximum=300.0, step=1.0, initial=100.0
      )
    else:
      spend_slider = report_data.SliderRange(
          minimum=2_400.0, maximum=36_000.0, step=120.0, initial=12_000.0
      )
    cpic_slider = report_data.SliderRange(
        minimum=0.2 * planning_cpic,
        maximum=3.0 * planning_cpic,
        step=0.02 * planning_cpic,
        initial=planning_cpic,
    )
    return report_data.PowerSimulator(
        cells=tuple(cells),
        cell_options=cell_options,
        selected_design_id='d1',
        spend_mode=spend_mode,
        spend_slider=spend_slider,
        cpic_slider=cpic_slider,
        planning_cpic=planning_cpic,
        cpic_is_user_goal=cpic_is_user_goal,
        initial_test_type=initial_test_type,
        initial_alpha=initial_alpha,
        alpha_options=alpha_options,
        has_heavy_up=has_heavy_up,
        has_go_dark=(
            multi_cell or shared_type == api.ExperimentType.GO_DARK
            if has_go_dark is None
            else has_go_dark
        ),
        shared_experiment_type=shared_type,
        bell_x_domain=(-14_000.0, 35_000.0),
    )

  def test_bell_axis_grows_past_planned_range(self):
    spec = _finite_spec(
        design_charts.power_simulator_chart(
            self._make_simulator(), currency_symbol='$'
        )
    )

    bell = spec['vconcat'][1]['hconcat'][0]
    exp_line = bell['layer'][3]
    self.assertEqual(exp_line['encoding']['x']['field'], 'exp_x')
    # The expected bell widens the planned-spend range as the sliders move it.
    self.assertEqual(
        exp_line['encoding']['x']['scale'],
        {'domain': {'unionWith': [-14_000.0, 35_000.0]}, 'nice': False},
    )
    # Vega-Lite warns about conflicting domains if another layer sets one.
    self.assertEqual(
        [layer for layer in bell['layer'] if 'scale' in layer['encoding']['x']],
        [exp_line],
    )

  def test_icpa_curve_runs_past_slider_max(self):
    spec = _finite_spec(
        design_charts.power_simulator_chart(
            self._make_simulator(), currency_symbol='$'
        )
    )

    # The curve ends past the slider at 1.5x the max detectable iCPA.
    calcs = _collect_calcs(spec)
    self.assertEqual(
        calcs['c_hi'],
        {'isFinite(datum.max_icpa) ? max(3.0, 1.5 * datum.max_icpa) : 3.0'},
    )
    self.assertEqual(calcs['c'], {'0.2 + datum.t * (datum.c_hi - 0.2)'})
    # A set domain would stop the axis at the slider max again.
    icpa = spec['vconcat'][1]['hconcat'][1]
    self.assertFalse([
        layer
        for layer in icpa['layer']
        if 'domain' in layer['encoding'].get('x', {}).get('scale', {})
    ])

  def test_single_cell_holdback_spec_structure_and_params(self):
    sim = self._make_simulator(
        alpha_options=(0.025, 0.05, 0.1, 0.2),
        initial_alpha=0.025,
        initial_test_type=api.TestType.ONE_SIDED,
    )
    spec = _finite_spec(
        design_charts.power_simulator_chart(sim, currency_symbol='$')
    )

    params = _params(spec)
    self.assertCountEqual(
        params,
        ['sim_spend', 'sim_cpic', 'sim_sided', 'sim_alpha',
         charts.DESIGN_SELECTION],
    )
    self.assertEqual(params['sim_spend']['value'], 12_000.0)
    self.assertEqual(
        params['sim_spend']['bind'],
        {
            'input': 'range',
            'min': 2_400.0,
            'max': 36_000.0,
            'step': 120.0,
            'name': 'Campaign spend ($): ',
        },
    )
    self.assertEqual(params['sim_cpic']['value'], 1.0)
    self.assertEqual(params['sim_cpic']['bind']['name'], 'Target CpIC ($): ')
    self.assertEqual(params['sim_sided']['value'], 'ONE_SIDED')
    self.assertEqual(params['sim_alpha']['value'], 0.025)
    self.assertEqual(
        params['sim_alpha']['bind']['labels'],
        ['0.025 (97.5%)', '0.05 (95%)', '0.10 (90%)', '0.20 (80%)'],
    )
    self.assertEqual(params[charts.DESIGN_SELECTION]['value'], 'd1')
    self.assertEqual(
        spec['resolve']['scale'],
        {'x': 'independent', 'y': 'independent', 'color': 'independent'},
    )

    # Top-level vconcat: scorecard, hconcat(bell, icpa), takeaway.
    self.assertLen(spec['vconcat'], 3)
    scorecard, panels, takeaway = spec['vconcat']
    self.assertEqual(scorecard['width'], 940)
    self.assertEqual(scorecard['height'], 64)
    bell, icpa = panels['hconcat']
    self.assertEqual(panels['spacing'], 48)
    self.assertEqual(bell['width'], 440)
    self.assertEqual(bell['height'], 190)
    self.assertEqual(
        bell['title']['text'], 'Would the expected lift stand out from noise?'
    )
    self.assertTrue(all(layer['mark']['clip'] for layer in bell['layer']))

    self.assertEqual(icpa['width'], 400)
    self.assertEqual(icpa['height'], 190)
    self.assertEqual(
        icpa['title']['text'], 'How fast does the chance drop as CpIC rises?'
    )
    # Curve uses transparent points so hover tooltips work along the line.
    self.assertEqual(icpa['layer'][0]['mark']['point'], 'transparent')
    self.assertEqual(
        icpa['layer'][0]['encoding']['x']['title'], 'Target CpIC ($)'
    )
    self.assertEqual(
        icpa['layer'][0]['encoding']['y']['scale'], {'domain': [0, 1]}
    )
    self.assertEqual(icpa['layer'][3]['mark']['text'], 'Planning CpIC')
    self.assertEqual(takeaway['width'], 940)
    self.assertEqual(takeaway['height'], 59)

    calcs = _collect_calcs(spec)
    self.assertEqual(calcs['effective_spend'], {'sim_spend'})

    # Grids are built in the browser from the filtered cell rows.
    def sequence_args(expr: str) -> list[float]:
      match = re.fullmatch(r'sequence\(([^,]+), ([^,]+), ([^,]+)\)', expr)
      self.assertIsNotNone(match, expr)
      return [float(v) for v in match.groups()]

    (z_grid,) = calcs['z']
    self.assertSequenceAlmostEqual(sequence_args(z_grid), [-3.6, 3.63, 0.06])
    (t_grid,) = calcs['t']
    # 57 points from 0 to 1; c maps them from the slider minimum to c_hi.
    self.assertSequenceAlmostEqual(
        sequence_args(t_grid), [0.0, 1.0 + 1 / 112, 1 / 56]
    )
    self.assertIn({'flatten': ['t']}, icpa['layer'][0]['transform'])
    self.assertIn(
        {'flatten': ['z']},
        itertools.chain.from_iterable(
            layer.get('transform', []) for layer in bell['layer']
        ),
    )

    # The curve plots the chance at each grid iCPA, not at the slider's.
    self.assertEqual(
        calcs['curve_power'],
        {
            'cumulativeNormal('
            '(datum.spend / datum.c) / datum.se_abs - datum.z_crit, 0, 1)'
        },
    )
    self.assertEqual(icpa['layer'][0]['encoding']['y']['field'], 'curve_power')
    # 80% rule, then the planning-iCPA rule, both at the planning point.
    rule_80, rule_cpic = icpa['layer'][1], icpa['layer'][2]
    for layer in (rule_80, rule_cpic):
      self.assertEqual(layer['mark']['type'], 'rule')
      self.assertEqual(
          spec['datasets'][layer['data']['name']], [{'c': 1.0, 'power': 0.8}]
      )
    self.assertEqual(rule_80['encoding']['y']['field'], 'power')
    self.assertEqual(rule_cpic['encoding']['x']['field'], 'c')
    # The dot sits at the slider's iCPA and its chance, with both tooltips.
    dot = icpa['layer'][4]
    self.assertEqual(dot['mark']['type'], 'point')
    self.assertEqual(dot['encoding']['x']['field'], 'sim_cpic_value')
    self.assertEqual(dot['encoding']['y']['field'], 'power')
    self.assertLen(dot['encoding']['tooltip'], 2)
    self.assertEqual(calcs['sim_cpic_value'], {'sim_cpic'})

    # Bell y-scale adds headroom above the peak; x-labels keep away from each
    # other and flip inward near the panel edges.
    self.assertEqual(
        bell['layer'][0]['encoding']['y']['scale'], {'domain': [0, 0.52]}
    )
    self.assertEqual(
        icpa['layer'][0]['encoding']['x']['axis'],
        {'format': ',.2f', 'labelBound': True, 'labelFlush': True},
    )
    self.assertEqual(icpa['layer'][3]['encoding']['y']['field'], 'label_y')
    self.assertEqual(
        calcs['label_y'], {'datum.plan_power > 0.75 ? 0.06 : 0.95'}
    )
    self.assertIn('cumulativeNormal', next(iter(calcs['plan_power'])))
    # The flip points follow the x domain as the expected bell widens it.
    self.assertEqual(
        (calcs['x_lo'], calcs['x_hi']),
        (
            {'min(-14000.0, datum.mu - 3.6 * datum.se_abs)'},
            {'max(35000.0, datum.mu + 3.6 * datum.se_abs)'},
        ),
    )
    self.assertEqual(
        (calcs['left_flip'], calcs['right_flip']),
        (
            {'datum.x_lo + 0.15 * (datum.x_hi - datum.x_lo)'},
            {'datum.x_hi - 0.15 * (datum.x_hi - datum.x_lo)'},
        ),
    )
    crit_left = (
        'datum.crit_x > datum.right_flip || (datum.crit_x >= datum.left_flip'
        ' && datum.crit_x <= datum.mu)'
    )
    mu_left = (
        'datum.mu > datum.right_flip || (datum.mu >= datum.left_flip'
        ' && datum.mu < datum.crit_x)'
    )
    labels = [
        (
            layer['transform'][-1]['filter'],
            layer['mark']['align'],
            layer['mark']['dx'],
            layer['encoding']['text']['field'],
        )
        for layer in bell['layer']
        if layer['mark']['type'] == 'text'
    ]
    self.assertEqual(
        labels,
        [
            (f'!({crit_left})', 'left', 4, 'crit_x_label'),
            (crit_left, 'right', -4, 'crit_x_label'),
            (f'!({mu_left})', 'left', 4, 'mu_label'),
            (mu_left, 'right', -4, 'mu_label'),
        ],
    )
    self.assertIn(
        "abs(round(datum.ci90_lo)) === 0 ? '0'",
        next(iter(calcs['kpi_worst'])),
    )
    self.assertEqual(
        calcs['worst_icpa'],
        {'datum.ci90_lo >= 0.5 ? datum.spend / datum.ci90_lo : -1'},
    )
    self.assertEqual(
        calcs['kpi_lift'],
        {"(abs(round(datum.mu)) === 0 ? '0' : format(datum.mu, '+,.0f'))"},
    )
    (z_ci90,) = calcs['z_ci90']
    self.assertRegex(
        z_ci90, r"ONE_SIDED' \? 1\.28155156554\d* : 1\.64485362695"
    )
    (mde80,) = calcs['mde80']
    self.assertRegex(mde80, r'\+ 0\.84162123357\d*\) \* datum\.se_abs')
    kpi_power = next(iter(calcs['kpi_power']))
    self.assertIn('0.799999999', kpi_power)
    self.assertIn('min(datum.power, 0.7999)', kpi_power)
    self.assertIn('min(datum.power, 0.4999)', kpi_power)
    self.assertIn('0.799999999', next(iter(calcs['kpi_power_sub'])))
    self.assertIn('<0.01%', next(iter(calcs['kpi_lift_sub'])))
    (kpi_icpa,) = calcs['kpi_icpa']
    self.assertIn(',.3f', kpi_icpa)
    self.assertIn(',.4f', kpi_icpa)
    (spend80_sub,) = calcs['kpi_spend80_sub']
    # BAU share first, then the MDE at 80% power, else nothing.
    self.assertIn('isValid(datum.bau_spend)', spend80_sub)
    self.assertIn('" of treatment BAU"', spend80_sub)
    self.assertIn('"MDE "', spend80_sub)
    self.assertTrue(spend80_sub.endswith(": '')"))
    # Substituted ternary in line1b must be parenthesized so `+` cannot bind
    # tighter than `? :` in Vega expressions.
    line1b = next(iter(calcs['line1b']))
    self.assertStartsWith(
        line1b, '"the chance of a conclusive result is " + (('
    )
    self.assertIn(')) + "; an 80% chance needs "', line1b)
    (line2,) = calcs['line2']
    self.assertIn('your $1.00 plan', line2)
    # Guardrail cutoffs for planning iCPA 1.00 and starting spend 12,000, in
    # the order the takeaway checks them, each followed by its own message
    # before the next cutoff; the aligned message is the final fallback.
    branches = [
        ('sim_cpic < 0.4999999995 ?', 'Unrealistic CpIC'),
        ('sim_cpic < 0.94999999905 ?', ') is below your $1.00 plan'),
        ('sim_cpic > 2.000000002 ?', 'very conservative'),
        ('datum.effective_spend > 24000.000024 ?', 'can deliver this volume'),
        ('datum.effective_spend < 5999.999994 ?', 'reaches enough power'),
        ('sim_cpic > 1.05000000105', 'conservative assumption'),
    ]
    starts = []
    start = 0
    for cutoff, _ in branches:
      start = line2.index(cutoff, start)
      starts.append(start)
    starts.append(line2.index('aligns with your planning CpIC ($1.00)'))
    for (_, message), start, next_start in zip(branches, starts, starts[1:]):
      self.assertLess(line2.index(message, start), next_start, message)
    # Currency mode drops the `% of BAU` clause from the first line.
    (line1,) = calcs['line1']
    self.assertStartsWith(line1, '"\\u2192 With " + ("$" + format(datum.spend')
    self.assertIn('("campaign spend")', line1)
    self.assertNotIn('of BAU', line1)
    # Red below 0.5x the plan, orange for the other warnings, grey otherwise.
    (line2_color,) = calcs['line2_color']
    self.assertStartsWith(
        line2_color, f'sim_cpic < 0.4999999995 ? "{charts.RED}" : (('
    )
    self.assertIn(
        'sim_cpic < 0.94999999905 || sim_cpic > 2.000000002'
        ' || datum.effective_spend > 24000.000024'
        ' || datum.effective_spend < 5999.999994',
        line2_color,
    )
    self.assertTrue(
        line2_color.endswith(f'"{charts.ORANGE}" : "{charts.GREY_700}")')
    )
    self.assertEqual(
        takeaway['layer'][2]['encoding']['color'],
        {'field': 'line2_color', 'scale': None, 'type': 'nominal'},
    )

  def test_currency_mode_with_go_dark_cell_says_spend_changed(self):
    sim = self._make_simulator(shared_type=None, multi_cell=True)
    spec = _finite_spec(
        design_charts.power_simulator_chart(sim, currency_symbol='€')
    )
    self.assertEqual(
        _params(spec)['sim_spend']['bind']['name'], 'Spend changed (€): '
    )
    self.assertIn('changed spend', next(iter(_collect_calcs(spec)['line1'])))

  def test_currency_mode_without_go_dark_says_incremental_spend(self):
    # Multi-cell holdback + heavy-up: no cell pauses spend.
    sim = self._make_simulator(
        shared_type=None, multi_cell=True, has_go_dark=False
    )
    spec = _finite_spec(
        design_charts.power_simulator_chart(sim, currency_symbol='€')
    )
    self.assertEqual(
        _params(spec)['sim_spend']['bind']['name'], 'Incremental spend (€): '
    )
    self.assertIn(
        'incremental spend', next(iter(_collect_calcs(spec)['line1']))
    )

  def test_multicell_bau_pct_adds_cell_pills_and_caps_go_dark(self):
    sim = self._make_simulator(
        spend_mode='bau_pct',
        planning_cpic=6.5,
        cpic_is_user_goal=False,
        has_heavy_up=True,
        shared_type=None,
        multi_cell=True,
    )
    spec = _finite_spec(
        design_charts.power_simulator_chart(sim, currency_symbol='€')
    )

    params = _params(spec)
    self.assertIn('sim_cell', params)
    self.assertEqual(params['sim_cell']['value'], [{'cell': 'cell_1'}])
    self.assertEqual(
        params['sim_cell']['select'],
        {
            'type': 'point',
            'fields': ['cell'],
            'clear': False,
            'toggle': False,
            'on': (
                'click[event.item && event.item.datum && event.item.datum.cell]'
            ),
        },
    )
    self.assertEqual(
        params['sim_spend']['bind']['name'],
        'Spend changed (% of treatment-geo BAU): ',
    )
    # Pills sit above the scorecard, scoped by cand_id (omitting design_id so
    # pill clicks never trigger the report's candidate-selection handler).
    top_vconcat = spec['vconcat'][0]['vconcat']
    self.assertLen(top_vconcat, 2)
    pill_rows = _rows(spec, 'x0')
    d1_pills = [r for r in pill_rows if r['cand_id'] == 'd1']
    self.assertEqual(
        [r['label'] for r in d1_pills],
        ['Treatment 1 · ads paused', 'Treatment 2 · spend increased'],
    )
    self.assertTrue(all('design_id' not in r for r in pill_rows))

    # Non-user iCPA uses "Design iCPA" label and heavy-up diminishing returns.
    icpa = spec['vconcat'][1]['hconcat'][1]
    self.assertEqual(icpa['layer'][3]['mark']['text'], 'Design CpIC')

    calcs = _collect_calcs(spec)
    self.assertIn(
        'isValid(datum.max_bau_pct) ? min(sim_spend, datum.max_bau_pct)'
        ' : sim_spend',
        calcs['effective_spend'],
    )
    self.assertIn('changed spend', next(iter(calcs['line1'])))
    self.assertIn('% of BAU)', next(iter(calcs['line1'])))
    self.assertIn(
        "format(datum.effective_spend, '.1~f')", next(iter(calcs['line1']))
    )
    self.assertIn('diminishing returns', next(iter(calcs['line2'])))
    self.assertIn('the \\u20ac6.50 design CpIC', next(iter(calcs['line2'])))
    # Spend checks compare against the starting spend capped per cell, like
    # effective_spend, so a go-dark cell isn't stuck below 0.5x a heavy-up.
    capped_start = (
        '(isValid(datum.max_bau_pct) ? min(100.0, datum.max_bau_pct) : 100.0)'
    )
    for expr in (next(iter(calcs['line2'])), next(iter(calcs['line2_color']))):
      self.assertIn(
          f'datum.effective_spend > 2.000000002 * {capped_start}', expr
      )
      self.assertIn(
          f'datum.effective_spend < 0.4999999995 * {capped_start}', expr
      )

  def test_mixed_single_and_multicell_candidates_scope_pills_and_fallback(self):
    slider = report_data.SliderRange(
        minimum=2_400.0, maximum=36_000.0, step=120.0, initial=12_000.0
    )
    cpic_slider = report_data.SliderRange(
        minimum=0.2, maximum=3.0, step=0.02, initial=1.0
    )
    sim = report_data.PowerSimulator(
        cells=(
            report_data.SimulatorCell(
                design_id='d1',
                cell='cell_1',
                se_abs=3_500.0,
                treatment_conversions=500_000.0,
                bau_spend=None,
                max_bau_pct=None,
            ),
            report_data.SimulatorCell(
                design_id='d2',
                cell='cell_1',
                se_abs=3_800.0,
                treatment_conversions=500_000.0,
                bau_spend=None,
                max_bau_pct=None,
            ),
            report_data.SimulatorCell(
                design_id='d2',
                cell='cell_2',
                se_abs=4_000.0,
                treatment_conversions=500_000.0,
                bau_spend=None,
                max_bau_pct=None,
            ),
        ),
        cell_options=(
            ('cell_1', 'Treatment 1'),
            ('cell_2', 'Treatment 2 · spend increased'),
        ),
        selected_design_id='d1',
        spend_mode='currency',
        spend_slider=slider,
        cpic_slider=cpic_slider,
        planning_cpic=1.0,
        cpic_is_user_goal=True,
        initial_test_type=api.TestType.TWO_SIDED,
        initial_alpha=0.1,
        alpha_options=(0.05, 0.1, 0.2),
        has_heavy_up=True,
        has_go_dark=False,
        shared_experiment_type=None,
        bell_x_domain=(-14_000.0, 35_000.0),
    )
    spec = _finite_spec(
        design_charts.power_simulator_chart(sim, currency_symbol='{USD}')
    )
    # Only multi-cell candidate d2 renders pills; single-cell d1 has none and
    # rows carry default_cell/cand_cells so switching back from cell_2 falls
    # back cleanly to d1's cell_1.
    pill_rows = _rows(spec, 'x0')
    self.assertEqual({r['cand_id'] for r in pill_rows}, {'d2'})
    cell_rows = _rows(spec, 'trt_vol')
    d1_row = next(r for r in cell_rows if r['design_id'] == 'd1')
    self.assertEqual(d1_row['default_cell'], 'cell_1')
    self.assertEqual(d1_row['cand_cells'], ['cell_1'])
    # The bell and iCPA grids expand these same rows in the browser, so they
    # keep the fallback fields; no pre-expanded grid rows ship in the spec.
    self.assertFalse(
        any(
            rows and 'se_abs' in rows[0] and ('z' in rows[0] or 'c' in rows[0])
            for rows in spec['datasets'].values()
        )
    )
    calcs = _collect_calcs(spec)
    self.assertIn('{USD}1.00', next(iter(calcs['line2'])))

  def test_single_cell_candidates_on_different_cells_have_no_pills(self):
    cells = (
        report_data.SimulatorCell(
            design_id='d1',
            cell='cell_1',
            se_abs=3_500.0,
            treatment_conversions=500_000.0,
            bau_spend=None,
            max_bau_pct=None,
        ),
        report_data.SimulatorCell(
            design_id='d2',
            cell='cell_2',
            se_abs=3_800.0,
            treatment_conversions=500_000.0,
            bau_spend=None,
            max_bau_pct=None,
        ),
    )
    sim = dataclasses.replace(
        self._make_simulator(),
        cells=cells,
        cell_options=(('cell_1', 'Treatment 1'), ('cell_2', 'Treatment 2')),
    )
    spec = _finite_spec(design_charts.power_simulator_chart(sim))
    # Two cell names overall, but no candidate has more than one, so there
    # is nothing to pick between: no pills and no cell filter.
    self.assertNotIn('sim_cell', _params(spec))
    cell_rows = _rows(spec, 'trt_vol')
    self.assertTrue(all('default_cell' not in row for row in cell_rows))

  @parameterized.named_parameters(
      ('dollar_standard_cpic', '$', 1.0, ',.2f'),
      ('dollar_sub_cent_cpic', '$', 0.005, ',.4f'),
      ('no_currency', '', 1.0, ',.2f'),
  )
  def test_scorecard_money_formats(
      self, currency_symbol: str, planning_cpic: float, want_fmt: str
  ):
    sim = self._make_simulator(planning_cpic=planning_cpic)
    calcs = _collect_calcs(
        _finite_spec(
            design_charts.power_simulator_chart(
                sim, currency_symbol=currency_symbol
            )
        )
    )
    (spend80,) = calcs['kpi_spend80']
    (worst_sub,) = calcs['kpi_worst_sub']
    (kpi_icpa,) = calcs['kpi_icpa']
    prefix = f'"{currency_symbol}" + ' if currency_symbol else ''
    self.assertEqual(spend80, f'{prefix}format(datum.spend80, ",.0f")')
    self.assertIn(
        f'{prefix}format(datum.worst_icpa, "{want_fmt}")', worst_sub
    )
    # The plain (non-tie) branch of the max detectable iCPA tile.
    self.assertTrue(
        kpi_icpa.endswith(f': ({prefix}format(datum.max_icpa, "{want_fmt}"))')
    )
    if not currency_symbol:
      for expr in (spend80, worst_sub, kpi_icpa):
        self.assertNotIn('"" +', expr)

  @parameterized.named_parameters(
      ('no_fields', 'Plain text', {}, '"Plain text"'),
      ('empty_template', '', {'x': 'datum.x'}, "''"),
      ('unused_field', 'Only text', {'x': 'datum.x'}, '"Only text"'),
      (
          'unknown_token_stays_literal',
          'A {y} B',
          {'x': 'datum.x'},
          '"A {y} B"',
      ),
      (
          'parenthesized_ternary',
          'Is {v}!',
          {'v': "a ? 'x' : 'y'"},
          '"Is " + (a ? \'x\' : \'y\') + "!"',
      ),
      ('field_only', '{v}', {'v': 'datum.v'}, '(datum.v)'),
  )
  def test_vega_format(
      self, template: str, exprs: dict[str, str], expected: str
  ):
    self.assertEqual(design_charts._vega_format(template, **exprs), expected)

  @parameterized.named_parameters(
      ('whole_step', 120.0, 0),
      ('half_step', 0.5, 1),
      ('quarter_step', 0.25, 2),
      ('tiny_step_caps_at_four', 0.00002, 4),
  )
  def test_currency_spend_readout_decimals_follow_step(
      self, step: float, want_decimals: int
  ):
    sim = dataclasses.replace(
        self._make_simulator(),
        spend_slider=report_data.SliderRange(
            minimum=step, maximum=step * 300, step=step, initial=step * 100
        ),
    )
    spec = _finite_spec(design_charts.power_simulator_chart(sim))
    controls = spec['usermeta']['geoxControls']
    self.assertEqual(controls['sim_spend']['decimals'], want_decimals)

  def test_bau_pct_readout_shows_a_fractional_plans_decimal(self):
    sim = dataclasses.replace(
        self._make_simulator(
            spend_mode='bau_pct',
            shared_type=api.ExperimentType.HEAVY_UP,
            has_heavy_up=True,
        ),
        spend_slider=report_data.SliderRange(
            minimum=5.0, maximum=300.0, step=0.1, initial=35.5
        ),
    )
    spec = _finite_spec(design_charts.power_simulator_chart(sim))
    spend = spec['usermeta']['geoxControls']['sim_spend']
    self.assertEqual((spend['decimals'], spend['suffix']), (1, '%'))

  def test_bau_pct_readout_keeps_a_fractional_plan_on_a_coarse_step(self):
    # Wide % of BAU ranges use whole-number steps on a 1-decimal grid.
    sim = dataclasses.replace(
        self._make_simulator(
            spend_mode='bau_pct',
            shared_type=api.ExperimentType.HEAVY_UP,
            has_heavy_up=True,
        ),
        spend_slider=report_data.SliderRange(
            minimum=6.5, maximum=542.5, step=2.0, initial=180.5
        ),
    )
    spec = _finite_spec(design_charts.power_simulator_chart(sim))
    spend = spec['usermeta']['geoxControls']['sim_spend']
    self.assertEqual(spend['decimals'], 1)

  def test_bau_pct_readout_gets_per_cell_caps(self):
    sim = self._make_simulator(
        spend_mode='bau_pct',
        planning_cpic=6.5,
        cpic_is_user_goal=False,
        has_heavy_up=True,
        shared_type=None,
        multi_cell=True,
    )
    spend = _finite_spec(design_charts.power_simulator_chart(sim))[
        'usermeta'
    ]['geoxControls']['sim_spend']
    want_caps: dict[str, dict[str, float]] = {}
    for cell in sim.cells:
      if cell.max_bau_pct is not None:
        want_caps.setdefault(cell.design_id, {})[cell.cell] = cell.max_bau_pct
    self.assertNotEmpty(want_caps)
    self.assertEqual(spend['caps'], want_caps)
    want_cells: dict[str, list[str]] = {}
    for cell in sim.cells:
      want_cells.setdefault(cell.design_id, []).append(cell.cell)
    self.assertEqual(spend['cells'], want_cells)
    self.assertEqual(spend['capLabel'], '{value} → {cap} max')

  def test_uncapped_bau_pct_readout_has_no_caps(self):
    sim = self._make_simulator(
        spend_mode='bau_pct',
        shared_type=api.ExperimentType.HEAVY_UP,
        has_heavy_up=True,
    )
    spend = _finite_spec(design_charts.power_simulator_chart(sim))[
        'usermeta'
    ]['geoxControls']['sim_spend']
    self.assertNotIn('caps', spend)

  @parameterized.named_parameters(
      ('currency', 'currency', True, '$', '', 12_000.0, 'Planning CpIC'),
      ('bau_pct', 'bau_pct', False, '', '%', 100.0, 'Design CpIC'),
  )
  def test_control_formats_in_usermeta(
      self,
      spend_mode: report_data.SimulatorSpendMode,
      cpic_is_user_goal: bool,
      want_prefix: str,
      want_suffix: str,
      want_plan: float,
      want_cpic_label: str,
  ):
    sim = self._make_simulator(
        spend_mode=spend_mode,
        planning_cpic=0.005,
        cpic_is_user_goal=cpic_is_user_goal,
        shared_type=(
            api.ExperimentType.HOLDBACK
            if spend_mode == 'currency'
            else api.ExperimentType.GO_DARK
        ),
    )
    spec = _finite_spec(
        design_charts.power_simulator_chart(sim, currency_symbol='$')
    )
    if spend_mode == 'bau_pct':
      # The fixture's go-dark cells cap at 100% under a 300% slider maximum;
      # test_bau_pct_readout_gets_per_cell_caps covers these keys.
      spend = spec['usermeta']['geoxControls']['sim_spend']
      self.assertEqual(
          spend.pop('caps'), {'d1': {'cell_1': 100.0}, 'd2': {'cell_1': 100.0}}
      )
      del spend['cells'], spend['capLabel']
    self.assertEqual(
        spec['usermeta']['geoxControls'],
        {
            'sim_spend': {
                'prefix': want_prefix,
                'suffix': want_suffix,
                'decimals': 0,
                'plan': want_plan,
                'planLabel': 'Planned spend',
                'resetLabel': 'Reset',
            },
            'sim_cpic': {
                'prefix': '$',
                'suffix': '',
                # The readout follows the 0.0001 slider step.
                'decimals': 4,
                'plan': 0.005,
                'planLabel': want_cpic_label,
                'resetLabel': 'Reset',
            },
        },
    )

  @parameterized.named_parameters(
      (
          'empty_currency_standard_cpic',
          '',
          1.0,
          ',.2f',
          ',.2f',
          'Target CpIC',
      ),
      (
          'two_cent_cpic_keeps_ticks_distinct',
          '$',
          0.02,
          ',.3f',
          ',.4f',
          'Target CpIC ($)',
      ),
      (
          'sub_cent_cpic_adds_digits',
          '$',
          0.005,
          ',.3f',
          ',.4f',
          'Target CpIC ($)',
      ),
  )
  def test_currency_and_precision_formatting(
      self,
      currency_symbol: str,
      planning_cpic: float,
      want_fmt: str,
      want_hover_fmt: str,
      want_axis: str,
  ):
    sim = self._make_simulator(
        planning_cpic=planning_cpic, treatment_conversions=None
    )
    spec = _finite_spec(
        design_charts.power_simulator_chart(
            sim, currency_symbol=currency_symbol
        )
    )
    params = _params(spec)
    self.assertEqual(params['sim_cpic']['bind']['name'], f'{want_axis}: ')
    icpa = spec['vconcat'][1]['hconcat'][1]
    self.assertEqual(
        icpa['layer'][0]['encoding']['x']['axis']['format'], want_fmt
    )
    self.assertEqual(icpa['layer'][0]['encoding']['x']['title'], want_axis)
    # The grid sets the axis (the slider range or wider), without Vega's nice
    # padding or zero.
    self.assertEqual(
        icpa['layer'][0]['encoding']['x']['scale'],
        {'nice': False, 'zero': False},
    )
    hover_labels = _collect_calcs(spec)['cpic_label']
    self.assertLen(hover_labels, 2)
    self.assertTrue(all(want_hover_fmt in label for label in hover_labels))
    # The takeaway shows the live iCPA at the slider step's precision too, so
    # it never reads the same as the plan it is compared with.
    sim_cpic_text = f'format(sim_cpic, "{want_hover_fmt}")'
    takeaway_calcs = _collect_calcs(spec)
    self.assertIn(sim_cpic_text, next(iter(takeaway_calcs['line1'])))
    self.assertIn(sim_cpic_text, next(iter(takeaway_calcs['line2'])))
    # Missing treatment_conversions serializes cleanly as null (no NaN) and
    # guards the lift division.
    calcs = _collect_calcs(spec)
    self.assertIn('isValid(datum.trt_vol)', next(iter(calcs['lift_pct'])))
    if not currency_symbol:
      self.assertNotIn('"" +', next(iter(calcs['kpi_spend80'])))


if __name__ == '__main__':
  absltest.main()
