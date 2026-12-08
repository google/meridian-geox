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

"""Tests for GeoX design calendar charts."""

import datetime
import itertools
import json

from absl.testing import absltest
from meridian_geox.visualizations import charts
from meridian_geox.visualizations import design_charts
from meridian_geox.visualizations import report_data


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


if __name__ == '__main__':
  absltest.main()
