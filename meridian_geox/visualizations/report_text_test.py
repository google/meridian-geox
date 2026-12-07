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

"""Tests for GeoX report wording."""

import datetime
import functools

from absl.testing import absltest
from absl.testing import parameterized
from meridian_geox import api
from meridian_geox.visualizations import report_text


class NamingTest(parameterized.TestCase):

  def test_option_name(self):
    self.assertEqual(report_text.option_name(1), 'Option 1 (Recommended)')
    self.assertEqual(report_text.option_name(3), 'Option 3')

  def test_option_name_rejects_zero(self):
    with self.assertRaises(ValueError):
      report_text.option_name(0)

  def test_treatment_label(self):
    self.assertEqual(
        report_text.treatment_label(
            'cell_1', api.ExperimentType.GO_DARK, multi_cell=True
        ),
        'Treatment 1 · ads paused',
    )
    self.assertEqual(
        report_text.treatment_label(
            'cell_2', api.ExperimentType.HEAVY_UP, multi_cell=True
        ),
        'Treatment 2 · spend increased',
    )
    self.assertEqual(
        report_text.treatment_label(
            'cell_1', api.ExperimentType.HOLDBACK, multi_cell=False
        ),
        'Treatment',
    )


class HelperTest(parameterized.TestCase):

  def test_short_money(self):
    self.assertEqual(report_text.short_money(8683, '$'), '$8.7k')
    self.assertEqual(report_text.short_money(1_200_000, '€'), '€1.2M')
    self.assertEqual(report_text.short_money(-950), '-950')
    self.assertEqual(report_text.short_money(None), 'n/a')
    self.assertEqual(report_text.short_money(-8700, '$'), '-$8.7k')
    self.assertEqual(report_text.short_money(float('inf'), '$'), '∞')
    self.assertEqual(report_text.short_money(float('-inf'), '$'), '-∞')
    self.assertEqual(report_text.short_money(999_950, '$'), '$1.0M')
    self.assertEqual(report_text.short_money(999.6), '1.0k')
    self.assertEqual(report_text.short_money(2.5e9, '$'), '$2.5B')
    self.assertEqual(report_text.short_money(951, '$'), '$951')
    self.assertEqual(report_text.short_money(951_000, '$'), '$951.0k')
    self.assertEqual(report_text.short_money(999.5, '$'), '$1.0k')
    self.assertEqual(report_text.short_money(951_000_000, '$'), '$951.0M')
    self.assertEqual(report_text.short_money(-951, '$'), '-$951')
    self.assertEqual(report_text.short_money(-951_000, '$'), '-$951.0k')
    self.assertEqual(report_text.short_money(-999.5, '$'), '-$1.0k')
    self.assertEqual(report_text.short_money(float('nan'), '$'), 'n/a')

  @parameterized.parameters(
      (functools.partial(report_text.short_money, -0.1, '$'), '$0'),
      (functools.partial(report_text.format_number, -0.4), '0'),
      (functools.partial(report_text.format_money, -0.004, '$', 2), '$0.00'),
      (functools.partial(report_text.format_percent, -0.0004, 1), '0.0%'),
      (functools.partial(report_text.format_percent, 0.001, 0, True), '0%'),
  )
  def test_zero_has_no_sign(self, formatted, expected):
    self.assertEqual(formatted(), expected)

  @parameterized.named_parameters(
      ('normal', 0.934, 0.8, 'R² 0.93; minimum 0.8'),
      ('just_below', 0.796, 0.8, 'R² 0.796; minimum 0.8'),
      ('closer', 0.7996, 0.8, 'R² 0.7996; minimum 0.8'),
      ('max_digits', 0.79999, 0.8, 'R² 0.8000; minimum 0.8'),
      ('nan', float('nan'), 0.8, 'R² n/a; minimum 0.8'),
  )
  def test_fit_detail(self, r2, minimum, expected):
    self.assertEqual(report_text.fit_detail(r2, minimum), expected)

  def test_aa_detail(self):
    self.assertEqual(
        report_text.aa_detail(0.0996, 0.1), 'AA p-value 0.0996; passes at ≥ 0.1'
    )
    self.assertEqual(
        report_text.aa_detail(0.42, 0.1), 'AA p-value 0.42; passes at ≥ 0.1'
    )

  @parameterized.named_parameters(
      ('below_high', 0.796, '79.6%'),
      ('below_medium', 0.496, '49.6%'),
      ('nan', float('nan'), 'n/a'),
      ('high', 0.8, '80%'),
      ('medium', 0.5, '50%'),
      ('normal', 0.64, '64%'),
  )
  def test_chance_text(self, chance, expected):
    self.assertEqual(report_text.chance_text(chance), expected)


class SpendTermsTest(parameterized.TestCase):

  @parameterized.parameters(
      (api.ExperimentType.HOLDBACK, 'Campaign spend'),
      (api.ExperimentType.HEAVY_UP, 'Extra spend'),
      (api.ExperimentType.GO_DARK, 'Paused spend'),
      (None, 'Incremental spend'),
  )
  def test_labels(self, experiment_type, label):
    self.assertEqual(report_text.spend_terms(experiment_type).label, label)


class FormatTest(absltest.TestCase):

  def test_format_number(self):
    self.assertEqual(report_text.format_number(1234.5), '1,234')
    self.assertEqual(report_text.format_number(1234.5, 1), '1,234.5')
    self.assertEqual(report_text.format_number(None), 'n/a')
    self.assertEqual(report_text.format_number(float('nan')), 'n/a')
    self.assertEqual(report_text.format_number(float('inf')), '∞')

  def test_format_money(self):
    self.assertEqual(report_text.format_money(1234, '$'), '$1,234')
    self.assertEqual(report_text.format_money(-2.5, '€', 2), '-€2.50')
    self.assertEqual(report_text.format_money(float('-inf'), '$'), '-∞')
    self.assertEqual(report_text.format_money(float('inf'), '$'), '∞')
    self.assertEqual(report_text.format_money(None, '$'), 'n/a')
    self.assertEqual(report_text.format_money(float('nan'), '$'), 'n/a')

  def test_format_percent(self):
    self.assertEqual(report_text.format_percent(0.051), '5.1%')
    self.assertEqual(report_text.format_percent(0.05, 0, signed=True), '+5%')
    self.assertEqual(report_text.format_percent(None), 'n/a')
    self.assertEqual(report_text.format_percent(float('nan')), 'n/a')

  def test_date_range(self):
    self.assertEqual(
        report_text.date_range(datetime.date(2020, 3, 2),
                               datetime.date(2020, 3, 31)),
        'Mar 2 – Mar 31, 2020',
    )
    self.assertEqual(
        report_text.date_range(datetime.date(2019, 12, 2),
                               datetime.date(2020, 1, 31)),
        'Dec 2, 2019 – Jan 31, 2020',
    )


_HOLDBACK, _GO_DARK, _HEAVY_UP = (
    api.ExperimentType.HOLDBACK,
    api.ExperimentType.GO_DARK,
    api.ExperimentType.HEAVY_UP,
)


class AnalysisHelpersTest(absltest.TestCase):

  def test_plural_and_names(self):
    self.assertEqual(report_text.plural(1, 'geo'), '1 geo')
    self.assertEqual(report_text.plural(3, 'geo'), '3 geos')
    self.assertEqual(
        report_text.name_list(['a', 'b', 'c', 'd', 'e']), 'a, b, c and 2 more'
    )
    self.assertEqual(report_text.name_list([]), '')

  def test_date_list(self):
    self.assertEqual(
        report_text.date_list(
            [datetime.date(2024, 1, 1), datetime.date(2024, 1, 8)]
        ),
        '2024-01-01, 2024-01-08',
    )
    self.assertEqual(report_text.date_list([], 'none'), 'none')

  def test_lift_sign(self):
    text = report_text.AnalysisText()
    self.assertEqual(text.lift(5), '+5')
    self.assertEqual(text.lift(-5), '-5')
    self.assertEqual(text.lift(0.2), '0')
    self.assertEqual(text.lift(5, signed=False), '5')
    value = report_text.AnalysisText(True, '$')
    self.assertEqual(value.lift(5), '+$5')
    self.assertEqual(value.lift(-5), '-$5')

  def test_ci_line(self):
    self.assertEqual(
        report_text.CI_LINE.format(level=0.9, lower='1', upper='2'),
        '90% CI: 1 – 2',
    )


_APR_1, _APR_30 = datetime.date(2020, 4, 1), datetime.date(2020, 4, 30)


def _cell(**kwargs) -> report_text.CellResult:
  values = dict(
      label='Treatment', experiment_type=_HOLDBACK, confirmed=True,
      lift=33_270, percent_upper=0.041, efficiency=0.36, significant=True,
  )
  values.update(kwargs)
  return report_text.CellResult(**values)


class AnalysisTextTest(parameterized.TestCase):
  """Executive summary wording, as in the v3 analysis reports."""

  def setUp(self):
    super().setUp()
    self.text = report_text.AnalysisText(currency_symbol='$', target_cpic=1.0)

  def test_formats(self):
    self.assertEqual(self.text.count(33_270), '33.3k')
    self.assertEqual(self.text.efficiency(0.36), '$0.36')
    self.assertEqual(self.text.lift(33_270), '+33,270')
    value = report_text.AnalysisText(True, '$', target_cpic=1.0)
    self.assertEqual(value.count(9_000), '$9.0k')
    self.assertEqual(value.efficiency(2.1), '2.10')
    self.assertIsNone(value.meets_target(2.1))

  @parameterized.named_parameters(
      ('complete', 30, 7, '(Apr 1 – Apr 30, 2020 + 7-day cooldown)'),
      ('interim', 14, 0,
       '(Apr 1 – Apr 30, 2020; interim readout, day 14 of 30)'),
      ('no_cooldown', 30, 0, '(Apr 1 – Apr 30, 2020)'),
  )
  def test_test_objective(self, test_days, cooldown_days, period):
    self.assertEqual(
        report_text.test_objective(
            [_HOLDBACK], (54, 149), (_APR_1, _APR_30), test_days,
            cooldown_days,
        ),
        'Test objective: Measure incremental conversions from a 30-day'
        f' holdback test {period} across 54 treatment and 149 control'
        ' regions.',
    )
    self.assertIn(
        'Measure incremental conversion value from a 30-day 2-cell geo test',
        report_text.test_objective(
            [_GO_DARK, _HEAVY_UP], (5, 9), (_APR_1, _APR_30), 30,
            response_is_value=True,
        ),
    )

  @parameterized.named_parameters(
      ('complete', {}, 30,
       'Your Holdback campaign drove ~33.3k incremental conversions, at $0.36'
       ' incremental CPA',
       'Suggested next step: Incremental CPA ($0.36) is within your $1.00'
       ' target. Use these findings and confidence intervals to inform future'
       ' budget decisions and MMM calibration.'),
      ('too_early', dict(confirmed=False, lift=16_002, efficiency=0.35), 14,
       'Too early to call · ~16.0k estimated incremental conversions so far,'
       ' at $0.35 incremental CPA',
       'Suggested next step: Wait until the planned test end (2020-04-30) and'
       ' re-run analyze() before making budget decisions or calibrating your'
       ' MMM. Results cover 14 of 30 planned test days and may change.'),
      ('no_lift',
       dict(confirmed=False, lift=582, percent_upper=0.0046, efficiency=None,
            significant=False), 30,
       'No statistically significant incremental conversions detected for'
       ' your Holdback campaign',
       'The estimated effect is not statistically significant, so the data'
       ' are consistent with no effect. Lifts larger than about 0.5% are'
       ' unlikely (the top of the 90% CI); smaller effects cannot be ruled'
       ' out. Suggested next step: Use this bound to inform future budget'
       ' decisions, or plan a larger spend change, longer test, or more'
       ' treatment regions to detect smaller effects.'),
  )
  def test_banner(self, cell, test_days, title, body):
    self.assertEqual(
        self.text.banner([_cell(**cell)], 0.9, (test_days, 30), _APR_30),
        (title, body),
    )

  def test_multicell_banner(self):
    text = report_text.AnalysisText(currency_symbol='€')
    cells = [
        _cell(label='Treatment 1', experiment_type=_GO_DARK, lift=170_814,
              efficiency=0.47, anomaly=True),
        _cell(label='Treatment 2', experiment_type=_HEAVY_UP, lift=181_676,
              efficiency=0.40),
    ]
    self.assertEqual(
        text.banner(cells, 0.9, (30, 30), _APR_30),
        (
            'Treatment 1 ads drove ~170.8k incremental conversions, €0.47'
            ' iCPA; Treatment 2 drove ~181.7k incremental conversions, €0.40'
            ' iCPA',
            'Suggested next step: Compare each cell’s incremental efficiency'
            ' against your targets and use the experiment findings to inform'
            ' future budget allocation and MMM calibration. ⚠ Observed spend'
            ' anomaly in Treatment 1; review "Observed spend during the test"'
            ' below before acting on this.',
        ),
    )
    cells[1] = _cell(label='Treatment 2', significant=False)
    title, _ = text.banner(cells, 0.9, (14, 30), _APR_30)
    self.assertEqual(
        title,
        'Too early to call · Treatment 1 ads drove ~170.8k incremental'
        ' conversions, €0.47 iCPA; Treatment 2: no statistically significant'
        ' incremental conversions',
    )

  def test_tiles(self):
    self.assertEqual(
        self.text.verdict_tile(_cell(anomaly=True), True, (30, 30)),
        ('Treatment: extra conversions?', 'A statistically significant lift'
         ' in conversions. ⚠ Observed spend anomaly (see below).'),
    )
    self.assertEqual(
        self.text.verdict_tile(_cell(confirmed=False), False, (14, 30)),
        ('Did it drive extra conversions?',
         'Day 14 of 30: a significant lift so far.'),
    )
    self.assertEqual(
        self.text.verdict_tile(_cell(confirmed=False), False, (30, 30))[1],
        'No statistically significant effect.',
    )
    self.assertEqual(
        self.text.effect_details(_cell(experiment_type=_GO_DARK), 30),
        ('over 30 analysed days',
         'share of treatment-geo conversions driven by ads'),
    )
    self.assertEqual(
        self.text.effect_details(_cell(significant=False), 30),
        ('not statistically significant', 'vs. expected without the change'),
    )
    self.assertEqual(
        self.text.efficiency_detail(0.36), 'within your $1.00 target'
    )
    self.assertEqual(
        self.text.efficiency_detail(1.2), 'above your $1.00 target'
    )
    self.assertEqual(
        self.text.efficiency_detail(None), 'needs a significant lift'
    )

  def test_totals_and_cooldown(self):
    title, _, takeaway = self.text.totals_framing(
        _cell(label='Treatment 1'), True, (921_386, 888_116),
        api.Estimate(33_270, 12_242, 36_595, 1.0, 0.01), 0.9,
    )
    self.assertEqual(
        title, 'How many extra conversions did the campaign drive? —'
        ' Treatment 1'
    )
    self.assertEqual(
        takeaway,
        'Treatment geos converted 921.4k against 888.1k expected without the'
        ' change: +33,270 incremental conversions (90% CI +12,242 to'
        ' +36,595).',
    )
    self.assertEqual(
        self.text.cooldown_note(
            (32_861, 15_712, 35_588), 409, (30, 7), 'May 1 – May 7, 2020', 0.9
        ),
        'Includes ~32.9k extra conversions during the 30-day test (90% CI:'
        ' 15.7k – 35.6k) and ~409 delayed conversions captured in the 7-day'
        ' cooldown (May 1 – May 7, 2020).',
    )

  @parameterized.named_parameters(
      ('holdback', _HOLDBACK, (1.47, 0.01), None, (),
       ['Treatment daily spend rose +147% vs. pretest while control changed'
        ' +1%.']),
      ('holdback_flat_control', _HOLDBACK, (1.45, 0.001), None, (),
       ['Treatment daily spend rose +145% vs. pretest while control stayed'
        ' flat.']),
      ('go_dark', _GO_DARK, (-1.0, 0.0), -1.0, (),
       ['Treatment daily spend fell 100% vs. pretest while control stayed'
        ' flat (planned 100% reduction).']),
      ('heavy_up', _HEAVY_UP, (1.0, 0.0), 1.0, (),
       ['Treatment daily spend changed +100% vs. pretest while control stayed'
        ' flat (planned +100%).']),
      ('go_dark_issue', _GO_DARK, (-0.91, 0.0), -1.0, ('Koblenz',),
       ['Treatment daily spend fell 91% overall, but some treatment geos kept'
        ' spending.', '1 treatment geo kept spending: Koblenz.']),
      ('no_pretest', _HOLDBACK, (None, 0.0), None, (),
       ['Treatment geos had no pretest spend to compare against.']),
  )
  def test_execution_lines(self, experiment_type, changes, planned, issues,
                           expected):
    self.assertEqual(
        self.text.execution_lines(
            experiment_type, True, changes, planned, issues
        ),
        expected,
    )

  def test_execution_callout(self):
    self.assertEqual(
        self.text.execution_callout(
            'ℹ', [('', ['Treatment daily spend rose +147% vs. pretest.'])],
            True,
        ),
        ('ℹ Observed spend during the test', [
            'Treatment daily spend rose +147% vs. pretest.',
            'Observed from input spend data; verify against your original'
            ' test plan.',
        ]),
    )
    (line,) = self.text.execution_lines(
        _HOLDBACK, False, (None, None), None, ()
    )
    self.assertStartsWith(line, 'No spend data was passed')

  def test_equation(self):
    estimate = api.Estimate(33_270, 12_242, 36_595, 1.0, 0.01)
    self.assertEqual(
        self.text.equation(_HOLDBACK, (921_386, 888_116), estimate, 0.9),
        '921.4k Observed in treatment geos − 888.1k Counterfactual (expected)'
        ' = 33.3k Incremental · 90% CI [12.2k, 36.6k]',
    )
    self.assertStartsWith(
        self.text.equation(_GO_DARK, (85_780, 256_594), estimate, 0.9),
        '256.6k Counterfactual (expected had ads kept running) − 85.8k'
        ' Observed in treatment geos',
    )

  def test_density_framing(self):
    title, x_title, _, takeaway = self.text.density_framing(
        'icpa', (0.36, 0.33, 0.98), 0.9
    )
    self.assertEqual(title, 'What did each incremental conversion cost?')
    self.assertEqual(x_title, 'Cost per incremental conversion ($)')
    self.assertEqual(
        takeaway,
        'Most likely $0.36 per incremental conversion (90% CI $0.33–$0.98),'
        ' within your $1.00 target even in the worst case.',
    )
    title, x_title, _, takeaway = self.text.density_framing(
        'icpd', (2.7729, 1.0203, 3.0498), 0.9, 'Treatment 1'
    )
    self.assertEqual(
        title,
        'How many conversions did each unit of spend buy? — Treatment 1',
    )
    self.assertEqual(x_title, 'Incremental conversions per $1 (iCPD)')
    self.assertEqual(takeaway, 'Most likely 2.773 (90% CI 1.020 to 3.050).')
    title, _, _, takeaway = self.text.density_framing(
        'lift', (0.0008, -0.0228, 0.0046), 0.9
    )
    self.assertEqual(title, 'How large is the lift, and how sure are we?')
    self.assertEqual(
        takeaway,
        'Most likely +0.1% (90% CI -2.3% to +0.5%); the interval includes'
        ' zero, so no effect can be confirmed.',
    )


class DesignTextTest(parameterized.TestCase):

  def test_spend_tile(self):
    text = report_text.DesignText('$')
    tile = functools.partial(
        text.spend_tile, budget=None, meets_budget=None, bau=None, days=30,
        mde_spend=None,
    )
    self.assertEqual(
        tile(changes=[('Treatment', _GO_DARK, -5000.0, -0.5)],
             total_spend=5000.0, bau=10_000.0),
        ('$5.0k', '50% of treatment BAU spend',
         '= $10.0k BAU spend in treatment geos over 30 days × 50%'),
    )
    self.assertEqual(
        tile(changes=[('Treatment', _HEAVY_UP, 2000.0, 0.25)],
             total_spend=2000.0),
        ('+$2.0k', '25% of treatment BAU spend', None),
    )
    holdback = [('Treatment', _HOLDBACK, 8000.0, None)]
    over = tile(changes=holdback, total_spend=8000.0, budget=6000.0,
                meets_budget=False, mde_spend=(100.0, 2.0))
    self.assertEqual(
        over,
        ('$8.0k', '$2.0k over your $6.0k goal',
         '= 100 incremental conversions (MDE) × $2.00 iCPA'),
    )
    self.assertEqual(over.detail, '$2.0k over your $6.0k goal')
    within = tile(changes=holdback, total_spend=8000.0, budget=9000.0,
                  meets_budget=True)
    self.assertEqual(within.detail, 'within your $9.0k goal')
    # Only holdback spend counts against the budget goal.
    mixed = tile(
        changes=[('Treatment 1 · campaign on', _HOLDBACK, 7000.0, None),
                 ('Treatment 2 · ads paused', _GO_DARK, -4000.0, -1.0)],
        total_spend=11_000.0, budget=6000.0, meets_budget=False,
    )
    self.assertEqual(mixed.detail, '$1.0k over your $6.0k goal')
    cell_miss = tile(changes=holdback, total_spend=8000.0, budget=9000.0,
                     meets_budget=False)
    self.assertEqual(cell_miss.detail, 'over a cell budget; $9.0k total goal')
    unknown = tile(changes=holdback, total_spend=8000.0, budget=6000.0)
    self.assertIsNone(unknown.detail)
    multi = tile(
        changes=[('Treatment 1 · ads paused', _GO_DARK, -4000.0, -1.0),
                 ('Treatment 2 · spend increased', _HEAVY_UP, 3000.0, 0.5)],
        total_spend=7000.0,
    )
    self.assertEqual(
        multi.formula,
        'Treatment 1: -$4.0k (-100%) · Treatment 2: +$3.0k (+50%)',
    )

  @parameterized.named_parameters(
      ('holdback', [('T', _HOLDBACK, 8000.0, None)],
       ('It needs about $8.0k of campaign spend in the treatment geos over the'
        ' 30-day test.')),
      ('go_dark', [('T', _GO_DARK, -5000.0, -0.5)],
       ('It pauses $5.0k of spend in the treatment geos (50% of their BAU'
        ' spend) over the 30-day test.')),
      ('heavy_up', [('T', _HEAVY_UP, 2000.0, None)],
       ('It adds +$2.0k of extra spend in the treatment geos over the 30-day'
        ' test.')),
      ('multi', [('Treatment 1 · x', _GO_DARK, -5000.0, None),
                 ('Treatment 2 · y', _HOLDBACK, 1000.0, None)],
       ('Spend over the 30-day test: Treatment 1 pauses $5.0k of spend in its'
        ' geos; Treatment 2 needs about $1.0k of campaign spend in its geos.')),
      ('empty', [], 'Spend over the 30-day test: .'),
  )
  def test_spend_sentence(self, changes, expected):
    self.assertEqual(
        report_text.DesignText('$').spend_sentence(
            changes, 8000.0, 'Campaign spend', 30
        ),
        expected,
    )

  @parameterized.named_parameters(
      ('budget', 5000.0, True, True, 'Spending your $5.0k budget goal'),
      ('target', None, True, True, 'costs your target iCPA of $2.00'),
      ('no_target', None, False, False, 'At the planned spend and an iCPA of'),
      ('budget_no_holdback', 5000.0, False, True, 'your target iCPA'),
  )
  def test_chance_sentence(self, budget, holdback, has_target, phrase):
    sentence = report_text.DesignText('$').chance_sentence(
        0.75, 2.0, budget, holdback, has_target
    )
    self.assertIn(phrase, sentence)
    self.assertIn('75%', sentence)

  @parameterized.named_parameters(
      ('no_goal', False, [], 'Set goals to rank candidates against them.'),
      ('missed', True, ['budget', 'MDE'],
       ('This candidate misses your budget goal and MDE goal; 1 of 3'
        ' candidates meet all of them.')),
      ('met', True, [],
       'This candidate meets your goals; 1 of 3 candidates meet all of them.'),
  )
  def test_goals_sentence(self, any_goal, missed, expected):
    self.assertEqual(
        report_text.goals_sentence(any_goal, missed, 1, 3), expected
    )

  @parameterized.named_parameters(
      ('budget', True, True, '60% chance at your budget goal'),
      ('target', False, True, '60% chance at your target iCPA'),
      ('planned', False, False, '60% chance at the planned spend'),
  )
  def test_chance_detail(self, has_budget, has_target, expected):
    self.assertEqual(
        report_text.chance_detail(0.6, has_budget, has_target),
        expected,
    )

  def test_chance_wording_keeps_bands(self):
    self.assertEqual(
        report_text.chance_detail(0.796, True, True),
        '79.6% chance at your budget goal',
    )
    sentence = report_text.DesignText('$').chance_sentence(
        float('nan'), 2.0, None, True, True
    )
    self.assertIn('is n/a.', sentence)

  def test_tile_details(self):
    self.assertEqual(
        report_text.mde_detail(None, None),
        'Smallest lift the test reliably detects',
    )
    self.assertEqual(report_text.mde_detail(0.05, True), 'meets your 5.0% goal')
    self.assertEqual(
        report_text.mde_detail(0.05, False), 'misses your 5.0% goal'
    )
    self.assertEqual(
        report_text.mde_formula([('T', 0.04)], 120.0, 30),
        '≈ 120 incremental conversions over 30 days',
    )
    self.assertEqual(
        report_text.mde_formula([('T1 · a', 0.04), ('T2 · b', 0.05)], 0.0, 30),
        'T1: 4.0% · T2: 5.0%',
    )
    self.assertEqual(
        report_text.aa_text(False, None),
        'Treatment and control geos already differed.',
    )
    self.assertEqual(
        report_text.split_detail(0.25, [('T1 · a', 3), ('T2 · b', 4)]),
        'Treatment geos hold 25.0% of conversions (T1: 3, T2: 4)',
    )
    self.assertEqual(
        report_text.split_detail(float('nan'), [('T', 3)]),
        'Treatment geos hold n/a of conversions',
    )
    self.assertEqual(report_text.change_percent(None), '')
    self.assertEqual(report_text.change_percent(-0.5, signed=True), '-50%')


if __name__ == '__main__':
  absltest.main()
