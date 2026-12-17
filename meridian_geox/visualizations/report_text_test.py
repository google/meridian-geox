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
import math
import string
from typing import Any, Literal, cast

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
    self.assertEqual(report_text.short_money(-950), '−950')
    self.assertEqual(report_text.short_money(None), 'n/a')
    self.assertEqual(report_text.short_money(-8700, '$'), '−$8.7k')
    self.assertEqual(report_text.short_money(float('inf'), '$'), '∞')
    self.assertEqual(report_text.short_money(float('-inf'), '$'), '−∞')
    self.assertEqual(report_text.short_money(999_950, '$'), '$1.0M')
    self.assertEqual(report_text.short_money(999.6), '1.0k')
    self.assertEqual(report_text.short_money(2.5e9, '$'), '$2.5B')
    self.assertEqual(report_text.short_money(951, '$'), '$951')
    self.assertEqual(report_text.short_money(951_000, '$'), '$951.0k')
    self.assertEqual(report_text.short_money(999.5, '$'), '$1.0k')
    self.assertEqual(report_text.short_money(951_000_000, '$'), '$951.0M')
    self.assertEqual(report_text.short_money(-951, '$'), '−$951')
    self.assertEqual(report_text.short_money(-951_000, '$'), '−$951.0k')
    self.assertEqual(report_text.short_money(-999.5, '$'), '−$1.0k')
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
      ('inf', float('inf'), 0.8, 'R² ∞; minimum 0.8'),
  )
  def test_fit_detail(self, r2, minimum, expected):
    self.assertEqual(report_text.fit_detail(r2, minimum), expected)

  @parameterized.named_parameters(
      ('none', None, 'n/a'),
      ('nan', float('nan'), 'n/a'),
      ('inf', float('inf'), '∞'),
      ('just_below', 0.0996, '0.0996'),
  )
  def test_threshold_number(self, value, expected):
    self.assertEqual(report_text.threshold_number(value, 0.1), expected)

  def test_aa_detail(self):
    self.assertEqual(
        report_text.aa_detail(0.0996, 0.1), 'AA p-value 0.0996; passes at ≥ 0.1'
    )
    self.assertEqual(
        report_text.aa_detail(0.42, 0.1), 'AA p-value 0.42; passes at ≥ 0.1'
    )

  @parameterized.named_parameters(
      ('below_high', 0.796, '79.6%'),
      ('below_high_two_digits', 0.7999, '79.99%'),
      ('below_high_clamped', 0.79996, '79.99%'),
      ('below_high_beyond_tol', 0.8 - 1e-8, '79.99%'),
      ('below_high_within_tol', 0.8 - 2e-16, '80%'),
      ('below_medium', 0.496, '49.6%'),
      ('below_medium_clamped', 0.49996, '49.99%'),
      ('below_medium_within_tol', 0.5 - 2e-16, '50%'),
      ('nan', float('nan'), 'n/a'),
      ('inf', float('inf'), '∞'),
      ('neg_inf', float('-inf'), '−∞'),
      ('high', 0.8, '80%'),
      ('medium', 0.5, '50%'),
      ('normal', 0.64, '64%'),
  )
  def test_chance_text(self, chance, expected):
    self.assertEqual(report_text.chance_text(chance), expected)

  @parameterized.named_parameters(
      ('one', 1, '1 geo'),
      ('none', 0, '0 geos'),
      ('thousands', 1_200, '1,200 geos'),
  )
  def test_plural(self, count, expected):
    self.assertEqual(report_text.plural(count, 'geo'), expected)

  @parameterized.named_parameters(
      ('empty', [], 3, ''),
      ('under_the_limit', ['A', 'B'], 3, 'A, B'),
      ('at_the_limit', ['A', 'B', 'C'], 3, 'A, B, C'),
      ('over_the_limit', ['A', 'B', 'C', 'D', 'E'], 3, 'A, B, C and 2 more'),
      ('limit_of_one', ['A', 'B'], 1, 'A and 1 more'),
  )
  def test_name_list(self, names, limit, expected):
    self.assertEqual(report_text.name_list(names, limit), expected)

  def test_name_list_rejects_a_limit_below_one(self):
    with self.assertRaisesRegex(ValueError, 'limit must be >= 1'):
      report_text.name_list(['A'], 0)

  @parameterized.named_parameters(
      (
          'dates',
          [datetime.date(2024, 1, 1), datetime.date(2024, 1, 8)],
          '2024-01-01, 2024-01-08',
      ),
      ('empty', [], 'none'),
  )
  def test_date_list(self, dates, expected):
    self.assertEqual(report_text.date_list(dates, 'none'), expected)


class SpendTermsTest(parameterized.TestCase):

  @parameterized.parameters(
      (api.ExperimentType.HOLDBACK, 'Campaign spend'),
      (api.ExperimentType.HEAVY_UP, 'Extra spend'),
      (api.ExperimentType.GO_DARK, 'Paused spend'),
      (None, 'Incremental spend'),
  )
  def test_labels(self, experiment_type, label):
    self.assertEqual(report_text.spend_terms(experiment_type).label, label)

  @parameterized.parameters(
      (None, 'Spend changed'),
      (api.ExperimentType.GO_DARK, 'Paused spend'),
  )
  def test_labels_with_go_dark_cell(self, experiment_type, label):
    terms = report_text.spend_terms(experiment_type, has_go_dark=True)
    self.assertEqual(terms.label, label)


class FormatTest(absltest.TestCase):

  def test_format_number(self):
    self.assertEqual(report_text.format_number(1234.5), '1,234')
    self.assertEqual(report_text.format_number(1234.5, 1), '1,234.5')
    self.assertEqual(report_text.format_number(None), 'n/a')
    self.assertEqual(report_text.format_number(float('nan')), 'n/a')
    self.assertEqual(report_text.format_number(float('inf')), '∞')

  def test_format_money(self):
    self.assertEqual(report_text.format_money(1234, '$'), '$1,234')
    self.assertEqual(report_text.format_money(-2.5, '€', 2), '−€2.50')
    self.assertEqual(report_text.format_money(float('-inf'), '$'), '−∞')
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


_INF, _NAN = float('inf'), float('nan')


class AnalysisHelpersTest(absltest.TestCase):

  def test_lift_and_ci_line(self):
    text = report_text.AnalysisText()
    self.assertEqual([text.lift(5), text.lift(-5), text.lift(0.2)],
                     ['+5', '−5', '0'])
    fmt = report_text.format_number
    self.assertEqual(
        [report_text.ci_line(0.9, *bounds, fmt)
         for bounds in ((1, 2), (1, _INF), (-_INF, 2), (1, -_INF), (_INF, 2))],
        ['90% CI: 1 – 2', '90% CI: at least 1', '90% CI: at most 2',
         # Opposite-sign infinite bounds are not one-sided CIs.
         '90% CI: 1 – −∞', '90% CI: ∞ – 2'],
    )


_APR_1, _APR_30 = datetime.date(2020, 4, 1), datetime.date(2020, 4, 30)
_E = report_text.Effect
_LIFT = api.Estimate(33_270, 12_242, 36_595, 1.0, 0.01)
_REVIEW = 'Review the estimate and the checks below before using this result'


def _cell(**kwargs) -> report_text.CellResult:
  values = dict(
      label='Treatment', experiment_type=_HOLDBACK, effect=_E.LIFT,
      lift=33_270, percent_upper=0.041, efficiency=0.36,
  )
  values.update(kwargs)
  return report_text.CellResult(**values)


class ExecutiveSummaryTextTest(parameterized.TestCase):
  """Executive summary wording, as in the v3 analysis reports."""

  def setUp(self):
    super().setUp()
    self.text = report_text.AnalysisText(currency_symbol='$', target_cpic=1.0)
    self.value = report_text.AnalysisText(True, '$', target_cpic=1.0)

  def test_formats_and_words(self):
    text, value = self.text, self.value
    self.assertEqual(
        [text.count(33_270), text.efficiency(0.36), text.efficiency(1.2e-4),
         text.short(1e3), value.count(9e3), value.efficiency(2.1)],
        ['33.3k', '0.360', '0.0001', '$1.0k', '$9.0k', '2.10'],
    )
    # As in Card 4: iCPD >= 1 / target_cpic in both modes.
    self.assertEqual(
        [text.meets_target(1.0), text.meets_target(0.996),
         text.meets_target(_NAN), value.meets_target(2.1),
         value.meets_target(0.9), report_text.AnalysisText().meets_target(1)],
        [True, False, None, True, False, None],
    )
    self.assertEqual(
        [text.short(0), text.short(-2_500), text.short(1.5e6),
         value.short(1e3)],
        ['$0', '−$2.5k', '$1.5M', '$1.0k'],
    )
    # No target: no target phrase.
    self.assertEqual(
        [text.target_phrase(0.8), text.target_phrase(1.0),
         report_text.AnalysisText().target_phrase(1), value.target_phrase(2),
         value.target_phrase(0.5)],
        ['below your 1.000 target', 'at or above your 1.000 target', '',
         'at or above your 1.00 target', 'below your 1.00 target'],
    )
    # A miss never prints as a tie: more decimals until the values differ.
    near = report_text.AnalysisText(True, '$', target_cpic=0.3)
    self.assertEqual(
        [(text.efficiency_vs_target(v), text.target_phrase(v))
         for v in (0.9996, 0.8, 1.0)]
        + [(near.efficiency_vs_target(v), near.target_phrase(v))
           for v in (3.33, 3.34)],
        [('0.9996', 'below your 1.000 target'),
         ('0.800', 'below your 1.000 target'),
         ('1.000', 'at or above your 1.000 target'),
         ('3.330', 'below your 3.333 target'),
         ('3.34', 'at or above your 3.33 target')],
    )
    self.assertEqual(
        report_text.icpd_pair_digits(
            0.99, 1.0, meets_target=True, min_digits=2
        ),
        (2, 2),
    )
    self.assertEqual(
        [report_text.AnalysisText(period_unit=unit).incomplete_note(
            observed, planned, datetime.date(2020, 4, 30))
         for unit, observed, planned in (('day', 14, 30), ('week', 0, 1))],
        [('The analysis window covers 14 of the 30 planned test days. Re-run'
          ' analyze() with analysis_end_date on or after 2020-04-30 for the'
          ' full result.'),
         ('The analysis window covers 0 of the 1 planned test week. Re-run'
          ' analyze() with analysis_end_date on or after 2020-04-30 for the'
          ' full result.')],
    )
    self.assertEqual(
        [text.extra_detail(report_text.Effect.LIFT, 37),
         report_text.AnalysisText(period_unit='week').extra_detail(
             report_text.Effect.LIFT, 1),
         text.extra_detail(report_text.Effect.INCONCLUSIVE, 37)],
        ['over 37 analysed days', 'over 1 analysed week',
         'not statistically significant'],
    )
    self.assertEqual(
        [text.formula(_HOLDBACK), text.formula(None), value.formula(_GO_DARK)],
        ['iCPD = incremental conversions ÷ campaign spend.',
         'iCPD = incremental conversions ÷ incremental spend.',
         'iCPD = incremental conversion value ÷ paused spend.'],
    )
    self.assertEqual(
        [text.icpd_metric, value.icpd_metric],
        ['iCPD (incremental conversions per unit of spend)',
         'iCPD (incremental conversion value per unit of spend)'],
    )

  @parameterized.named_parameters(
      ('complete', 30, 7, '(Apr 1 – Apr 30, 2020 + 7-day cooldown)'),
      ('interim', 14, 0,
       '(Apr 1 – Apr 30, 2020; interim readout, day 14 of 30)'),
      ('no_cooldown', 30, 0, '(Apr 1 – Apr 30, 2020)'),
  )
  def test_test_objective(self, test_days, cooldown_days, period):
    self.assertEqual(
        report_text.AnalysisText().test_objective(
            [_HOLDBACK], (54, 149), _APR_1, (test_days, 30), cooldown_days
        ),
        'Test objective: Measure incremental conversions from a 30-day'
        f' holdback test {period} across 54 treatment and 149 control'
        ' regions.',
    )

  def test_test_objective_multicell_value(self):
    self.assertIn(
        'Measure incremental conversion value from a 30-day 2-cell geo test',
        report_text.AnalysisText(True).test_objective(
            [_GO_DARK, _HEAVY_UP], (5, 9), _APR_1, (30, 30)
        ),
    )
    with self.assertRaises(ValueError):
      report_text.AnalysisText().test_objective([], (5, 9), _APR_1, (30, 30))
    # A negative cooldown adds nothing.
    self.assertNotIn('cooldown', report_text.AnalysisText().test_objective(
        [_HOLDBACK], (5, 9), _APR_1, (30, 30), -7
    ))

  @parameterized.named_parameters(
      ('complete', 28, 7,
       ('4-week holdback test (Apr 1 – Apr 28, 2020 + 1-week cooldown)')),
      ('interim', 14, 0,
       ('4-week holdback test (Apr 1 – Apr 28, 2020; interim readout, week 2'
        ' of 4)')),
  )
  def test_test_objective_weekly(self, test_days, cooldown_days, expected):
    self.assertIn(
        expected,
        report_text.AnalysisText(period_unit='week').test_objective(
            [_HOLDBACK], (5, 9), _APR_1, (test_days, 28), cooldown_days
        ),
    )

  @parameterized.named_parameters(
      ('complete', {}, 30,
       ('Your Holdback campaign drove ~33.3k incremental conversions, at 0.360'
        ' conversions per $1 | Suggested next step: iCPD (0.360 per $1) is'
        ' below your target CpIC $1.00 (1.000 per $1). Use these findings')),
      ('too_early', dict(lift=16_002, efficiency=0.35), 14,
       ('Too early to call · ~16.0k estimated incremental conversions so far,'
        ' at 0.350 conversions per $1 | Suggested next step: Wait until the'
        ' planned test end (2020-04-30) and re-run analyze()')),
      ('no_efficiency', dict(efficiency=None), 30,
       'Your Holdback campaign drove ~33.3k incremental conversions |'),
      ('too_early_no_efficiency', dict(lift=16_002, efficiency=None), 14,
       'Too early to call · ~16.0k estimated incremental conversions so far |'),
      ('too_early_decrease', dict(lift=-500, efficiency=None), 14,
       'Too early to call · a decrease of ~500 conversions so far |'),
      ('no_lift',
       dict(effect=_E.INCONCLUSIVE, lift=582, percent_upper=0.0046,
            efficiency=None), 30,
       ('No statistically significant incremental conversions detected for'
        ' your Holdback campaign | The estimated effect is not statistically'
        ' significant, so the data are consistent with no effect. Lifts larger'
        ' than about 0.5% are unlikely (the top of the 90% CI); smaller effects'
        ' cannot be ruled out. Suggested next step: Use this bound')),
      ('one_sided', dict(effect=_E.INCONCLUSIVE, percent_upper=_INF), 30,
       ('no effect. The confidence interval sets no upper bound on the lift.'
        ' Suggested next step: Plan a larger spend change,')),
      ('non_positive_upper',
       dict(effect=_E.INCONCLUSIVE, percent_upper=0.0, efficiency=None), 30,
       ('consistent with no effect. Suggested next step: Plan a larger spend'
        ' change,')),
      ('mixed', dict(effect=_E.MIXED), 30,
       ('| The confidence interval excludes zero, but the p-value is not'
        ' significant, so the effect is not statistically significant. Lifts')),
      ('decrease', dict(effect=_E.DECREASE, lift=-1_000), 30,
       'Needs review · your Holdback campaign showed a statistically'
       f' significant decrease of ~1.0k conversions | Suggested next step:'
       f' {_REVIEW}'),
      ('outside_ci', dict(effect=_E.OUTSIDE_CI), 30,
       ('Needs review · the incremental conversions estimate for your Holdback'
        ' campaign falls outside its confidence interval |')),
      ('anomaly', dict(efficiency=None, anomaly=True), 30,
       ('conversions | Suggested next step: Use these findings and confidence'
        ' intervals to inform future budget decisions and MMM calibration. ⚠'
        ' Observed spend anomaly; review')),
  )
  def test_banner(self, cell, test_days, expected):
    title, body = self.text.banner(
        [_cell(**cell)], 0.9, (test_days, 30), _APR_30
    )
    self.assertIn(expected, f'{title} | {body}')

  def test_banner_value_mode_and_empty(self):
    title, body = self.value.banner(
        [_cell(lift=9_000, efficiency=2.1)], 0.9, (30, 30), _APR_30
    )
    self.assertEqual(
        title,
        'Your Holdback campaign drove ~$9.0k incremental conversion value, at'
        ' 2.10 conversion value per $1',
    )
    # Spend per $1 of value is a ratio, like the iCPD: no currency.
    self.assertStartsWith(
        body,
        'Suggested next step: iCPD (2.10 per $1) is at or above your target'
        ' CpIC 1.00 (1.00 per $1).',
    )
    with self.assertRaises(ValueError):
      self.text.banner([], 0.9, (30, 30), _APR_30)

  def test_multicell_banner(self):
    text = report_text.AnalysisText(currency_symbol='€')
    cells = [
        _cell(label='Treatment 1', experiment_type=_GO_DARK, lift=170_814,
              efficiency=0.47, anomaly=True),
        _cell(label='Treatment 2', experiment_type=_HEAVY_UP, lift=181_676,
              efficiency=0.40),
    ]

    def banner(days=30, order=1):
      return ' | '.join(
          text.banner(cells[::order], 0.9, (days, 30), _APR_30)
      )

    self.assertStartsWith(
        banner(),
        'Treatment 1 ads drove ~170.8k incremental conversions, 0.470 iCPD;'
        ' Treatment 2 drove ~181.7k incremental conversions, 0.400 iCPD |'
        ' Suggested next step: Compare each cell’s incremental efficiency'
        ' against your targets',
    )
    self.assertIn('anomaly in Treatment 1; review', banner())
    # ' ads' follows the go-dark cell, not the first one.
    self.assertIn('iCPD; Treatment 1 ads drove', banner(order=-1))
    cells[1] = _cell(label='Treatment 2', effect=_E.INCONCLUSIVE, lift=-500)
    self.assertStartsWith(
        banner(14), 'Too early to call · Treatment 1 ads are driving ~170.8k'
        ' incremental conversions so far, 0.470 iCPD; Treatment 2: a decrease'
        ' of ~500 conversions so far |'
    )
    self.assertIn(
        'Treatment 2: no statistically significant incremental conversions |'
        ' Suggested next step: Use the confirmed cells’ results for budget'
        ' decisions and MMM calibration; treat the inconclusive cells’'
        ' confidence intervals as bounds.', banner()
    )
    cells[0] = _cell(label='Treatment 1', effect=_E.INCONCLUSIVE)
    self.assertIn('next step: Use each cell’s confidence interval', banner())
    cells[1] = _cell(label='Treatment 2', effect=_E.OUTSIDE_CI)
    self.assertStartsWith(
        banner(),
        'Needs review · Treatment 1: no statistically significant incremental'
        ' conversions; Treatment 2: estimate outside its confidence interval |'
        f' Suggested next step: {_REVIEW}',
    )
    cells[1] = _cell(label='Treatment 2', effect=_E.DECREASE, lift=-1_000)
    self.assertStartsWith(
        banner(),
        'Needs review · Treatment 1: no statistically significant incremental'
        ' conversions; Treatment 2: statistically significant decrease of'
        f' ~1.0k conversions | Suggested next step: {_REVIEW}',
    )

  @parameterized.named_parameters(
      ('lift', _E.LIFT, 30, 'A statistically significant lift in conversions.'),
      ('decrease', _E.DECREASE, 30,
       'A statistically significant decrease in conversions.'),
      ('outside_ci', _E.OUTSIDE_CI, 30,
       ('The estimate falls outside its confidence interval; review before'
        ' use.')),
      ('inconclusive', _E.INCONCLUSIVE, 30,
       'No statistically significant effect.'),
      ('mixed', _E.MIXED, 30,
       ('No statistically significant effect (the interval and the p-value'
        ' disagree).')),
      ('interim_lift', _E.LIFT, 14, 'Day 14 of 30: a significant lift so far.'),
      ('interim_none', _E.MIXED, 14,
       'Day 14 of 30: no significant lift so far.'),
      ('interim_inconclusive', _E.INCONCLUSIVE, 14,
       'Day 14 of 30: no significant lift so far.'),
  )
  def test_verdict_tile(self, effect, days, detail):
    self.assertEqual(
        self.text.verdict_tile(_cell(effect=effect), False, (days, 30)),
        ('Did it drive extra conversions?', detail),
    )

  def test_verdict_tile_variants(self):
    self.assertEqual(
        self.text.verdict_tile(_cell(anomaly=True), True, (30, 30)),
        ('Treatment: extra conversions?',
         ('A statistically significant lift in conversions. ⚠ Observed spend'
          ' anomaly (see below).')),
    )
    self.assertEqual(
        self.value.verdict_tile(_cell(), False, (30, 30)),
        ('Did it drive extra conversion value?',
         'A statistically significant lift in conversion value.'),
    )

  @parameterized.named_parameters(
      ('lift', {}, _LIFT,
       ('Treatment geos converted 921.4k against 888.1k expected without the'
        ' change: +33,270 incremental conversions (90% CI +12,242 to'
        ' +36,595).')),
      ('crosses_zero', dict(effect=_E.INCONCLUSIVE),
       api.Estimate(582, -300, 1_500, 1.0, 0.4),
       ('(90% CI −300 to +1,500); the interval includes zero, so the effect is'
        ' not statistically significant.')),
      ('decrease', dict(effect=_E.DECREASE),
       api.Estimate(-1_000, -1_100, -900, 100, 0.01),
       ('−1,000 incremental conversions (90% CI −1,100 to −900); the whole'
        ' interval is below zero (a significant decrease).')),
      ('mixed', dict(effect=_E.MIXED), api.Estimate(900, 100, 1_700, 1, 0.2),
       ('(90% CI +100 to +1,700); the interval excludes zero, but the p-value'
        ' is not significant.')),
      ('outside_ci', dict(effect=_E.OUTSIDE_CI),
       api.Estimate(3_000, 100, 1_700, 1, 0.01),
       '; the estimate falls outside its interval, so review it first.'),
      ('outside_ci_crossing_zero', dict(effect=_E.OUTSIDE_CI),
       api.Estimate(100, -500, 50, 1, 0.01),
       '; the estimate falls outside its interval, so review it first.'),
      ('unbounded', dict(effect=_E.INCONCLUSIVE),
       api.Estimate(100, -_INF, _INF, 1, 0.5),
       ('(90% CI: −∞ – ∞); the interval includes zero, so the effect is not'
        ' statistically significant.')),
      ('one_sided', {}, api.Estimate(33_270, 12_242, _INF, 1.0, 0.01),
       '+33,270 incremental conversions (90% CI: at least +12,242).'),
      ('go_dark', dict(experiment_type=_GO_DARK), _LIFT,
       'against 888.1k expected had ads kept running:'),
  )
  def test_totals_takeaway(self, cell, lift, expected):
    self.assertIn(expected, self.text.totals_takeaway(
        _cell(**cell), (921_386, 888_116), lift, 0.9))

  def test_totals_title_and_guide(self):
    self.assertEqual(self.text.totals_title('T1'), 'How many extra conversions'
                     ' did the campaign drive? — T1')
    self.assertIn(
        ' as expected had ads kept running (counterfactual)',
        self.text.totals_guide(_GO_DARK),
    )
    self.assertStartsWith(
        self.value.totals_title(), 'How much extra conversion value did'
    )
    self.assertStartsWith(
        self.value.totals_takeaway(_cell(), (9e5, 8e5), _LIFT, 0.9),
        'Treatment geos generated $900.0k against',
    )

  @parameterized.named_parameters(
      ('holdback', _HOLDBACK, (1.47, 0.01), None, (),
       ['Treatment daily spend rose +147% vs. pretest while control changed'
        ' +1%.']),
      ('go_dark', _GO_DARK, (-1.0, 0.001), -1.0, (),
       ['Treatment daily spend fell 100% vs. pretest while control stayed'
        ' flat (planned 100% reduction).']),
      ('heavy_up', _HEAVY_UP, (1.0, None), 1.0, (),
       ['Treatment daily spend changed +100% vs. pretest (planned +100%).']),
      ('go_dark_issue', _GO_DARK, (-0.91, 0.0), -1.0, ('Koblenz',),
       [('Treatment daily spend fell 91% overall, but some treatment geos kept'
         ' spending.'), '1 treatment geo kept spending: Koblenz.']),
      ('heavy_up_issues', _HEAVY_UP, (0.3, 0.0), None, tuple('ABCDEF'),
       [('Treatment daily spend changed +30% overall, but some treatment geos'
         ' did not increase spend.'),
        ('6 treatment geos did not increase spend: A, B, C, D, E, and 1'
         ' more.')]),
      ('no_pretest_issue', _HOLDBACK, (None, 0.0), None, ('Bonn',),
       ['Treatment geos had no pretest spend to compare against.',
        '1 treatment geo had no campaign spend: Bonn.']),
      ('rounds_to_zero', _HOLDBACK, (0.004, 0.0), -0.004, (),
       ['Treatment daily spend stayed flat vs. pretest while control stayed'
        ' flat (planned no change).']),
      ('rounds_to_zero_down', _HEAVY_UP, (-0.004, _NAN), _INF, (),
       ['Treatment daily spend stayed flat vs. pretest.']),
      ('heavy_up_fell', _HEAVY_UP, (-0.2, None), 1.0, (),
       ['Treatment daily spend changed −20% vs. pretest (planned +100%).']),
      ('no_control', _HOLDBACK, (0.5, None), None, (),
       ['Treatment daily spend rose +50% vs. pretest.']),
      ('inf_control', _HOLDBACK, (1.0, _INF), None, (),
       ['Treatment daily spend rose +100% vs. pretest.']),
      ('nan_treatment', _HOLDBACK, (_NAN, 0.0), None, (),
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

  def test_weekly_wording(self):
    weekly = report_text.AnalysisText(period_unit='week')
    self.assertEqual(
        weekly.execution_lines(_HOLDBACK, True, (0.5, None), None, ()),
        ['Treatment weekly spend rose +50% vs. pretest.'],
    )
    _, detail = weekly.verdict_tile(_cell(), False, (14, 28))
    self.assertEqual(detail, 'Week 2 of 4: a significant lift so far.')
    _, body = weekly.banner([_cell()], 0.9, (14, 28), _APR_30)
    self.assertIn('Results cover 2 of 4 planned test weeks', body)

  def test_execution_lines_no_spend(self):
    (line,) = self.text.execution_lines(
        _HOLDBACK, False, (None, None), None, ()
    )
    self.assertStartsWith(line, 'No spend data was passed')

  def test_density_wording(self):
    text = report_text.AnalysisText(currency_symbol='$', target_cpic=1.0)
    # Count mode compares the iCPD with the target iCPD 1 / target_cpic.
    self.assertEqual(
        [text.density_takeaway('icpd', estimate, 0.9) for estimate in (
            (1.2, 0.8, 1.5), (0.9996, 0.9, 1.2))],
        [('Point estimate: 1.200 (90% CI 0.800 to 1.500), at or above your'
          ' 1.000 target, but its interval reaches below it.'),
         # Near the target, as on the iCPD tile.
         ('Point estimate: 0.9996 (90% CI 0.900 to 1.200), below your 1.000'
          ' target.')],
    )
    # A small upper bound keeps its own digits, so the CI never inverts.
    self.assertEqual(
        [report_text.AnalysisText(is_value, '$', target_cpic=cpic)
         .density_takeaway('icpd', estimate, 0.9)
         for is_value, cpic, estimate in (
             (False, 100.0, (0.0004, 0.0002, 0.0006)),
             (True, 1.0, (0.004, 0.002, 0.006)))],
        [('Point estimate: 0.0004 (90% CI 0.0002 to 0.0006), below your 0.010'
          ' target.'),
         ('Point estimate: 0.004 (90% CI 0.002 to 0.006), below your 1.00'
          ' target.')],
    )
    self.assertEqual(
        report_text.AnalysisText(
            True, '$', target_cpic=0.3
        ).density_takeaway('icpd', (3.334, 3.333, 3.50), 0.9),
        'Point estimate: 3.3340 (90% CI 3.3330 to 3.5000), at or above your'
        ' 3.3333 target, but its interval reaches below it.',
    )
    self.assertEqual(
        (text.density_title('icpd'), text.density_x_title('icpd')),
        ('How many conversions did each unit of spend buy?',
         'Incremental conversions per $1 (iCPD)'),
    )
    self.assertEqual(
        text.density_takeaway('icpd', (2.7729, 1.0203, 3.0498), 0.9),
        'Point estimate: 2.773 (90% CI 1.020 to 3.050), at or above your 1.000'
        ' target even in the worst case.',
    )
    # One-sided: '∞', not 'inf'.
    self.assertEqual(
        text.density_takeaway('icpd', (0.5, 0.3, math.inf), 0.9),
        'Point estimate: 0.500 (90% CI 0.300 to ∞), below your 1.000 target.',
    )
    # As for the lift, an iCPD interval across zero confirms no effect.
    self.assertEqual(
        text.density_takeaway('icpd', (-1.1432, -2.9147, 0.6283), 0.9),
        'Point estimate: −1.143 (90% CI −2.915 to 0.628); the interval'
        ' includes zero, so no effect can be confirmed.',
    )
    self.assertEqual(
        text.density_takeaway('lift', (0.0008, -0.0228, 0.0046), 0.9),
        'Point estimate: +0.1% (90% CI −2.3% to +0.5%); the interval includes'
        ' zero, so no effect can be confirmed.',
    )
    self.assertEqual(
        text.density_takeaway('lift', (0.03, 0.02, 0.04), 0.9),
        'Point estimate: +3.0% (90% CI +2.0% to +4.0%).',
    )
    self.assertEqual(
        text.density_takeaway('icpd', (5.0, 0.3, 0.7), 0.9),
        'Point estimate: 5.000, outside its 90% CI (0.300 to 0.700), so review'
        ' it first.',
    )
    value = report_text.AnalysisText(True, '$', target_cpic=0.5)
    self.assertEqual(
        (value.density_title('icpd'), value.density_x_title('icpd')),
        ('What did each unit of spend return?',
         'Incremental conversion value per $1 (iCPD)'),
    )
    # Value mode: the same iCPD, against the target iCPD 2.00.
    self.assertEqual(
        [value.density_takeaway('icpd', estimate, 0.9) for estimate in (
            (2.773, 1.02, 3.05), (2.773, 2.1, 3.05), (1.5, 1.02, 3.05))],
        [('Point estimate: 2.77 (90% CI 1.02 to 3.05), at or above your 2.00'
          ' target, but its interval reaches below it.'),
         ('Point estimate: 2.77 (90% CI 2.10 to 3.05), at or above your 2.00'
          ' target even in the worst case.'),
         'Point estimate: 1.50 (90% CI 1.02 to 3.05), below your 2.00 target.'],
    )
    # No target verdict when the value-mode iCPD interval includes zero.
    self.assertEqual(
        value.density_takeaway('icpd', (0.4, -0.3, 1.1), 0.9),
        'Point estimate: 0.40 (90% CI −0.30 to 1.10); the interval includes'
        ' zero, so no effect can be confirmed.',
    )
    self.assertEqual(
        report_text.AnalysisText(True).density_takeaway(
            'icpd', (2.773, 1.02, 3.05), 0.9),
        'Point estimate: 2.77 (90% CI 1.02 to 3.05).',
    )
    # Within report_data's 1e-6 relative tolerance: not flagged.
    self.assertNotIn(
        'outside', text.density_takeaway('lift', (1.0000005, 0.5, 1.0), 0.9)
    )
    self.assertIn(
        'green dashed: your target iCPD (1 ÷ target CpIC).',
        value.density_guide('icpd', 0.9),
    )
    self.assertIn(
        'shaded on the illustrative charts',
        report_text.DETAILS_INTRO.format(0.9),
    )
    self.assertEqual(
        report_text.AnalysisText().density_x_title('icpd'),
        'Incremental conversions per unit spend (iCPD)',
    )

  @parameterized.parameters(
      ('lift', 'grey dashed: zero.'),
      ('icpd', 'green dashed: your target iCPD (1 ÷ target CpIC).'),
  )
  def test_density_guide(self, kind, expected):
    text = report_text.AnalysisText(currency_symbol='$', target_cpic=1.0)
    guide = text.density_guide(kind, 0.9)
    self.assertIn(expected, guide)
    self.assertIn('Illustrative curve', guide)
    self.assertIn('not an exact distribution', guide)
    self.assertNotIn('likely values', guide.lower())
    self.assertIn('shaded: its 90% CI', guide)
    self.assertNotIn('iCPA', guide)

  def test_density_guide_without_target_and_bad_kind(self):
    text = report_text.AnalysisText()
    self.assertEndsWith(text.density_guide('icpd', 0.9), 'grey dashed: zero.')
    for method in (text.density_title, text.density_x_title):
      for kind in ('roas', 'icpa'):
        with self.assertRaises(ValueError):
          method(cast(Any, kind))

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
    self.assertEqual(
        self.value.equation(_HOLDBACK, (9e5, 8e5), estimate, 0.9),
        '$900.0k Observed in treatment geos − $800.0k Counterfactual'
        ' (expected) = $33.3k Incremental · 90% CI [$12.2k, $36.6k]',
    )
    one_sided = api.Estimate(33_270, 12_242, math.inf, 1.0, 0.01)
    self.assertEndsWith(
        self.text.equation(_HOLDBACK, (921_386, math.nan), one_sided, 0.9),
        '= 33.3k Incremental · 90% CI [12.2k, ∞]',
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
         '= 100 incremental conversions (MDE) × $2.00 CpIC'),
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
        'Treatment 1: −$4.0k (−100%) · Treatment 2: +$3.0k (+50%)',
    )

  @parameterized.named_parameters(
      ('daily', 30, False, '30 days'),
      ('weekly_plural', 28, True, '4 weeks'),
      ('weekly_singular', 7, True, '1 week'),
  )
  def test_spend_tile_bau_duration_units(self, days, is_weekly, expected_dur):
    tile = report_text.DesignText('$').spend_tile(
        changes=[('Treatment', _GO_DARK, -5000.0, -0.5)],
        total_spend=5000.0,
        budget=None,
        meets_budget=None,
        bau=10_000.0,
        days=days,
        mde_spend=None,
        is_weekly=is_weekly,
    )
    self.assertEqual(
        tile.formula,
        f'= $10.0k BAU spend in treatment geos over {expected_dur} × 50%',
    )

  @parameterized.named_parameters(
      ('holdback_daily', [('T', _HOLDBACK, 8000.0, None)], 30, False,
       ('It needs about $8.0k of campaign spend in the treatment geos over the'
        ' 30-day test.')),
      ('holdback_weekly', [('T', _HOLDBACK, 8000.0, None)], 28, True,
       ('It needs about $8.0k of campaign spend in the treatment geos over the'
        ' 4-week test.')),
      ('go_dark_daily', [('T', _GO_DARK, -5000.0, -0.5)], 30, False,
       ('It pauses $5.0k of spend in the treatment geos (50% of their BAU'
        ' spend) over the 30-day test.')),
      ('go_dark_weekly', [('T', _GO_DARK, -5000.0, -0.5)], 28, True,
       ('It pauses $5.0k of spend in the treatment geos (50% of their BAU'
        ' spend) over the 4-week test.')),
      ('heavy_up_daily', [('T', _HEAVY_UP, 2000.0, None)], 30, False,
       ('It adds +$2.0k of extra spend in the treatment geos over the 30-day'
        ' test.')),
      ('heavy_up_weekly', [('T', _HEAVY_UP, 2000.0, None)], 28, True,
       ('It adds +$2.0k of extra spend in the treatment geos over the 4-week'
        ' test.')),
      ('multi_daily', [('Treatment 1 · x', _GO_DARK, -5000.0, None),
                       ('Treatment 2 · y', _HOLDBACK, 1000.0, None)], 30, False,
       ('Spend over the 30-day test: Treatment 1 pauses $5.0k of spend in its'
        ' geos; Treatment 2 needs about $1.0k of campaign spend in its geos.')),
      ('multi_weekly', [('Treatment 1 · x', _GO_DARK, -5000.0, None),
                        ('Treatment 2 · y', _HOLDBACK, 1000.0, None)], 28, True,
       ('Spend over the 4-week test: Treatment 1 pauses $5.0k of spend in its'
        ' geos; Treatment 2 needs about $1.0k of campaign spend in its geos.')),
      ('empty', [], 30, False, 'Spend over the 30-day test: .'),
  )
  def test_spend_sentence(self, changes, days, is_weekly, expected):
    self.assertEqual(
        report_text.DesignText('$').spend_sentence(
            changes, 8000.0, 'Campaign spend', days, is_weekly=is_weekly
        ),
        expected,
    )

  @parameterized.named_parameters(
      ('budget', 5000.0, True, True, 'Spending your $5.0k budget goal'),
      ('target', None, True, True, 'costs your target CpIC of $2.00'),
      ('no_target', None, False, False, 'At the planned spend and a CpIC of'),
      ('budget_no_holdback', 5000.0, False, True, 'your target CpIC'),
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
      ('target', False, True, '60% chance at your target CpIC'),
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

  @parameterized.named_parameters(
      ('daily', [('T', 0.04)], 120.0, 30, False,
       '≈ 120 incremental conversions over 30 days'),
      ('weekly_plural', [('T', 0.04)], 120.0, 28, True,
       '≈ 120 incremental conversions over 4 weeks'),
      ('weekly_singular', [('T', 0.04)], 120.0, 7, True,
       '≈ 120 incremental conversions over 1 week'),
      ('multi_cell', [('T1 · a', 0.04), ('T2 · b', 0.05)], 0.0, 28, True,
       'T1: 4.0% · T2: 5.0%'),
  )
  def test_mde_formula(self, cell_mdes, mde_abs, days, is_weekly, expected):
    self.assertEqual(
        report_text.mde_formula(
            cell_mdes, mde_abs, days, is_weekly=is_weekly
        ),
        expected,
    )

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
    self.assertEqual(report_text.change_percent(-0.5, signed=True), '−50%')


class DesignCardCopyTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('high', 0.8, 'high'),
      ('high_within_tol', 0.8 - 2e-16, 'high'),
      ('high_at_tol', 0.8 - 1e-9, 'high'),
      ('below_high_clamped', 0.79996, 'medium'),
      ('just_below_high', 0.7999, 'medium'),
      ('medium_lower_bound', 0.5, 'medium'),
      ('medium_within_tol', 0.5 - 2e-16, 'medium'),
      ('medium_at_tol', 0.5 - 1e-9, 'medium'),
      ('below_medium_clamped', 0.49996, 'low'),
      ('just_below_medium', 0.4999, 'low'),
  )
  def test_chance_tier(self, chance, expected):
    self.assertEqual(report_text.chance_tier(chance), expected)

  def test_chance_cell_and_launch_plan_band_consistency(self):
    expected_cells = (
        (0.4999, 'Low · 49.99%'),
        (0.49996, 'Low · 49.99%'),
        (0.5 - 2e-16, 'Medium · 50%'),
        (0.5, 'Medium · 50%'),
        (0.7999, 'Medium · 79.99%'),
        (0.79996, 'Medium · 79.99%'),
        (0.8 - 2e-16, 'High · 80%'),
        (0.8, 'High · 80%'),
    )
    for chance, expected in expected_cells:
      cell = report_text.chance_cell(chance)
      self.assertEqual(cell, expected)
      self.assertNotIn('Medium · 80.00%', cell)
      self.assertNotIn('Low · 50.00%', cell)

    actions = [('Treatment', api.ExperimentType.HOLDBACK, 6, 12_000.0, None)]
    within_tol_steps = report_text.launch_plan_steps(
        cell_actions=actions, n_control=14, duration_days=30,
        chance=0.8 - 2e-16, currency_symbol='$',
    )
    self.assertFalse(
        any('relaxing your statistical thresholds' in s
            for s in within_tol_steps)
    )
    below_tol_steps = report_text.launch_plan_steps(
        cell_actions=actions, n_control=14, duration_days=30,
        chance=0.79996, currency_symbol='$',
    )
    self.assertTrue(
        any('relaxing your statistical thresholds' in s
            for s in below_tol_steps)
    )
    nan_steps = report_text.launch_plan_steps(
        cell_actions=actions, n_control=14, duration_days=30,
        chance=float('nan'), currency_symbol='$',
    )
    self.assertFalse(
        any('relaxing your statistical thresholds' in s for s in nan_steps)
    )

  @parameterized.named_parameters(
      ('nan', float('nan')),
      ('inf', float('inf')),
      ('neg_inf', float('-inf')),
  )
  def test_chance_tier_rejects_non_finite(self, chance):
    with self.assertRaisesRegex(ValueError, 'chance must be finite'):
      report_text.chance_tier(chance)

  @parameterized.named_parameters(
      ('daily_plural', 30, False, '30 days'),
      ('daily_singular', 1, False, '1 day'),
      ('weekly_plural', 28, True, '4 weeks'),
      ('weekly_singular', 7, True, '1 week'),
  )
  def test_duration_label(self, days, is_weekly, expected):
    self.assertEqual(
        report_text.duration_label(days, is_weekly=is_weekly), expected
    )

  @parameterized.named_parameters(
      ('holdback', api.ExperimentType.HOLDBACK, 'Campaign spend', 'Holdback:'),
      ('go_dark', api.ExperimentType.GO_DARK, 'Paused spend', 'Go-dark:'),
      ('heavy_up', api.ExperimentType.HEAVY_UP, 'Extra spend', 'Heavy-up:'),
      ('multi_cell', None, 'Incremental spend', 'Multi-cell:'),
  )
  def test_spend_definition(self, exp_type, expected_title, expected_prefix):
    title, body = report_text.spend_definition(exp_type)
    self.assertEqual(title, expected_title)
    self.assertStartsWith(body, expected_prefix)

  def test_spend_definition_multi_cell_with_go_dark(self):
    title, body = report_text.spend_definition(None, has_go_dark=True)
    self.assertEqual(title, 'Spend changed')
    self.assertStartsWith(body, 'Multi-cell:')

  def test_method_summary(self):
    self.assertEqual(
        report_text.method_summary(
            api.Methodology.TBR, api.GeoAssignmentRule.STRATIFIED_SAMPLING
        ),
        'TBR · Stratified sampling',
    )

  def test_schedule_takeaway_dated_and_undated(self):
    pretest = (datetime.date(2020, 1, 1), datetime.date(2020, 3, 31))
    dated = report_text.schedule_takeaway(
        duration_days=30,
        ramp_days=5,
        cooldown_days=7,
        pretest=pretest,
        start=datetime.date(2020, 4, 1),
    )
    self.assertEqual(
        dated,
        '\n'.join([
            'Ramp-up: Wed, Apr 1 – Sun, Apr 5, 2020 (5 days)',
            'Main test: Mon, Apr 6 – Thu, Apr 30, 2020 (25 days)',
            'Cooldown: Fri, May 1 – Thu, May 7, 2020 (7 days)',
            'Pretest data: Jan 1 – Mar 31, 2020',
        ]),
    )

    cross_year = report_text.schedule_takeaway(
        duration_days=30,
        start=datetime.date(2021, 12, 20),
    )
    self.assertEqual(
        cross_year,
        'Test: Mon, Dec 20, 2021 – Tue, Jan 18, 2022 (30 days)',
    )

    undated = report_text.schedule_takeaway(
        duration_days=28,
        cooldown_days=7,
        pretest=pretest,
        is_weekly=True,
    )
    self.assertIn('Test: 4 weeks; cooldown: 7 days.', undated)
    self.assertIn('Pass test_start to plot the dated launch calendar.', undated)

  def test_goals_chip_value_and_national_budget_note(self):
    self.assertEqual(
        report_text.goals_chip_value(
            target_mde=0.025,
            target_budget=12_000.0,
            target_cpic=1.0,
            currency_symbol='$',
        ),
        'MDE ≤ 2.5%, budget ≤ $12.0k, target CpIC $1.00',
    )
    self.assertEqual(
        report_text.goals_chip_value(
            target_mde=None, target_budget=None, target_cpic=None
        ),
        '',
    )
    note = report_text.national_budget_note(12_000.0, 3_600.0, 0.3, 0.26, '$')
    self.assertIn('$12.0k were a national budget', note)
    self.assertIn('$3.6k would run in the treatment geos (30%', note)
    self.assertIn('26% chance of a conclusive result', note)

  def test_overview_and_launch_plan_steps(self):
    p1, p2 = report_text.how_test_isolates(54, 149, 0.3, 30)
    self.assertIn('54 regions, 30% of baseline volume', p1)
    self.assertIn('over the 30-day test window', p2)

    no_share_p1, no_share_p2 = report_text.how_test_isolates(1, 1, None, 0)
    self.assertIn('(1 region) and control (1 region)', no_share_p1)
    self.assertIn('during the test window', no_share_p2)

    nan_share_p1, weekly_p2 = report_text.how_test_isolates(
        2, 4, float('nan'), 28, is_weekly=True
    )
    self.assertIn('(2 regions) and control (4 regions)', nan_share_p1)
    self.assertNotIn('n/a', nan_share_p1)
    self.assertIn('over the 4-week test window', weekly_p2)

    steps = report_text.launch_plan_steps(
        cell_actions=[
            (
                'Treatment 1 · ads paused',
                api.ExperimentType.GO_DARK,
                10,
                -5000.0,
                -1.0,
            ),
            (
                'Treatment 2 · spend increased',
                api.ExperimentType.HEAVY_UP,
                10,
                4000.0,
                0.5,
            ),
            (
                'Treatment 3 · campaign on',
                api.ExperimentType.HOLDBACK,
                10,
                6000.0,
                None,
            ),
        ],
        n_control=20,
        duration_days=30,
        ramp_days=5,
        cooldown_days=7,
        start=datetime.date(2020, 4, 1),
        chance=0.6,
        currency_symbol='€',
    )
    self.assertLen(steps, 6)
    self.assertIn('Treatment 1: Pause campaign spend', steps[0])
    self.assertIn('Treatment 2: Increase campaign spend', steps[1])
    self.assertIn(
        'Treatment 3: Deliver the campaign in the 10 treatment regions',
        steps[2],
    )
    self.assertNotIn('only', steps[2])
    self.assertIn(
        '30 days, including a 5-day ramp-up to Sun, Apr 5, 2020', steps[3]
    )
    self.assertIn('followed by a 7-day cooldown to Thu, May 7, 2020', steps[3])
    self.assertIn('Hold the regional split steady', steps[3])
    self.assertIn(
        'return all regions to business-as-usual for the cooldown', steps[3]
    )
    self.assertIn('relaxing your statistical thresholds', steps[4])
    self.assertIn('review the post-test analysis readout', steps[5])

    undated = report_text.launch_plan_steps(
        cell_actions=[
            ('Treatment', api.ExperimentType.HOLDBACK, 6, 12_000.0, None)
        ],
        n_control=14,
        duration_days=28,
        ramp_days=4,
        cooldown_days=7,
        chance=0.8,
        currency_symbol='$',
        is_weekly=True,
    )
    self.assertLen(undated, 3)
    self.assertIn(
        'Deliver the campaign only in the 6 treatment regions (about $12.0k'
        ' planned spend) and hold back the 14 control regions.',
        undated[0],
    )
    self.assertIn(
        'Run the 4-week test window, including a 4-day ramp-up, followed by a'
        ' 7-day cooldown.',
        undated[1],
    )
    self.assertIn('review the post-test analysis readout', undated[2])

    plain = report_text.launch_plan_steps(
        cell_actions=[
            (
                'Treatment 1 · ads paused',
                api.ExperimentType.GO_DARK,
                5,
                -3_000.0,
                None,
            ),
            (
                'Treatment 2 · spend increased',
                api.ExperimentType.HEAVY_UP,
                5,
                2_000.0,
                None,
            ),
        ],
        n_control=10,
        duration_days=14,
        start=datetime.date(2020, 4, 1),
    )
    self.assertNotIn('of BAU', plain[0])
    self.assertNotIn(' by ', plain[1])
    self.assertNotIn('ramp-up', plain[2])
    self.assertNotIn('cooldown', plain[2])

    no_duration = report_text.launch_plan_steps(
        cell_actions=[
            ('Treatment', api.ExperimentType.HOLDBACK, 1, 5_000.0, None)
        ],
        n_control=1,
        duration_days=0,
        start=datetime.date(2020, 4, 1),
    )
    self.assertStartsWith(no_duration[1], 'Run the test window. Hold')
    self.assertNotIn('cooldown', no_duration[1])

  def test_market_spend_check_and_custom_readout_step(self):
    text = report_text.DesignText(currency_symbol='€')
    self.assertEqual(
        text.market_spend_check(
            [('Treatment', api.ExperimentType.HEAVY_UP, 14_400.0, 0.34)],
            market_bau=147_700.0,
            days=30,
        ),
        'The whole market spends about €147.7k over 30 days at its recent'
        ' pace. Extra spend of €14.4k is 10% of it.',
    )
    self.assertEqual(
        text.market_spend_check(
            [
                (
                    'Treatment 1 · ads paused',
                    api.ExperimentType.GO_DARK,
                    -74_800.0,
                    -1.0,
                ),
                (
                    'Treatment 2 · spend increased',
                    api.ExperimentType.HEAVY_UP,
                    74_700.0,
                    1.0,
                ),
            ],
            market_bau=1_100_000.0,
            days=28,
            is_weekly=True,
        ),
        'The whole market spends about €1.1M over 4 weeks at its recent pace.'
        ' Treatment 1 paused spend of €74.8k is 7% of it; Treatment 2 extra'
        ' spend of €74.7k is 7% of it.',
    )
    self.assertEqual(
        text.market_spend_check(
            [
                (
                    'Treatment 1 · ads on',
                    api.ExperimentType.HOLDBACK,
                    9_000.0,
                    None,
                ),
                (
                    'Treatment 2 · spend increased',
                    api.ExperimentType.HEAVY_UP,
                    14_400.0,
                    0.34,
                ),
            ],
            market_bau=147_700.0,
            days=30,
        ),
        'The whole market spends about €147.7k over 30 days at its recent'
        ' pace. Treatment 2 extra spend of €14.4k is 10% of it.',
    )
    self.assertEqual(
        text.market_spend_check(
            [('Treatment', api.ExperimentType.HOLDBACK, 9_000.0, None)],
            market_bau=147_700.0,
            days=30,
        ),
        'The whole market spends about €147.7k over 30 days at its recent'
        ' pace.',
    )
    for bad_bau in (0.0, -10.0, float('nan'), float('inf'), float('-inf')):
      with self.assertRaisesRegex(ValueError, 'market_bau'):
        text.market_spend_check([], market_bau=bad_bau, days=30)
    steps = report_text.launch_plan_steps(
        cell_actions=[
            ('Treatment', api.ExperimentType.HOLDBACK, 2, 5_000.0, None)
        ],
        n_control=4,
        duration_days=14,
        readout_step="Then run analyze() with test_start='2020-04-01'.",
    )
    self.assertEqual(
        steps[-1], "Then run analyze() with test_start='2020-04-01'."
    )
    no_readout = report_text.launch_plan_steps(
        cell_actions=[
            ('Treatment', api.ExperimentType.HOLDBACK, 2, 5_000.0, None)
        ],
        n_control=4,
        duration_days=14,
        readout_step='',
    )
    self.assertEqual(no_readout, steps[:-1])

  def test_candidate_details_copy_helpers(self):
    text = report_text.DesignText(currency_symbol='€')
    self.assertEqual(
        text.candidate_spend_cell(
            [('Treatment', api.ExperimentType.HOLDBACK, 8_900.0, None)],
            total_spend=8_900.0,
        ),
        '€8.9k',
    )
    self.assertEqual(
        text.candidate_spend_cell(
            [('Treatment', api.ExperimentType.HEAVY_UP, 14_400.0, 0.34)],
            total_spend=14_400.0,
        ),
        '+€14.4k (+34%)',
    )
    self.assertEqual(
        text.candidate_spend_cell(
            [
                (
                    'Treatment 1 · ads paused',
                    api.ExperimentType.GO_DARK,
                    -74_800.0,
                    -1.0,
                ),
                (
                    'Treatment 2 · spend increased',
                    api.ExperimentType.HEAVY_UP,
                    74_700.0,
                    1.0,
                ),
            ],
            total_spend=149_500.0,
        ),
        '−€74.8k (−100%) · +€74.7k (+100%)',
    )
    self.assertEqual(
        text.candidate_spend_cell(
            [('Treatment', api.ExperimentType.GO_DARK, 10_000.0, -1.0)],
            total_spend=10_000.0,
        ),
        '−€10.0k (−100%)',
    )
    self.assertEqual(
        text.candidate_spend_cell(
            [('Treatment', api.ExperimentType.HEAVY_UP, 0.0, None)],
            total_spend=0.0,
        ),
        '€0',
    )
    self.assertEqual(
        text.candidate_spend_cell(
            [('Treatment', api.ExperimentType.HEAVY_UP, float('nan'), None)],
            total_spend=0.0,
        ),
        'n/a',
    )
    self.assertEqual(
        text.candidate_spend_cell([], total_spend=8_900.0), '€8.9k'
    )
    self.assertIn(
        'Pick another option below',
        report_text.roster_note('Option 1 (Recommended)', 1),
    )
    self.assertIn(
        'recommended design is Option 1',
        report_text.roster_note('Option 2', 2),
    )
    self.assertEqual(
        report_text.roster_title('Option 1 (Recommended)'),
        'Geo roster of Option 1 (Recommended)',
    )
    self.assertEqual(report_text.chance_cell(0.96), 'High · 96%')
    self.assertEqual(report_text.chance_cell(0.796), 'Medium · 79.6%')
    self.assertEqual(report_text.chance_cell(None), 'n/a')
    self.assertEqual(report_text.chance_cell(float('nan')), 'n/a')
    self.assertEqual(report_text.chance_cell(float('inf')), 'n/a')
    self.assertEqual(report_text.candidate_goals_status(None, None, None), '')
    self.assertEqual(
        report_text.candidate_goals_status(True, True, None), 'Meets goals'
    )
    self.assertEqual(
        report_text.candidate_goals_status(False, True, False),
        'Misses MDE & CpIC',
    )
    desc_full = report_text.candidates_table_description(
        has_chance=True, has_targeting=True
    )
    self.assertIn('Chance:', desc_full)
    self.assertIn('Copy design ID:', desc_full)
    self.assertIn('Geos CSV:', desc_full)
    self.assertIn('Targeting CSV:', desc_full)
    self.assertIn('filter by group', desc_full)
    desc_chance_only = report_text.candidates_table_description(
        has_chance=True, has_targeting=False
    )
    self.assertIn('Chance:', desc_chance_only)
    self.assertNotIn('Targeting CSV:', desc_chance_only)
    desc_minimal = report_text.candidates_table_description(
        has_chance=False, has_targeting=False
    )
    self.assertNotIn('Chance:', desc_minimal)
    self.assertIn('Copy design ID:', desc_minimal)
    self.assertIn('Geos CSV:', desc_minimal)
    self.assertNotIn('Targeting CSV:', desc_minimal)

  def test_executive_visuals_copy_helpers(self):
    self.assertEqual(
        report_text.sensitivity_takeaway(0.0126, 0.8, 0.025, True),
        'Reliably confirms lifts of 1.3% or larger (80% chance), meeting your'
        ' 2.5% sensitivity goal.',
    )
    self.assertEqual(
        report_text.sensitivity_takeaway(0.025, 0.8, 0.025),
        'Reliably confirms lifts of 2.5% or larger (80% chance), meeting your'
        ' 2.5% sensitivity goal.',
    )
    self.assertEqual(
        report_text.sensitivity_takeaway(0.01, 0.8, 0.025, meets_mde=False),
        'Reliably confirms lifts of 1.0% or larger (80% chance), missing your'
        ' 2.5% sensitivity goal.',
    )
    self.assertEqual(
        report_text.sensitivity_takeaway(0.032, 0.8, 0.025),
        'Reliably confirms lifts of 3.2% or larger (80% chance), missing your'
        ' 2.5% sensitivity goal.',
    )
    self.assertEqual(
        report_text.sensitivity_takeaway(0.0254, 0.8, 0.025),
        'Reliably confirms lifts of 2.54% or larger (80% chance), missing your'
        ' 2.50% sensitivity goal.',
    )
    for invalid_goal in (float('inf'), 0.0, -0.05):
      self.assertEqual(
          report_text.sensitivity_takeaway(0.02, 0.85, invalid_goal),
          'Reliably confirms lifts of 2.0% or larger (85% chance).',
      )
    self.assertEqual(
        report_text.sensitivity_takeaway(0.02, 0.85),
        'Reliably confirms lifts of 2.0% or larger (85% chance).',
    )
    self.assertEqual(
        report_text.sensitivity_reading_guide(0.0126, 0.8),
        'The blue curve shows how likely this geo test is to confirm a true'
        ' campaign lift of each size. Once the lift reaches 1.3% or higher'
        ' (inside the green ≥ 80% zone), the test is well-powered to separate'
        ' ad impact from everyday market variation.',
    )
    self.assertIn(
        'Once the lift reaches 2.54% or higher',
        report_text.sensitivity_reading_guide(0.0254, 0.8, 0.025),
    )
    self.assertIn(
        'Once the lift reaches 2.5% or higher',
        report_text.sensitivity_reading_guide(
            0.0254, 0.8, 0.025, meets_mde=True
        ),
    )
    self.assertTrue(
        report_text.geo_map_reading_guide().endswith(
            'Hover a geo for its group and pretest conversions.'
        )
    )
    self.assertTrue(
        report_text.geo_map_reading_guide(has_pretest_data=False).endswith(
            'Hover a geo for its group.'
        )
    )


class AnalysisTextTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('positive', 918.2, 0, '+918', '+$918'),
      ('negative', -42.6, 0, '−43', '−$43'),
      ('zero', 0.0, 0, '0', '$0'),
      ('near_zero', 0.01, 0, '0', '$0'),
      ('neg_near_zero', -0.01, 0, '0', '$0'),
      ('decimals', 12.34, 1, '+12.3', '+$12.3'),
  )
  def test_format_number_and_money_signed(
      self, value: float, digits: int, expected_num: str, expected_money: str
  ):
    self.assertEqual(
        report_text.format_number(value, digits, signed=True), expected_num
    )
    self.assertEqual(
        report_text.format_money(value, '$', digits, signed=True),
        expected_money,
    )

  def test_fit_and_gap_titles(self):
    self.assertEqual(
        report_text.fit_title(_HOLDBACK),
        'Did treatment geos beat the expected trend after launch?',
    )
    self.assertEqual(
        report_text.fit_title(_HEAVY_UP),
        'Did treatment geos beat the expected trend after launch?',
    )
    self.assertEqual(
        report_text.fit_title(_GO_DARK),
        'Did treatment geos fall below the expected trend once ads paused?',
    )
    self.assertEqual(
        report_text.gap_title('day'), 'How big was the daily gap?'
    )
    self.assertEqual(
        report_text.gap_title('week'), 'How big was the weekly gap?'
    )

  @parameterized.named_parameters(
      ('daily_with_ci', report_text.AnalysisText(),
       (32_500.0, 10_300.0, 44_900.0), 1_500.0, (30, 7),
       'May 1 – May 7, 2020',
       ('~32.5k extra conversions', '30-day test (90% CI: 10.3k – 44.9k)',
        '~1.5k delayed conversions', '7-day cooldown (May 1 – May 7, 2020)'),
       ()),
      ('missing_ci_omits_interval', report_text.AnalysisText(),
       (32_500.0, None, float('inf')), 1_500.0, (30, 7), 'May 1 – May 7, 2020',
       ('~32.5k extra conversions during the 30-day test and ~1.5k',),
       ('CI:',)),
      ('one_sided_pos_inf_ci', report_text.AnalysisText(),
       (32_500.0, 10_300.0, float('inf')), 1_500.0, (30, 7),
       'May 1 – May 7, 2020', ('90% CI: 10.3k – ∞',), ()),
      ('one_sided_neg_inf_ci', report_text.AnalysisText(),
       (32_500.0, float('-inf'), 44_900.0), 1_500.0, (30, 7),
       'May 1 – May 7, 2020', ('90% CI: −∞ – 44.9k',), ()),
      ('negative_cooldown', report_text.AnalysisText(),
       (32_500.0, None, None), -1_500.0, (30, 7), 'May 1 – May 7, 2020',
       ('during the 30-day test and ~1.5k fewer conversions in the 7-day'
        ' cooldown (May 1 – May 7, 2020).',),
       ('~−', 'delayed', 'pull-forward')),
      ('negative_test_effect_reads_decrease', report_text.AnalysisText(),
       (-500.0, -900.0, -100.0), 9.0, (30, 7), 'May 1 – May 7, 2020',
       ('Includes a decrease of ~500 conversions during the 30-day test (90%'
        ' CI: −900 – −100) and ~9 delayed conversions captured in the 7-day'
        ' cooldown',),
       ('about −',)),
      ('negative_value_mode', report_text.AnalysisText(True, '$'),
       (-500.0, None, None), -409.0, (30, 7), 'May 1 – May 7, 2020',
       ('a decrease of ~$500 conversion value',
        '~$409 less conversion value in the 7-day cooldown'),
       ('−$', 'fewer')),
      ('negative_zero_rounded', report_text.AnalysisText(),
       (-0.4, None, None), -0.4, (30, 7), 'May 1 – May 7, 2020',
       ('~0 extra conversions', '~0 delayed conversions'),
       ('decrease', 'fewer', '~-')),
      ('weekly', report_text.AnalysisText(period_unit='week'),
       (300.0, None, None), 50.0, (3, 1), 'Apr 20 – Apr 26, 2020',
       ('~300 extra conversions', '3-week test', '1-week cooldown'), ()),
      ('value_mode',
       report_text.AnalysisText(response_is_value=True, currency_symbol='$'),
       (32_500.0, 10_300.0, 44_900.0), 1_500.0, (30, 7), 'May 1 – May 7, 2020',
       ('~$32.5k extra conversion value', '90% CI: $10.3k – $44.9k',
        '~$1.5k delayed conversion value'),
       ()),
  )
  def test_cooldown_note(
      self,
      text: report_text.AnalysisText,
      test_effect: tuple[float, float | None, float | None],
      cooldown_effect: float,
      periods: tuple[int, int],
      dates: str,
      present: tuple[str, ...],
      absent: tuple[str, ...],
  ):
    note = text.cooldown_note(test_effect, cooldown_effect, periods, dates, 0.9)
    for snippet in present:
      self.assertIn(snippet, note)
    for snippet in absent:
      self.assertNotIn(snippet, note)

  @parameterized.named_parameters(
      ('daily_cooldown_and_spend', report_text.AnalysisText(), True, True,
       ('Note A.',),
       ('Shaded days after the planned test end (Cooldown)', 'Note A.',
        'observed daily spend'),
       ()),
      ('daily_plain', report_text.AnalysisText(), False, False, (),
       ('observed conversions',), ('Cooldown', 'spend pacing')),
      ('weekly_cooldown_and_spend',
       report_text.AnalysisText(period_unit='week'), True, True, (),
       ('Shaded weeks after the planned test end (Cooldown)',
        'observed weekly spend'),
       ()),
  )
  def test_counterfactual_intro(
      self,
      text: report_text.AnalysisText,
      cooldown: bool,
      has_spend: bool,
      cooldown_notes: tuple[str, ...],
      present: tuple[str, ...],
      absent: tuple[str, ...],
  ):
    intro = text.counterfactual_intro(
        cooldown=cooldown, has_spend=has_spend, cooldown_notes=cooldown_notes
    )
    for snippet in present:
      self.assertIn(snippet, intro)
    for snippet in absent:
      self.assertNotIn(snippet, intro)

  @parameterized.named_parameters(
      ('holdback_daily', report_text.AnalysisText(), _HOLDBACK,
       917_553.0, 883_600.0, 37,
       ('37 analysed days',
        'treatment geos converted +3.8% versus the counterfactual',
        'expected without the change', '+33,953 conversions')),
      ('go_dark_daily', report_text.AnalysisText(), _GO_DARK,
       85_660.0, 256_474.0, 30,
       ('30 analysed days',
        'treatment geos converted −66.6% versus the counterfactual',
        'expected had ads kept running', '+170,814 conversions')),
      ('zero_counterfactual', report_text.AnalysisText(), _HOLDBACK,
       100.0, 0.0, 10,
       ('observed conversions were 100 versus counterfactual 0',
        '+100 conversions')),
      ('value_mode',
       report_text.AnalysisText(response_is_value=True, currency_symbol='$'),
       _HOLDBACK, 1_500.0, 1_000.0, 30,
       ('treatment-geo conversion value was +50.0% versus the counterfactual',
        '+$500 conversion value')),
      ('value_mode_go_dark',
       report_text.AnalysisText(response_is_value=True, currency_symbol='$'),
       _GO_DARK, 750.0, 1_000.0, 30,
       ('treatment-geo conversion value was −25.0% versus the counterfactual',
        'expected had ads kept running', '+$250 conversion value')),
      ('value_mode_zero_counterfactual',
       report_text.AnalysisText(response_is_value=True, currency_symbol='$'),
       _HOLDBACK, 100.0, 0.0, 10,
       ('observed conversion value was $100 versus counterfactual $0',
        '+$100 conversion value')),
      ('weekly', report_text.AnalysisText(period_unit='week'), _HOLDBACK,
       1_100.0, 1_000.0, 4,
       ('4 analysed weeks',
        'treatment geos converted +10.0% versus the counterfactual',
        '+100 conversions')),
      ('singular_day', report_text.AnalysisText(), _HOLDBACK,
       110.0, 100.0, 1, ('1 analysed day',)),
  )
  def test_fit_takeaway(
      self,
      text: report_text.AnalysisText,
      experiment_type: api.ExperimentType,
      observed: float,
      counterfactual: float,
      observed_periods: int,
      present: tuple[str, ...],
  ):
    takeaway = text.fit_takeaway(
        experiment_type, observed, counterfactual, observed_periods
    )
    for snippet in present:
      self.assertIn(snippet, takeaway)
    if text.response_is_value:
      self.assertNotIn('converted', takeaway)
    else:
      self.assertNotIn('conversion value', takeaway)

  @parameterized.named_parameters(
      ('daily_with_above_zero', report_text.AnalysisText(), 918.0, 37, 28,
       ('Daily incremental conversions averaged +918',
        'on 28 of 37 days the band stayed above zero.'),
       ()),
      ('value_mode_without_ci',
       report_text.AnalysisText(response_is_value=True, currency_symbol='$'),
       918.0, 30, None,
       ('Daily incremental conversion value averaged +$918',),
       ('stayed above zero',)),
      ('weekly', report_text.AnalysisText(period_unit='week'), 25.0, 4, 3,
       ('Weekly incremental conversions averaged +25', 'on 3 of 4 weeks'), ()),
      ('singular_week', report_text.AnalysisText(period_unit='week'),
       25.0, 1, 1, ('on 1 of 1 week',), ()),
  )
  def test_gap_takeaway(
      self,
      text: report_text.AnalysisText,
      mean: float,
      periods: int,
      periods_above_zero: int | None,
      present: tuple[str, ...],
      absent: tuple[str, ...],
  ):
    takeaway = text.gap_takeaway(mean, periods, periods_above_zero)
    for snippet in present:
      self.assertIn(snippet, takeaway)
    for snippet in absent:
      self.assertNotIn(snippet, takeaway)

  def test_guides_substitute_kpi_cadence_and_cooldown(self):
    daily = report_text.AnalysisText()
    weekly_val = report_text.AnalysisText(
        response_is_value=True, currency_symbol='$', period_unit='week'
    )
    self.assertNotIn('cooldown', daily.fit_guide(cooldown=False).lower())
    self.assertIn('Shaded days after the test', daily.fit_guide(cooldown=True))
    self.assertIn('Shaded weeks after the test',
                  weekly_val.fit_guide(cooldown=True))
    self.assertIn('observed conversion value',
                  weekly_val.fit_guide(cooldown=False))

    self.assertIn('observed − counterfactual conversions per day',
                  daily.gap_guide(_HOLDBACK))
    self.assertIn('counterfactual − observed conversions per day',
                  daily.gap_guide(_GO_DARK))
    self.assertIn('conversion value per week', weekly_val.gap_guide(_HOLDBACK))

    self.assertStartsWith(daily.spend_pacing_guide(), 'Daily spend')
    self.assertStartsWith(weekly_val.spend_pacing_guide(), 'Weekly spend')

  @parameterized.named_parameters(
      ('holdback_unverified_neutral', _HOLDBACK, 1.44, None, None, (), True,
       ('Treatment spend rose +144% relative to control while the campaign'
        ' ran.')),
      ('go_dark_verified', _GO_DARK, -1.0, -1.0, True, (), True,
       '✓ Treatment spend fell 100%, as a go-dark requires.'),
      ('heavy_up_verified', _HEAVY_UP, 1.0, 1.0, True, (), True,
       '✓ Treatment spend rose +100% relative to control (planned +100%).'),
      ('heavy_up_off_plan', _HEAVY_UP, 0.4, 1.0, False, (), True,
       '⚠ Treatment spend rose +40% relative to control (planned +100%).'),
      ('go_dark_issue_geos', _GO_DARK, -0.85, -1.0, False, ('Berlin',), True,
       ('⚠ Treatment spend fell 85% relative to control, but 1 treatment geo'
        ' kept spending: Berlin.')),
      ('no_pretest_baseline', _HOLDBACK, None, None, None, (), True,
       'Treatment geos had no pretest spend to compare against.'),
      ('holdback_no_control_baseline', _HOLDBACK, 1.61, None, None, (), False,
       'Treatment spend rose +161% vs. pretest while the campaign ran.'),
      ('holdback_spend_fell', _HOLDBACK, -0.5, None, False, (), True,
       ('⚠ Treatment spend fell 50% relative to control while the campaign'
        ' ran.')),
      ('holdback_sub_half_percent_flat', _HOLDBACK, 0.004, None, False, (),
       True,
       ('⚠ Treatment spend stayed flat (0%) relative to control while the'
        ' campaign ran.')),
      ('holdback_finite_change_with_issue_geos', _HOLDBACK, 0.5, None, False,
       ('New York', 'Chicago'), True,
       ('⚠ Treatment spend rose +50% relative to control, but 2 treatment geos'
        ' had no campaign spend: New York, Chicago.')),
      ('holdback_zero_pretest_with_issue_geos', _HOLDBACK, None, None, False,
       ('New York', 'Chicago'), False,
       '⚠ 2 treatment geos had no campaign spend: New York, Chicago.'),
      ('heavy_up_many_issue_geos_truncates', _HEAVY_UP, 0.0, 1.0, False,
       ('A', 'B', 'C', 'D', 'E', 'F', 'G'), True,
       ('⚠ Treatment spend stayed flat (0%) relative to control, but 7'
        ' treatment geos did not increase spend: A, B, C, D, E, and 2 more.')),
      ('partial_go_dark_verified', _GO_DARK, -0.5, -0.5, True, (), True,
       '✓ Treatment spend fell 50% relative to control (planned −50%).'),
      ('exactly_five_issue_geos_not_truncated', _GO_DARK, -0.5, -1.0, False,
       ('A', 'B', 'C', 'D', 'E'), True,
       ('⚠ Treatment spend fell 50% relative to control, but 5 treatment geos'
        ' kept spending: A, B, C, D, E.')),
      ('nan_no_issue_geos', _HOLDBACK, float('nan'), None, None, (), True,
       'Treatment geos had no pretest spend to compare against.'),
      ('pos_inf_no_issue_geos', _HOLDBACK, float('inf'), None, None, (), True,
       'Treatment geos had no pretest spend to compare against.'),
      ('neg_inf_no_issue_geos', _GO_DARK, float('-inf'), -1.0, False, (), True,
       'Treatment geos had no pretest spend to compare against.'),
      ('nan_with_issue_geos', _HOLDBACK, float('nan'), None, False,
       ('New York',), True,
       '⚠ 1 treatment geo had no campaign spend: New York.'),
      ('inf_with_issue_geos', _HEAVY_UP, float('inf'), 1.0, False,
       ('New York',), True,
       '⚠ 1 treatment geo did not increase spend: New York.'),
  )
  def test_spend_pacing_takeaway(
      self,
      experiment_type: api.ExperimentType,
      observed_change: float | None,
      planned_change: float | None,
      status: bool | None,
      issue_geos: tuple[str, ...],
      has_control_baseline: bool,
      expected: str,
  ):
    text = report_text.AnalysisText()
    self.assertEqual(
        text.spend_pacing_takeaway(
            experiment_type,
            observed_change=observed_change,
            planned_change=planned_change,
            status=status,
            issue_geos=issue_geos,
            has_control_baseline=has_control_baseline,
        ),
        expected,
    )

  def test_cumulative_titles(self):
    self.assertEqual(report_text.CUMULATIVE_TITLE, 'Cumulative effect')
    self.assertEqual(
        report_text.cumulative_lift_title(is_interim=True),
        'Is the result conclusive yet?',
    )
    self.assertEqual(
        report_text.cumulative_lift_title(is_interim=False),
        'Is the result conclusive?',
    )
    self.assertEqual(
        report_text.cumulative_efficiency_title(True),
        'Is efficiency on target?',
    )
    self.assertEqual(
        report_text.cumulative_efficiency_title(False),
        'How has efficiency evolved?',
    )

  def test_short_date(self):
    self.assertEqual(report_text.short_date(datetime.date(2020, 4, 1)), 'Apr 1')
    self.assertEqual(
        report_text.short_date(datetime.date(2020, 4, 1), include_year=True),
        'Apr 1, 2020',
    )

  @parameterized.named_parameters(
      ('count_usd', '$', False, 1.0, None, 'Target CpIC $1.00 = 1.000 per $1'),
      (
          'count_no_currency',
          '',
          False,
          2.0,
          None,
          'Target CpIC 2.00 = 0.500 per unit spend',
      ),
      (
          'count_mid_cpic',
          '$',
          False,
          70.0,
          None,
          'Target CpIC $70.00 = 0.014 per $1',
      ),
      (
          'count_small_icpd',
          '$',
          False,
          2000.0,
          None,
          'Target CpIC $2,000.00 = 0.0005 per $1',
      ),
      (
          'count_sub_cent_cpic',
          '$',
          False,
          0.004,
          None,
          'Target CpIC $0.004 = 250.000 per $1',
      ),
      (
          'count_takeaway_digits',
          '$',
          False,
          700.0,
          4,
          'Target CpIC $700.00 = 0.0014 per $1',
      ),
      (
          'value_mode',
          '$',
          True,
          0.25,
          None,
          'Target CpIC 0.25 = 4.00 per $1',
      ),
  )
  def test_target_icpd_label(
      self,
      currency_symbol: str,
      response_is_value: bool,
      target_cpic: float,
      digits: int | None,
      expected: str,
  ):
    text = report_text.AnalysisText(
        response_is_value=response_is_value, currency_symbol=currency_symbol
    )
    self.assertEqual(
        text.target_icpd_label(target_cpic, digits=digits), expected
    )

  def test_icpd_digits(self):
    self.assertEqual(report_text.icpd_digits(1.0), 3)
    self.assertEqual(report_text.icpd_digits(0.001), 3)
    self.assertEqual(report_text.icpd_digits(0.0004), 4)
    self.assertEqual(report_text.icpd_digits(-0.00005), 5)
    self.assertEqual(report_text.icpd_digits(0.0), 3)
    self.assertEqual(report_text.icpd_digits(float('nan')), 3)
    self.assertEqual(report_text.icpd_digits(float('inf')), 3)
    self.assertEqual(report_text.icpd_digits(1e-7), 6)
    self.assertEqual(report_text.icpd_digits(0.005, min_digits=2), 3)
    self.assertEqual(report_text.icpd_digits(1e-9, min_digits=8), 8)

  @parameterized.named_parameters(
      ('meets_target', 2.773, 1.0, True, (3, 3)),
      ('meets_within_tolerance', 1.0 - 1e-12, 1.0, True, (3, 3)),
      ('clear_miss', 3.2, 4.0, False, (3, 3)),
      ('value_rounds_onto_target', 0.9999, 1.0, False, (4, 3)),
      ('miss_past_six_digits', 0.9999999, 1.0, False, (7, 3)),
      ('small_target', 0.00049, 0.0005, False, (5, 4)),
      ('target_rounds_onto_value', 0.333, 1.0 / 3.0, False, (4, 4)),
      ('small_target_rounds_onto_value', 0.0012, 1.0 / 700.0, False, (4, 4)),
  )
  def test_icpd_pair_digits(
      self,
      value: float,
      target: float,
      meets_target: bool,
      expected: tuple[int, int],
  ):
    self.assertEqual(
        report_text.icpd_pair_digits(value, target, meets_target=meets_target),
        expected,
    )

  @parameterized.named_parameters(
      (
          'positive_conclusive',
          report_text.AnalysisText(),
          dict(direction=1, conclusive_since=datetime.date(2020, 4, 1)),
          (
              'The band has stayed above zero since Apr 1: the cumulative'
              ' effect is conclusive.'
          ),
      ),
      (
          'positive_conclusive_multi_year',
          report_text.AnalysisText(),
          dict(
              direction=1,
              conclusive_since=datetime.date(2019, 12, 28),
              include_year=True,
          ),
          (
              'The band has stayed above zero since Dec 28, 2019: the'
              ' cumulative effect is conclusive.'
          ),
      ),
      (
          'negative_conclusive',
          report_text.AnalysisText(),
          dict(direction=-1, conclusive_since=datetime.date(2020, 4, 15)),
          (
              'The band has stayed below zero since Apr 15: the cumulative'
              ' effect is conclusively negative.'
          ),
      ),
      (
          'conclusive_without_start_date',
          report_text.AnalysisText(),
          dict(direction=1),
          (
              'The band has stayed above zero since Apr 30: the cumulative'
              ' effect is conclusive.'
          ),
      ),
      (
          'positive_interim',
          report_text.AnalysisText(),
          dict(
              direction=1,
              conclusive_since=datetime.date(2020, 4, 1),
              is_interim=True,
          ),
          (
              'The band has stayed above zero since Apr 1: positive so far,'
              ' though preliminary until the planned test window completes.'
          ),
      ),
      (
          'negative_interim',
          report_text.AnalysisText(),
          dict(
              direction=-1,
              conclusive_since=datetime.date(2020, 4, 15),
              is_interim=True,
          ),
          (
              'The band has stayed below zero since Apr 15: negative so far,'
              ' though preliminary until the planned test window completes.'
          ),
      ),
      (
          'inconclusive_interim',
          report_text.AnalysisText(),
          dict(direction=0, is_interim=True),
          (
              'The band still includes zero on Apr 30: the cumulative effect is'
              ' not yet conclusive.'
          ),
      ),
      (
          'inconclusive_completed',
          report_text.AnalysisText(),
          dict(direction=0),
          (
              'The band includes zero on Apr 30: the cumulative effect is'
              ' inconclusive.'
          ),
      ),
      (
          'missing_ci_count',
          report_text.AnalysisText(),
          dict(direction=None),
          'By Apr 30, cumulative incremental conversions reached +1,250.',
      ),
      (
          'missing_ci_negative',
          report_text.AnalysisText(),
          dict(direction=None, final_lift=-250.0),
          'By Apr 30, cumulative incremental conversions reached −250.',
      ),
      (
          'missing_ci_value',
          report_text.AnalysisText(response_is_value=True, currency_symbol='$'),
          dict(direction=None),
          'By Apr 30, cumulative incremental conversion value reached +$1,250.',
      ),
  )
  def test_cumulative_lift_takeaway(
      self,
      text: report_text.AnalysisText,
      overrides: dict[str, Any],
      expected: str,
  ):
    kwargs: dict[str, Any] = dict(
        final_date=datetime.date(2020, 4, 30), final_lift=1_250.0
    )
    self.assertEqual(
        text.cumulative_lift_takeaway(**(kwargs | overrides)), expected
    )

  @parameterized.named_parameters(
      (
          'count_above_target',
          report_text.AnalysisText(currency_symbol='$'),
          2.773,
          1.0,
          True,
          (
              'Cumulative iCPD is 2.773 per $1, at or above the 1.000 that your'
              ' target CpIC implies.'
          ),
      ),
      (
          'count_below_target_expands_both',
          report_text.AnalysisText(currency_symbol='$'),
          0.0012,
          1.0 / 700.0,
          False,
          (
              'Cumulative iCPD is 0.0012 per $1, below the 0.0014 that your'
              ' target CpIC implies.'
          ),
      ),
      (
          'count_no_currency_below_target',
          report_text.AnalysisText(),
          0.0002,
          0.0005,
          False,
          (
              'Cumulative iCPD is 0.0002 per unit spend, below the 0.0005 that'
              ' your target CpIC implies.'
          ),
      ),
      (
          'count_no_target_zero',
          report_text.AnalysisText(currency_symbol='$'),
          0.0,
          None,
          None,
          'Cumulative iCPD is 0.000 per $1.',
      ),
      (
          'count_no_target_positive',
          report_text.AnalysisText(currency_symbol='$'),
          2.0,
          None,
          None,
          'Cumulative iCPD is 2.000 per $1.',
      ),
      (
          'count_no_target_very_small_positive',
          report_text.AnalysisText(currency_symbol='$'),
          0.0004,
          None,
          None,
          'Cumulative iCPD is 0.0004 per $1.',
      ),
      (
          'count_no_target_negative',
          report_text.AnalysisText(currency_symbol='$'),
          -0.25,
          None,
          None,
          'Cumulative iCPD is −0.250 per $1.',
      ),
      (
          'value_mode_above_target',
          report_text.AnalysisText(response_is_value=True, currency_symbol='$'),
          4.5,
          4.0,
          True,
          (
              'Cumulative iCPD is 4.50 per $1, at or above the 4.00 that your'
              ' target CpIC implies.'
          ),
      ),
      (
          'value_mode_below_target_expands_both',
          report_text.AnalysisText(response_is_value=True, currency_symbol='€'),
          3.333,
          1.0 / 0.3,
          False,
          (
              'Cumulative iCPD is 3.3330 per €1, below the 3.3333 that your'
              ' target CpIC implies.'
          ),
      ),
      (
          'value_mode_no_target',
          report_text.AnalysisText(response_is_value=True),
          3.5,
          None,
          None,
          'Cumulative iCPD is 3.50 per unit spend.',
      ),
  )
  def test_cumulative_efficiency_takeaway(
      self,
      text: report_text.AnalysisText,
      final_icpd: float,
      target_icpd: float | None,
      meets_target: bool | None,
      expected: str,
  ):
    self.assertEqual(
        text.cumulative_efficiency_takeaway(
            final_icpd, target_icpd=target_icpd, meets_target=meets_target
        ),
        expected,
    )

  @parameterized.named_parameters(
      (
          'count_with_target',
          report_text.AnalysisText(currency_symbol='$'),
          -1.1432,
          1.0,
          False,
          (
              'Cumulative iCPD is −1.143 per $1, but its band includes zero:'
              ' the efficiency is inconclusive.'
          ),
      ),
      (
          'count_no_target',
          report_text.AnalysisText(currency_symbol='$'),
          0.05,
          None,
          None,
          (
              'Cumulative iCPD is 0.050 per $1, but its band includes zero:'
              ' the efficiency is inconclusive.'
          ),
      ),
      (
          'value_mode_with_target',
          report_text.AnalysisText(response_is_value=True, currency_symbol='$'),
          0.4,
          4.0,
          False,
          (
              'Cumulative iCPD is 0.40 per $1, but its band includes zero: the'
              ' efficiency is inconclusive.'
          ),
      ),
  )
  def test_cumulative_efficiency_takeaway_band_includes_zero(
      self,
      text: report_text.AnalysisText,
      final_icpd: float,
      target_icpd: float | None,
      meets_target: bool | None,
      expected: str,
  ):
    # No target verdict when no efficiency is confirmed.
    self.assertEqual(
        text.cumulative_efficiency_takeaway(
            final_icpd,
            target_icpd=target_icpd,
            meets_target=meets_target,
            includes_zero=True,
        ),
        expected,
    )

  def test_cumulative_lift_guide(self):
    daily = report_text.AnalysisText()
    weekly_value = report_text.AnalysisText(
        response_is_value=True, period_unit='week'
    )
    self.assertNotIn(
        'cooldown', daily.cumulative_lift_guide(cooldown=False).lower()
    )
    self.assertIn(
        'Shaded days after the test',
        daily.cumulative_lift_guide(cooldown=True),
    )
    weekly_guide = weekly_value.cumulative_lift_guide(cooldown=True)
    self.assertIn('incremental conversion value', weekly_guide)
    self.assertIn('Shaded weeks after the test', weekly_guide)

  def test_cumulative_efficiency_guide(self):
    count_guide = report_text.AnalysisText(
        currency_symbol='$'
    ).cumulative_efficiency_guide(has_target=True, cooldown=True)
    self.assertIn('conversions per $1 (iCPD)', count_guide)
    self.assertIn('your target iCPD (1 ÷ target CpIC)', count_guide)
    self.assertNotIn('iCPA', count_guide)
    self.assertIn('Shaded days after the test', count_guide)

    value_guide = report_text.AnalysisText(
        response_is_value=True, currency_symbol='$', period_unit='week'
    ).cumulative_efficiency_guide(has_target=True, cooldown=True)
    self.assertIn('conversion value per $1 (iCPD)', value_guide)
    self.assertIn('your target iCPD (1 ÷ target CpIC)', value_guide)
    self.assertNotIn('iROAS', value_guide)
    self.assertIn('Shaded weeks after the test', value_guide)

    no_target = report_text.AnalysisText(
        response_is_value=True
    ).cumulative_efficiency_guide(has_target=False, cooldown=False)
    self.assertIn('conversion value per unit spend (iCPD)', no_target)
    self.assertNotIn('dashed horizontal line', no_target)
    self.assertNotIn('cooldown', no_target.lower())

  def test_regions_split_titles(self):
    self.assertEqual(report_text.REGIONS_SPLIT_TITLE, 'Regions split')
    self.assertEqual(
        report_text.ANALYSIS_GEO_MAP_TITLE, 'Where did the test run?'
    )

  @parameterized.named_parameters(
      ('outlier_empty', report_text.outlier_dates_warning, 0, ''),
      (
          'outlier_empty_excluded',
          functools.partial(report_text.outlier_dates_warning, excluded=True),
          0,
          '',
      ),
      (
          'outlier_two',
          report_text.outlier_dates_warning,
          2,
          (
              'Outlier dates flagged by analysis data quality checks:'
              ' 2020-01-01, 2020-01-02'
          ),
      ),
      (
          'outlier_excluded_true',
          functools.partial(report_text.outlier_dates_warning, excluded=True),
          2,
          (
              'Outlier dates flagged by analysis data quality checks (excluded'
              ' automatically): 2020-01-01, 2020-01-02'
          ),
      ),
      (
          'outlier_excluded_false',
          functools.partial(report_text.outlier_dates_warning, excluded=False),
          2,
          (
              'Outlier dates flagged by analysis data quality checks (not'
              ' excluded from analysis): 2020-01-01, 2020-01-02'
          ),
      ),
      (
          'outlier_twelve',
          report_text.outlier_dates_warning,
          12,
          (
              'Outlier dates flagged by analysis data quality checks: {ten},'
              ' and 2 more'
          ),
      ),
      ('excluded_empty', report_text.excluded_dates_note, 0, ''),
      (
          'excluded_two',
          report_text.excluded_dates_note,
          2,
          'Excluded dates: 2020-01-01, 2020-01-02',
      ),
      (
          'excluded_twelve',
          report_text.excluded_dates_note,
          12,
          'Excluded dates: {ten}, and 2 more',
      ),
  )
  def test_date_banners(self, fn: Any, count: int, expected: str):
    ten = ', '.join(f'2020-01-{i:02d}' for i in range(1, 11))
    dates = [datetime.date(2020, 1, i + 1) for i in range(count)]
    self.assertEqual(fn(dates), expected.format(ten=ten))

  @parameterized.named_parameters(
      (
          'single_cell',
          [('Treatment', 54, 0.30, 'New York, NY', 0.08)],
          149,
          'conversions',
          (
              'Treatment: 54 geos with 30% of pretest conversions (largest,'
              ' New York, NY, is 8% of the group); 149 control geos.'
          ),
      ),
      (
          'multi_cell',
          [
              ('Treatment 1 · ads paused', 17, 0.15, 'Koblenz', 0.10),
              ('Treatment 2 · spend increased', 15, 0.14, 'Stuttgart', 0.15),
          ],
          81,
          'conversions',
          (
              'Treatment 1: 17 geos with 15% of pretest conversions (largest,'
              ' Koblenz, is 10% of the group); Treatment 2: 15 geos with 14% of'
              ' pretest conversions (largest, Stuttgart, is 15% of the group);'
              ' 81 control geos.'
          ),
      ),
      (
          'single_geo_with_share',
          [('Treatment', 1, 0.12, 'NYC', 1.0)],
          5,
          'conversions',
          (
              'Treatment: 1 geo (NYC) with 12% of pretest conversions;'
              ' 5 control geos.'
          ),
      ),
      (
          'single_geo_without_share',
          [('Treatment', 1, None, 'NYC', None)],
          1,
          'conversions',
          'Treatment: 1 geo (NYC); 1 control geo.',
      ),
      (
          'missing_and_nan_shares',
          [
              ('Treatment 1', 10, None, 'LA', 0.2),
              ('Treatment 2', 8, float('nan'), 'SF', 0.3),
              ('Treatment 3', 6, 0.15, 'CHI', None),
              ('Treatment 4', 4, 0.10, None, 0.4),
          ],
          12,
          'conversions',
          (
              'Treatment 1: 10 geos; Treatment 2: 8 geos; Treatment 3: 6 geos'
              ' with 15% of pretest conversions; Treatment 4: 4 geos with 10%'
              ' of pretest conversions; 12 control geos.'
          ),
      ),
      (
          'value_mode_kpi',
          [('Treatment', 12, 0.40, 'Chicago', 0.18)],
          20,
          'conversion value',
          (
              'Treatment: 12 geos with 40% of pretest conversion value'
              ' (largest, Chicago, is 18% of the group); 20 control geos.'
          ),
      ),
  )
  def test_geo_map_takeaway(
      self,
      cells: list[tuple[str, int, float | None, str | None, float | None]],
      n_control: int,
      kpi: str,
      expected: str,
  ):
    self.assertEqual(
        report_text.geo_map_takeaway(cells, n_control, kpi=kpi), expected
    )

  def test_regions_split_intro_and_guide_canonical(self):
    text = report_text.AnalysisText()
    self.assertEqual(
        text.regions_split_intro(methodology=api.Methodology.TBR),
        'TBR estimates one pooled effect across treatment geos, so there is no'
        ' per-geo lift. Hover a region for its group and pretest conversions.',
    )
    self.assertEqual(
        text.regions_split_guide(methodology=api.Methodology.TBR),
        'Colours show which geos get the change (treatment), stay as they are'
        ' (control) or are left out (excluded). TBR estimates one pooled'
        ' effect across all treatment geos, so there is no per-geo lift. Hover'
        ' a geo for its group and pretest conversions.',
    )

  @parameterized.named_parameters(
      ('single_no_pretest', api.Methodology.TBR, False, True, False, False,
       ('TBR estimates', 'across treatment geos', 'for its group.'),
       ('conversions',)),
      ('sdid_multi_no_map', api.Methodology.SDID, True, False, False, True,
       ('SDID estimates', 'per treatment group', 'per-geo lift.'),
       ('Hover a region', 'conversions')),
      ('none_methodology_value', None, False, True, True, True,
       ('The experiment estimates', 'pretest conversion value.'),
       ('conversions',)),
  )
  def test_regions_split_intro_and_guide(
      self,
      methodology: api.Methodology | None,
      multi_cell: bool,
      has_map: bool,
      has_pretest_data: bool,
      response_is_value: bool,
      present: tuple[str, ...],
      absent: tuple[str, ...],
  ):
    text = report_text.AnalysisText(response_is_value=response_is_value)
    intro = text.regions_split_intro(
        methodology=methodology, multi_cell=multi_cell, has_map=has_map,
        has_pretest_data=has_pretest_data,
    )
    guide = text.regions_split_guide(
        methodology=methodology, multi_cell=multi_cell,
        has_pretest_data=has_pretest_data,
    )
    for snippet in present:
      self.assertIn(snippet, intro)
    for snippet in absent:
      self.assertNotIn(snippet, intro)
      self.assertNotIn(snippet, guide)
    self.assertIn('Hover a geo for its group', guide)


class ComparisonCopyTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('recommended', 1, 0.3, '★ Option 1', '★ Option 1 · 30%'),
      ('other', 2, None, 'Option 2', 'Option 2'),
      ('unknown_share', 3, float('nan'), 'Option 3', 'Option 3'),
  )
  def test_option_and_bubble_labels(self, rank, share, option, bubble):
    self.assertEqual(report_text.option_label(rank), option)
    self.assertEqual(report_text.bubble_label(rank, share), bubble)

  def test_option_label_rejects_ranks_below_one(self):
    with self.assertRaisesRegex(ValueError, 'rank must be >= 1'):
      report_text.option_label(0)

  @parameterized.named_parameters(
      ('high', 0.957, 'High · 96%'),
      ('medium_below_the_high_band', 0.7996, 'Medium · 79.96%'),
      ('low', 0.2, 'Low · 20%'),
      ('missing', None, 'n/a'),
      ('unknown', float('nan'), 'n/a'),
  )
  def test_chance_cell(self, chance, expected):
    self.assertEqual(report_text.chance_cell(chance), expected)

  @parameterized.named_parameters(
      (
          'known',
          dict(treatment_share=0.3, r2=0.8061),
          ('1.3%', '$8.9k', '$1.35', '30%', '0.81'),
      ),
      (
          # An R² just below the minimum keeps the digits that show it.
          'fit_just_below_the_minimum',
          dict(treatment_share=0.3, r2=0.7996),
          ('1.3%', '$8.9k', '$1.35', '30%', '0.7996'),
      ),
      (
          'missing',
          dict(treatment_share=None, r2=None),
          ('1.3%', '$8.9k', '$1.35', 'n/a', 'n/a'),
      ),
      (
          'unknown',
          dict(max_cpic=float('nan'), r2=float('nan'), treatment_share=None),
          ('1.3%', '$8.9k', 'n/a', 'n/a', 'n/a'),
      ),
  )
  def test_candidate_cells(self, metrics, expected):
    values = dict(mde=0.0126, spend=8_856.2, max_cpic=1.3549) | metrics
    self.assertEqual(
        report_text.candidate_cells(**values, min_r2=0.8, currency_symbol='$'),
        expected,
    )

  @parameterized.named_parameters(
      (
          'with_chance',
          True,
          (
              'Option',
              'Chance',
              'MDE',
              'Paused spend',
              'Max CpIC',
              'Share',
              'Fit R²',
              'AA',
          ),
      ),
      (
          'without_chance',
          False,
          (
              'Option',
              'MDE',
              'Paused spend',
              'Max CpIC',
              'Share',
              'Fit R²',
              'AA',
          ),
      ),
  )
  def test_ranked_table_headers(self, with_chance, expected):
    self.assertEqual(
        report_text.ranked_table_headers(
            'Paused spend', with_chance=with_chance
        ),
        expected,
    )

  @parameterized.named_parameters(
      (
          'budget_goal',
          True,
          True,
          False,
          'Chance: chance of a conclusive result at your budget goal (',
      ),
      (
          'target_cpic',
          True,
          False,
          True,
          'Chance: chance of a conclusive result at your target CpIC (',
      ),
      (
          'planned_spend',
          True,
          False,
          False,
          'Chance: chance of a conclusive result at the planned spend (',
      ),
      ('without_chance', False, False, False, 'MDE: smallest lift the test'),
  )
  def test_ranked_table_guide(
      self, with_chance, has_budget, has_target_cpic, start
  ):
    self.assertStartsWith(
        report_text.ranked_table_guide(
            with_chance=with_chance,
            has_budget=has_budget,
            has_target_cpic=has_target_cpic,
        ),
        start,
    )

  @parameterized.named_parameters(
      (
          'budget_goal',
          1,
          0.96,
          True,
          False,
          (
              'Inspecting Option 1 (Recommended). High chance (96%) of a'
              ' conclusive result at your budget goal.'
          ),
      ),
      (
          'target_cpic',
          1,
          0.96,
          False,
          True,
          (
              'Inspecting Option 1 (Recommended). High chance (96%) of a'
              ' conclusive result at your target CpIC.'
          ),
      ),
      (
          'planned_spend',
          1,
          0.8,
          False,
          False,
          (
              'Inspecting Option 1 (Recommended). High chance (80%) of a'
              ' conclusive result at the planned spend.'
          ),
      ),
      (
          'other_without_chance',
          2,
          None,
          False,
          False,
          'Inspecting Option 2; the recommended design is Option 1.',
      ),
      (
          'unknown_chance',
          3,
          float('nan'),
          True,
          False,
          'Inspecting Option 3; the recommended design is Option 1.',
      ),
  )
  def test_inspect_takeaway(
      self, rank, chance, has_budget, has_target_cpic, expected
  ):
    self.assertEqual(
        report_text.inspect_takeaway(
            rank,
            chance,
            has_budget=has_budget,
            has_target_cpic=has_target_cpic,
        ),
        expected,
    )

  @parameterized.named_parameters(
      (
          'no_goals',
          0.0126,
          8_856.2,
          None,
          (
              'Option 2 detects lifts of 1.3% or more with $8.9k of campaign'
              ' spend.'
          ),
      ),
      (
          'meets_goals',
          0.0126,
          8_856.2,
          True,
          (
              'Option 2 detects lifts of 1.3% or more with $8.9k of campaign'
              ' spend, meeting your goals.'
          ),
      ),
      (
          'misses_a_goal',
          0.0126,
          8_856.2,
          False,
          (
              'Option 2 detects lifts of 1.3% or more with $8.9k of campaign'
              ' spend, missing at least one of your goals.'
          ),
      ),
      (
          'unknown_mde',
          float('nan'),
          8_856.2,
          None,
          (
              'Option 2: its MDE or campaign spend is unknown, so the chart'
              ' leaves it out.'
          ),
      ),
      (
          'unknown_spend',
          0.0126,
          float('inf'),
          False,
          (
              'Option 2: its MDE or campaign spend is unknown, so the chart'
              ' leaves it out.'
          ),
      ),
  )
  def test_tradeoff_takeaway(self, mde, spend, meets_goals, expected):
    self.assertEqual(
        report_text.tradeoff_takeaway(
            2,
            mde=mde,
            spend=spend,
            spend_label='Campaign spend',
            meets_goals=meets_goals,
            currency_symbol='$',
        ),
        expected,
    )

  @parameterized.named_parameters(
      (
          'both_views_both_zones',
          True,
          True,
          True,
          (
              'Green area: the ideal zone, where the MDE or max detectable CpIC'
              ' meets your goal.'
          ),
      ),
      (
          'both_views_mde_zone_only',
          True,
          True,
          False,
          'Green area: the ideal zone, where the MDE meets your goal.',
      ),
      (
          'both_views_cpic_zone_only',
          True,
          False,
          True,
          (
              'Green area: the ideal zone, where the max detectable CpIC meets'
              ' your goal.'
          ),
      ),
      (
          'mde_only_with_zone',
          False,
          True,
          True,
          'Green area: the ideal zone, where the MDE meets your goal.',
      ),
      ('mde_only_without_zone', False, False, False, None),
  )
  def test_tradeoff_guide(self, cpic_view, mde_zone, cpic_zone, zone_text):
    guide = report_text.tradeoff_guide(
        'Campaign spend',
        'Holdback: new campaign spend.',
        cpic_view=cpic_view,
        mde_zone=mde_zone,
        cpic_zone=cpic_zone,
    )
    self.assertStartsWith(
        guide,
        'Each bubble is a candidate design. x: Campaign spend. Holdback: new'
        ' campaign spend. y: ',
    )
    self.assertEqual(report_text.TRADEOFF_VIEW_LABELS[1] in guide, cpic_view)
    if zone_text is None:
      self.assertNotIn('Green area', guide)
    else:
      self.assertIn(zone_text, guide)
    self.assertEndsWith(guide, 'click a bubble to inspect it.')
    self.assertNotIn('left out', guide)

  @parameterized.named_parameters(
      ('with_the_icpa_view', True, True),
      ('without_the_icpa_view', False, False),
  )
  def test_tradeoff_guide_notes_candidates_left_out(
      self, cpic_view, expect_note
  ):
    guide = report_text.tradeoff_guide(
        'Campaign spend',
        'Holdback: new campaign spend.',
        cpic_view=cpic_view,
        mde_zone=False,
        cpic_zone=False,
        cpic_partial=True,
    )
    note = (
        'Candidates without a max detectable CpIC are left out of the'
        f' "{report_text.TRADEOFF_VIEW_LABELS[1]}" view.'
    )
    self.assertEqual(note in guide, expect_note)

  @parameterized.named_parameters(
      ('without_spend', False, 'Do the biggest geos split sensibly?'),
      (
          'with_spend',
          True,
          'Do the biggest geos split sensibly, and does spend follow?',
      ),
  )
  def test_largest_geos_title(self, has_spend, expected):
    self.assertEqual(report_text.largest_geos_title(has_spend), expected)

  @parameterized.named_parameters(
      ('without_spend', False),
      ('with_spend', True),
  )
  def test_largest_geos_guide(self, has_spend):
    guide = report_text.largest_geos_guide(20, has_spend, 1.5)
    self.assertStartsWith(guide, 'The 20 geos with the most pretest')
    self.assertEqual('⚠ marks gaps of 1.5× or more.' in guide, has_spend)

  @parameterized.named_parameters(
      ('without_spend', None, ''),
      ('spend_tracks', [], ' Spend tracks conversions in all of them.'),
      (
          'three_gaps_including_tiny_and_zero',
          [('Berlin', 0.6213), ('Ulm', 0.004), ('Bonn', 0.0)],
          (
              ' Spend does not follow conversions in Berlin (spend share 0.62×'
              ' its conversion share), Ulm (spend share 0.004× its conversion'
              ' share), Bonn (no spend): check for local campaigns or tracking'
              ' issues before launch.'
          ),
      ),
      (
          'more_gaps_than_shown',
          [('A', 2.0), ('B', 2.0), ('C', 2.0), ('D', 2.0)],
          (
              ' Spend does not follow conversions in A (spend share 2.00× its'
              ' conversion share), B (spend share 2.00× its conversion'
              ' share), C (spend share 2.00× its conversion share) and 1'
              ' more: check for local campaigns or tracking issues before'
              ' launch.'
          ),
      ),
  )
  def test_largest_geos_takeaway(self, gaps, ending):
    self.assertEqual(
        report_text.largest_geos_takeaway(
            1, n_treatment=5, n_geos=20, gaps=gaps
        ),
        'Option 1 (Recommended) puts 5 of the 20 largest geos in treatment.'
        + ending,
    )

  @parameterized.named_parameters(
      ('single_cell', False),
      ('multi_cell', True),
  )
  def test_fit_chart_guide(self, multi_cell):
    guide = report_text.fit_chart_guide(multi_cell)
    self.assertStartsWith(guide, 'Blue: observed conversions')
    self.assertEqual('dashed' in guide, multi_cell)

  @parameterized.named_parameters(
      (
          'good_fit',
          0.81,
          True,
          (
              'Option 2: Control geos predict treatment-geo conversions closely'
              ' before the test (R² 0.81; minimum 0.8).'
          ),
      ),
      (
          'weak_fit_below_the_minimum',
          0.7996,
          False,
          (
              'Option 2: Control geos predict treatment geos less closely than'
              ' required (R² 0.7996; minimum 0.8).'
          ),
      ),
      (
          'unknown',
          None,
          None,
          'Option 2: the pretest fit could not be evaluated.',
      ),
      (
          'non_finite',
          float('nan'),
          True,
          'Option 2: the pretest fit could not be evaluated.',
      ),
  )
  def test_fit_takeaway(self, r2, passed, expected):
    self.assertEqual(
        report_text.fit_takeaway(2, r2=r2, min_r2=0.8, passed=passed), expected
    )

  @parameterized.named_parameters(
      ('single_cell', False),
      ('multi_cell', True),
  )
  def test_aa_chart_guide(self, multi_cell):
    guide = report_text.aa_chart_guide('4 weeks', 0.1, multi_cell)
    self.assertStartsWith(
        guide, 'AA (placebo) check on the last 4 weeks of the pretest'
    )
    self.assertEqual('Each cell has its own line and band' in guide, multi_cell)
    # The band is grey for one cell and tinted per cell otherwise.
    self.assertEqual('Grey band:' in guide, not multi_cell)
    self.assertEqual(
        "Shaded band (in each cell's colour):" in guide, multi_cell
    )
    self.assertEndsWith(guide, 'it passes at ≥ 0.1.')

  @parameterized.named_parameters(
      (
          'well_inside',
          [('Treatment', 832.1, 0.094, 0.8153)],
          True,
          (
              'treatment geos drifted +832 conversions (9% of the MDE; AA p ='
              ' 0.82) from the counterfactual. By the end of the window, noise'
              ' is well inside what the test can detect.'
          ),
      ),
      (
          'sizeable_multi_cell',
          [
              ('Treatment 1', -1_575.7, -0.17, 0.67),
              ('Treatment 2', 6_627.0, 0.59, 0.14),
          ],
          True,
          (
              'Treatment 1 drifted −1,576 conversions (−17% of the MDE; AA p ='
              ' 0.67); Treatment 2 drifted +6,627 conversions (59% of the'
              ' MDE; AA p = 0.14). Acceptable, but noise is a sizeable share'
              ' of the MDE.'
          ),
      ),
      (
          'sizeable_drop_at_half',
          [('Treatment', -5_000.0, -0.5, 0.4)],
          True,
          (
              'treatment geos drifted −5,000 conversions (−50% of the MDE; AA'
              ' p = 0.40) from the counterfactual. Acceptable, but noise is a'
              ' sizeable share of the MDE.'
          ),
      ),
      (
          # A share just below half the MDE doesn't round onto it.
          'just_below_sizeable',
          [('Treatment', -4_960.0, -0.496, 0.4)],
          True,
          (
              'treatment geos drifted −4,960 conversions (−49.6% of the MDE;'
              ' AA p = 0.40) from the counterfactual. By the end of the'
              ' window, noise is well inside what the test can detect.'
          ),
      ),
      (
          'fails',
          [('Treatment', 9_000.0, 0.9, 0.05)],
          False,
          (
              'treatment geos drifted +9,000 conversions (90% of the MDE; AA'
              ' p = 0.05) from the counterfactual. That is more than noise'
              ' usually adds up to, so the AA check fails.'
          ),
      ),
      (
          # A failing p-value just below alpha doesn't round onto it.
          'fails_just_below_alpha',
          [('Treatment', 9_000.0, 0.9, 0.0996)],
          False,
          (
              'treatment geos drifted +9,000 conversions (90% of the MDE; AA'
              ' p = 0.0996) from the counterfactual. That is more than noise'
              ' usually adds up to, so the AA check fails.'
          ),
      ),
      (
          'unknown_mde',
          [('Treatment', 0.2, float('nan'), 0.5)],
          True,
          (
              'treatment geos drifted 0 conversions (AA p = 0.50) from the'
              ' counterfactual. The AA check passes.'
          ),
      ),
      (
          # An infinite share is unknown, not a sizeable share of the MDE.
          'infinite_share',
          [('Treatment', 832.1, float('inf'), 0.5)],
          True,
          (
              'treatment geos drifted +832 conversions (AA p = 0.50) from the'
              ' counterfactual. The AA check passes.'
          ),
      ),
      (
          'unknown_p_value',
          [('Treatment', -10.0, -0.01, float('nan'))],
          None,
          (
              'treatment geos drifted −10 conversions (−1% of the MDE; AA p ='
              ' n/a) from the counterfactual.'
          ),
      ),
  )
  def test_aa_drift_takeaway(self, drifts, passed, ending):
    self.assertEqual(
        report_text.aa_drift_takeaway(
            1,
            (datetime.date(2020, 3, 2), datetime.date(2020, 3, 31)),
            drifts,
            passed,
            0.1,
        ),
        'Option 1 (Recommended): over Mar 2 – Mar 31, 2020, when nothing'
        f' changed, {ending}',
    )

  def test_aa_drift_takeaway_needs_a_cell(self):
    with self.assertRaisesRegex(ValueError, 'at least one cell'):
      report_text.aa_drift_takeaway(
          1,
          (datetime.date(2020, 3, 2), datetime.date(2020, 3, 31)),
          [],
          True,
          0.1,
      )

  @parameterized.named_parameters(
      ('up', 832.1, 0.094, '+832 (9% of MDE)'),
      ('down', -1_575.7, -0.17, '−1,576 (−17% of MDE)'),
      # Neither negative drift nor share prints a signed zero.
      ('rounds_to_zero', -0.4, -0.004, '0 (0% of MDE)'),
      ('just_below_half', 4_960.0, 0.496, '+4,960 (49.6% of MDE)'),
      ('unknown_mde', 832.1, float('nan'), '+832'),
  )
  def test_drift_label(self, drift, share, expected):
    self.assertEqual(report_text.drift_label(drift, share), expected)


class DataQualityCopyTest(parameterized.TestCase):

  def test_wording_follows_data_cadence(self):
    self.assertEqual(
        report_text.unusual_periods_title(is_weekly=False),
        'Were there unusual days in the pretest?',
    )
    self.assertEqual(
        report_text.unusual_periods_title(is_weekly=True),
        'Were there unusual weeks in the pretest?',
    )
    self.assertStartsWith(report_text.totals_guide(is_weekly=False), 'Daily')
    self.assertStartsWith(report_text.totals_guide(is_weekly=True), 'Weekly')
    self.assertEndsWith(
        report_text.flagged_date_finding(is_weekly=False), 'of all days).'
    )
    self.assertEndsWith(
        report_text.flagged_date_finding(is_weekly=True), 'of all weeks).'
    )

  @parameterized.named_parameters(
      ('all_usable', (206, 0, 0, 0), 'All 206 geos have usable pretest data.'),
      (
          'mixed',
          (206, 2, 1, 1),
          (
              '202 of 206 geos have usable data; 2 flagged by the quality'
              ' checks, 1 without conversions, 1 excluded by you.'
          ),
      ),
      (
          'one_usable',
          (3, 0, 2, 0),
          '1 of 3 geos has usable data; 2 without conversions.',
      ),
      (
          'thousands',
          (1500, 0, 0, 266),
          '1,234 of 1,500 geos have usable data; 266 excluded by you.',
      ),
  )
  def test_usable_geos_takeaway(self, counts, expected):
    self.assertEqual(report_text.usable_geos_takeaway(*counts), expected)

  @parameterized.named_parameters(
      (
          'daily',
          (
              datetime.date(2020, 1, 11),
              datetime.date(2020, 1, 21),
              datetime.date(2020, 2, 5),
          ),
          False,
          (
              '3 pretest days flagged or excluded (Jan 11, Jan 21, Feb 5);'
              ' leaving them out keeps the model from learning one-off spikes'
              ' or drops.'
          ),
      ),
      (
          'one_week',
          (datetime.date(2020, 1, 11),),
          True,
          (
              '1 pretest week flagged or excluded (Jan 11); leaving it out'
              ' keeps the model from learning one-off spikes or drops.'
          ),
      ),
      (
          'multi_year',
          (datetime.date(2024, 12, 25), datetime.date(2025, 1, 1)),
          False,
          (
              '2 pretest days flagged or excluded (Dec 25, 2024, Jan 1, 2025);'
              ' leaving them out keeps the model from learning one-off spikes'
              ' or drops.'
          ),
      ),
      ('none', (), False, 'No pretest days were flagged or excluded.'),
  )
  def test_unusual_periods_takeaway(self, dates, is_weekly, expected):
    self.assertEqual(
        report_text.unusual_periods_takeaway(dates, is_weekly),
        expected,
    )

  @parameterized.named_parameters(
      ('none', (), 0, 'Every geo has conversions in every pretest week.'),
      (
          'some_excluded',
          ('A', 'B', 'C', 'D', 'E', 'F', 'G'),
          2,
          (
              '7 geos have weeks without any conversion (A, B, C, D and 3'
              ' more), often a tracking gap; 2 already excluded, check the'
              ' other 5 before the test.'
          ),
      ),
      (
          'none_excluded',
          ('A',),
          0,
          (
              '1 geo has weeks without any conversion (A), often a tracking'
              ' gap; check it before the test.'
          ),
      ),
      (
          'none_of_several_excluded',
          ('A', 'B'),
          0,
          (
              '2 geos have weeks without any conversion (A, B), often a'
              ' tracking gap; check them before the test.'
          ),
      ),
      (
          'one_excluded',
          ('A',),
          1,
          (
              '1 geo has weeks without any conversion (A), often a tracking'
              ' gap; already excluded.'
          ),
      ),
      (
          'one_left',
          ('A', 'B'),
          1,
          (
              '2 geos have weeks without any conversion (A, B), often a'
              ' tracking gap; 1 already excluded, check the other one before'
              ' the test.'
          ),
      ),
      (
          'all_excluded',
          ('A', 'B'),
          2,
          (
              '2 geos have weeks without any conversion (A, B), often a'
              ' tracking gap; all already excluded.'
          ),
      ),
  )
  def test_tracking_gaps_takeaway(self, names, n_excluded, expected):
    self.assertEqual(
        report_text.tracking_gaps_takeaway(names, n_excluded), expected
    )

  @parameterized.named_parameters(
      (
          'none',
          0,
          (),
          (
              'No geo-week deviates strongly (|z| > 3) from what its geo and'
              ' week predict.'
          ),
      ),
      ('one_no_names', 1, (), '1 geo-week deviates strongly (|z| > 3).'),
      ('many_no_names', 3, (), '3 geo-weeks deviate strongly (|z| > 3).'),
      (
          'one_geo_one_week',
          1,
          ('A',),
          '1 geo-week deviates strongly (|z| > 3), in A.',
      ),
      (
          'one_geo_many_weeks',
          3,
          ('A',),
          '3 geo-weeks deviate strongly (|z| > 3), all in A.',
      ),
      (
          'two_geos',
          4,
          ('A', 'B'),
          '4 geo-weeks deviate strongly (|z| > 3), in A, B.',
      ),
      (
          'three_geos',
          6,
          ('A', 'B', 'C'),
          '6 geo-weeks deviate strongly (|z| > 3), in A, B, C.',
      ),
      (
          'more_than_three_geos',
          12,
          ('A', 'B', 'C', 'D', 'E'),
          '12 geo-weeks deviate strongly (|z| > 3), most often in A, B, C.',
      ),
  )
  def test_unusual_weeks_takeaway(self, n_weeks, names, expected):
    self.assertEqual(
        report_text.unusual_weeks_takeaway(n_weeks, names), expected
    )

  @parameterized.named_parameters(
      (
          'geos_and_dates',
          ('650', "O'Hare", 'Osnabrück'),
          (datetime.date(2020, 2, 5),),
          None,
          (
              'geox.Constraints(excluded_geos={\'650\', "O\'Hare",'
              " 'Osnabrück'}, excluded_dates={pd.Timestamp('2020-02-05')})"
          ),
      ),
      (
          'geos_only',
          ('725',),
          (),
          None,
          "geox.Constraints(excluded_geos={'725'})",
      ),
      (
          'dates_only',
          (),
          (datetime.date(2020, 2, 5),),
          None,
          "geox.Constraints(excluded_dates={pd.Timestamp('2020-02-05')})",
      ),
      ('empty', (), (), None, 'geox.Constraints()'),
      (
          'preserves_existing_settings',
          ('725',),
          (),
          api.Constraints(
              included_control_geos={'501', '803'},
              budget_constraint={'cell_1': api.Budget(budget=50_000.0)},
              max_conversions_percent=0.4,
          ),
          (
              "geox.Constraints(excluded_geos={'725'},"
              " included_control_geos={'501', '803'},"
              " budget_constraint={'cell_1': geox.Budget(budget=50000.0)},"
              ' max_conversions_percent=0.4)'
          ),
      ),
      (
          'preserves_scalar_budget_pct',
          ('725',),
          (),
          api.Constraints(budget_constraint=api.Budget(budget_pct=-1.0)),
          (
              "geox.Constraints(excluded_geos={'725'},"
              ' budget_constraint=geox.Budget(budget_pct=-1.0))'
          ),
      ),
      (
          'omits_default_existing_fields',
          ('725',),
          (),
          api.Constraints(budget_constraint={}, max_conversions_percent=0.3),
          "geox.Constraints(excluded_geos={'725'})",
      ),
      (
          # run_design rejects a geo both excluded and pinned to control.
          'drops_excluded_controls',
          ('725',),
          (),
          api.Constraints(included_control_geos={'501', '725'}),
          (
              "geox.Constraints(excluded_geos={'725'},"
              " included_control_geos={'501'})"
          ),
      ),
      (
          'drops_controls_when_all_are_excluded',
          ('725',),
          (),
          api.Constraints(included_control_geos={'725'}),
          "geox.Constraints(excluded_geos={'725'})",
      ),
  )
  def test_constraints_snippet_is_valid_python(
      self, geos, dates, existing, expected
  ):
    snippet = report_text.constraints_snippet(geos, dates, existing=existing)
    self.assertEqual(snippet, expected)
    compile(snippet, '<snippet>', 'eval')


class PowerSimulatorTextTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'holdback_currency_dollar',
          api.ExperimentType.HOLDBACK,
          'currency',
          '$',
          'Campaign spend ($): ',
          'campaign spend',
      ),
      (
          'holdback_currency_empty',
          api.ExperimentType.HOLDBACK,
          'currency',
          '',
          'Campaign spend: ',
          'campaign spend',
      ),
      (
          'mixed_currency_euro',
          None,
          'currency',
          '€',
          'Incremental spend (€): ',
          'incremental spend',
      ),
      (
          'go_dark_bau_pct',
          api.ExperimentType.GO_DARK,
          'bau_pct',
          '€',
          'Spend paused (% of treatment-geo BAU): ',
          'paused spend',
      ),
      (
          'heavy_up_bau_pct',
          api.ExperimentType.HEAVY_UP,
          'bau_pct',
          '$',
          'Extra spend (% of treatment-geo BAU): ',
          'extra spend',
      ),
      (
          'mixed_bau_pct',
          None,
          'bau_pct',
          '',
          'Spend changed (% of treatment-geo BAU): ',
          'changed spend',
      ),
  )
  def test_spend_control_label_and_phrase(
      self,
      experiment_type: api.ExperimentType | None,
      spend_mode: Literal['currency', 'bau_pct'],
      currency_symbol: str,
      expected_control: str,
      expected_phrase: str,
  ):
    self.assertEqual(
        report_text.simulator_spend_control_label(
            experiment_type,
            spend_mode=spend_mode,
            currency_symbol=currency_symbol,
        ),
        expected_control,
    )
    self.assertEqual(
        report_text.simulator_spend_phrase(
            experiment_type, spend_mode=spend_mode
        ),
        expected_phrase,
    )

  def test_spend_control_label_and_phrase_holdback_and_go_dark(self):
    self.assertEqual(
        report_text.simulator_spend_control_label(
            None, spend_mode='currency', currency_symbol='€', has_go_dark=True
        ),
        'Spend changed (€): ',
    )
    self.assertEqual(
        report_text.simulator_spend_phrase(
            None, spend_mode='currency', has_go_dark=True
        ),
        'changed spend',
    )

  def test_invalid_spend_mode_raises(self):
    bad_mode = cast(Any, 'percent')
    with self.assertRaises(ValueError):
      report_text.simulator_spend_control_label(
          api.ExperimentType.HOLDBACK, spend_mode=bad_mode
      )
    with self.assertRaises(ValueError):
      report_text.simulator_spend_phrase(
          api.ExperimentType.HOLDBACK, spend_mode=bad_mode
      )

  @parameterized.named_parameters(
      ('dollar', '$', 'Target CpIC ($)'),
      ('euro', '€', 'Target CpIC (€)'),
      ('empty', '', 'Target CpIC'),
  )
  def test_cpic_axis_title(self, currency_symbol: str, expected: str):
    self.assertEqual(
        report_text.simulator_cpic_axis_title(currency_symbol), expected
    )

  def test_cpic_rule_label(self):
    self.assertEqual(
        report_text.simulator_cpic_rule_label(cpic_is_user_goal=True),
        'Planning CpIC',
    )
    self.assertEqual(
        report_text.simulator_cpic_rule_label(cpic_is_user_goal=False),
        'Design CpIC',
    )

  @parameterized.named_parameters(
      ('0_05', 0.05, '0.05 (95%)'),
      ('0_10', 0.1, '0.10 (90%)'),
      ('0_20', 0.2, '0.20 (80%)'),
      ('custom_0_025', 0.025, '0.025 (97.5%)'),
      ('custom_0_01', 0.01, '0.01 (99%)'),
      ('small_alpha', 1e-5, '1e-05 (99.999%)'),
      ('six_nines', 1e-6, '1e-06 (99.9999%)'),
      ('seven_nines_caps', 1e-7, '1e-07 (>99.9999%)'),
      ('tiny_alpha_not_zero', 1e-10, '1e-10 (>99.9999%)'),
  )
  def test_alpha_label(self, alpha: float, expected: str):
    self.assertEqual(report_text.simulator_alpha_label(alpha), expected)

  @parameterized.named_parameters(
      ('zero', 0.0),
      ('one', 1.0),
      ('negative', -0.1),
      ('nan', float('nan')),
  )
  def test_alpha_label_invalid_raises(self, alpha: float):
    with self.assertRaises(ValueError):
      report_text.simulator_alpha_label(alpha)

  @parameterized.named_parameters(
      (
          'line1',
          report_text.SIMULATOR_TAKEAWAY_LINE1,
          {'spend', 'phrase', 'bau_pct', 'cpic'},
      ),
      ('bau_pct', report_text.SIMULATOR_TAKEAWAY_BAU_PCT, {'pct'}),
      ('line1b', report_text.SIMULATOR_TAKEAWAY_LINE1B, {'power', 'spend80'}),
  )
  def test_takeaway_template_placeholders(
      self, template: str, expected: set[str]
  ):
    # The chart substitutes these fields with live Vega expressions.
    fields = {f for _, f, _, _ in string.Formatter().parse(template) if f}
    self.assertEqual(fields, expected)

  def test_guide_explains_fixed_worst_case_and_lift_tail(self):
    guide = report_text.SIMULATOR_GUIDE
    self.assertIn('90% confidence interval, whichever alpha', guide)
    self.assertIn('statistically significant lift', guide)
    # The callout under the simulator shows the target guidance.
    self.assertNotIn('Anchor the target', guide)

  def test_icpa_tip_diminishing_returns_toggle(self):
    base = report_text.simulator_icpa_tip(has_heavy_up=False)
    heavy = report_text.simulator_icpa_tip(has_heavy_up=True)
    self.assertIn(
        'Anchor the target cost per incremental conversion, CpIC (= 1 / iROAS',
        base,
    )
    self.assertNotIn('diminishing returns', base)
    self.assertTrue(heavy.startswith(base + ' '))
    self.assertIn('diminishing returns', heavy)
    self.assertIn('plan for a CpIC above', heavy)

  def test_guardrails_user_goal_and_design_default(self):
    user = report_text.simulator_guardrails(
        planning_cpic=1.0,
        cpic_is_user_goal=True,
        has_heavy_up=False,
        currency_symbol='$',
    )
    self.assertEqual(
        user.unrealistic_cpic,
        '⚠ Unrealistic CpIC ({cpic}, <0.5× your $1.00 plan): overstates power'
        ' unless backed by MMM or prior lift tests.',
    )
    self.assertEqual(
        user.aligned,
        '✓ Target CpIC aligns with your planning CpIC ($1.00).',
    )

    design_default = report_text.simulator_guardrails(
        planning_cpic=0.005,
        cpic_is_user_goal=False,
        has_heavy_up=False,
        currency_symbol='',
    )
    self.assertIn('the 0.0050 design CpIC', design_default.optimistic_cpic)
    self.assertIn(
        'the 0.0050 design CpIC', design_default.very_conservative_cpic
    )
    self.assertIn('the 0.0050 design CpIC', design_default.conservative_cpic)
    self.assertEqual(
        design_default.aligned,
        '✓ Target CpIC aligns with the design CpIC (0.0050).',
    )

    heavy_up = report_text.simulator_guardrails(
        planning_cpic=6.5,
        cpic_is_user_goal=True,
        has_heavy_up=True,
        currency_symbol='€',
    )
    self.assertIn('your €6.50 plan', heavy_up.unrealistic_cpic)
    self.assertIn('diminishing returns', heavy_up.aligned)
    self.assertStartsWith(heavy_up.aligned, 'ℹ ')

  @parameterized.named_parameters(
      ('below_ten_cents', 0.024, 'your $0.024 plan'),
      ('rounds_up_below_ten_cents', 0.055, 'your $0.055 plan'),
      ('whole_dollar', 6.5, 'your $6.50 plan'),
  )
  def test_guardrail_plan_is_precise_to_five_percent(
      self, planning_cpic: float, expected: str
  ):
    # A target just outside the ±5% band must not print like the plan.
    guardrails = report_text.simulator_guardrails(
        planning_cpic=planning_cpic,
        cpic_is_user_goal=True,
        has_heavy_up=False,
        currency_symbol='$',
    )
    self.assertIn(expected, guardrails.optimistic_cpic)
    self.assertIn(expected, guardrails.conservative_cpic)

  @parameterized.named_parameters(
      ('zero_cpic', 0.0),
      ('neg_cpic', -1.0),
      ('nan_cpic', float('nan')),
      ('inf_cpic', float('inf')),
  )
  def test_guardrails_invalid_cpic_raises(self, bad_cpic: float):
    with self.assertRaises(ValueError):
      report_text.simulator_guardrails(
          planning_cpic=bad_cpic,
          cpic_is_user_goal=True,
          has_heavy_up=False,
      )

  def test_guardrails_dataclass_validates_placeholder(self):
    with self.assertRaises(ValueError):
      report_text.SimulatorGuardrails(
          unrealistic_cpic='missing placeholder',
          optimistic_cpic='{cpic}',
          very_conservative_cpic='{cpic}',
          spend_high='high',
          spend_low='low',
          conservative_cpic='{cpic}',
          aligned='ok',
      )


if __name__ == '__main__':
  absltest.main()
