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

import base64
import collections
from collections.abc import Iterator, Mapping, Sequence
import csv
import dataclasses
import datetime
import html.parser
import io
import itertools
import json
import math
import numbers
import os
import re
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
import meridian_geox
from meridian_geox import validation
from meridian_geox.visualizations import design_summarizer
from meridian_geox.visualizations import maps
from meridian_geox.visualizations import report_test_utils
from meridian_geox.visualizations.templates import formatter
import pandas as pd

# Quality problems injected into the example data: a geo with spend but no
# conversions, and a date with a conversion spike.
_FLAGGED_GEO = '10'
_OUTLIER_DATE = pd.Timestamp('2020-01-15')
# ID, report view and title of each card, in page order.
_CARDS = (
    ('scenario', 'all_views', 'Recommended design'),
    (
        'executive-visuals',
        'executive_only',
        'Where the test runs and what it can detect',
    ),
    ('comparison', 'full_only', 'Compare candidate designs'),
    ('design-details', 'full_only', 'Design checks and next steps'),
    ('candidates', 'full_only', 'Candidate details and export'),
    ('quality', 'full_only', 'Pretest data quality'),
)
# Charts that each card shows for every candidate, in a report with a boundary
# map and a test start date.
_SHARED_CHARTS = types.MappingProxyType({
    'scenario': ('calendar-chart',),
    'executive-visuals': ('exec-geo-map',),
    'comparison': (
        'tradeoff-chart',
        'comparison-map',
        'largest-geos',
        'pretest-fit',
        'aa-drift',
        'power-simulator',
    ),
    'design-details': (),
    'candidates': (),
    'quality': (
        'quality-map',
        'quality-totals',
        'tracking-gaps',
        'unusual-weeks',
    ),
})
# Group of the treatment cell in the geo exports of a single-cell design.
_SINGLE_CELL_GROUPS = types.MappingProxyType({'cell_1': 'Treatment'})
# HTML elements without an end tag.
_VOID_ELEMENTS = frozenset(
    'area base br col embed hr img input link meta source track wbr'.split()
)


def _example_data(filename: str) -> pd.DataFrame:
  """Returns example design data with the quality problems injected."""
  data = pd.read_csv(
      os.path.join(os.path.dirname(__file__), '..', 'data', filename),
      sep=None,
      engine='python',
  )
  data['date'] = pd.to_datetime(data['date'])
  data['location'] = data['location'].astype(str)
  flagged = data['location'] == _FLAGGED_GEO
  data.loc[flagged, 'conversions'] = 0.0
  spend_columns = [column for column in data if column.startswith('spend')]
  data.loc[flagged, spend_columns] = 100.0
  data.loc[data['date'] == _OUTLIER_DATE, 'conversions'] *= 99999.0
  return data


def _weekly_data() -> pd.DataFrame:
  """Returns 16 weeks of smooth, seasonal data for 20 geos."""
  dates = pd.date_range('2023-01-01', periods=16, freq='7D')
  rows = []
  for week, date in enumerate(dates):
    for i in range(20):
      scale = 1.0 + 0.05 * i
      noise = math.sin(1.7 * i + 2.3 * week)
      rows.append({
          'date': date,
          'location': f'G{i + 1}',
          'conversions': (
              scale * (200.0 + 15.0 * (week % 4) + 3.0 * week) + 2.0 * noise
          ),
          'spend': scale * (40.0 + 3.0 * (week % 4) + 0.5 * week) + 0.4 * noise,
      })
  return pd.DataFrame(rows)


@dataclasses.dataclass(frozen=True)
class _Rendered:
  """A design set and its rendered report.

  Attributes:
    design_set: Output of `run_design`.
    page: The report of `design_set`.
    serialized: Values that the report serialized into its scripts, before
      serialization replaced any NaN or infinity.
    targeting_map: Targeting map given to the summarizer.
  """

  design_set: meridian_geox.DesignSet
  page: str
  serialized: Sequence[Any]
  targeting_map: pd.DataFrame


def _summarize(
    data: pd.DataFrame,
    design_config: meridian_geox.DesignConfig,
    constraints: meridian_geox.Constraints,
    *,
    quality_check_config: meridian_geox.QualityCheckConfig | None = None,
    **summarize_kwargs: Any,
) -> _Rendered:
  """Runs the design on `data` and renders its report with every input.

  The summarizer gets a synthetic US boundary map with geo names, a targeting
  map with two postal codes per geo, and a '$' currency.

  Args:
    data: Pretest data.
    design_config: Design settings.
    constraints: Design constraints.
    quality_check_config: Data quality check settings; the defaults if None.
    **summarize_kwargs: Arguments of `DesignSummarizer.summarize`.

  Returns:
    The design set and its report.
  """
  design_set = meridian_geox.run_design(
      data,
      design_config,
      constraints,
      quality_check_config or meridian_geox.QualityCheckConfig(),
  )
  geos = sorted(data['location'].unique())
  map_config, names = maps.map_config_from_table(
      report_test_utils.boundary_table(geos), region_name='United States'
  )
  targeting_map = pd.DataFrame({
      'location': [*geos, *geos],
      'postal_code': (
          [f'{geo}-1' for geo in geos] + [f'{geo}-2' for geo in geos]
      ),
  })
  summarizer = design_summarizer.DesignSummarizer(
      geo_metadata=names,
      map_config=map_config,
      currency_symbol='$',
      targeting_map=targeting_map,
  )
  with mock.patch.object(
      formatter,
      'json_for_script',
      autospec=True,
      side_effect=formatter.json_for_script,
  ) as serialize:
    page = summarizer.summarize(design_set, **summarize_kwargs)
  return _Rendered(
      design_set,
      page,
      [call.args[0] for call in serialize.call_args_list],
      targeting_map,
  )


def _non_finite(value: Any, path: str = '$') -> Iterator[str]:
  """Yields the path of every NaN or infinity in a JSON-like value."""
  if isinstance(value, Mapping):
    for key, item in value.items():
      yield from _non_finite(item, f'{path}.{key}')
  elif isinstance(value, (list, tuple)):
    for i, item in enumerate(value):
      yield from _non_finite(item, f'{path}[{i}]')
  elif isinstance(value, numbers.Real) and not math.isfinite(value):
    yield path


@dataclasses.dataclass
class _Card:
  """What the tests read from one card of a report.

  Attributes:
    view: Report view that shows the card.
    title: Card title.
    text: Text of the card, with each run of whitespace collapsed to a space.
    charts: IDs of the card's charts, in page order.
    candidates: Design IDs that the card's blocks are scoped to.
    copies: Texts that the card's copy buttons copy, in page order.
  """

  view: str
  title: str = ''
  text: str = ''
  charts: list[str] = dataclasses.field(default_factory=list)
  candidates: set[str] = dataclasses.field(default_factory=set)
  copies: list[str] = dataclasses.field(default_factory=list)


def _collapse(parts: Sequence[str]) -> str:
  """Joins text parts, collapsing each run of whitespace to a space."""
  return ' '.join(''.join(parts).split())


class _ReportParser(html.parser.HTMLParser):
  """Reads the cards, candidate tables, downloads and scripts of a report.

  Attributes:
    cards: Cards by element ID, in page order.
    ids: Element IDs, in page order.
    rows: Design IDs of the rows of each table, by table ID.
    downloads: Decoded payload of each download button by file name, by the
      design ID of the button's table row.
    scripts: Contents of the JSON scripts, by element ID.
    errors: End tags that don't close the innermost open element, elements that
      are never closed, and download buttons outside a candidate's table row.
  """

  def __init__(self):
    super().__init__()
    self.cards: dict[str, _Card] = {}
    self.ids: list[str] = []
    self.rows: dict[str, list[str]] = {}
    self.downloads: dict[str, dict[str, str]] = {}
    self.scripts: dict[str, str] = {}
    self.errors: list[str] = []
    self._open: list[str] = []
    self._card: _Card | None = None
    self._table = ''
    self._row = ''
    self._script = ''
    # Text read so far of the open card, card title and JSON script.
    self._texts: dict[str, list[str]] = {}

  def handle_starttag(
      self, tag: str, attrs: list[tuple[str, str | None]]
  ) -> None:
    attributes = {name: value or '' for name, value in attrs}
    element_id = attributes.get('id', '')
    if tag not in _VOID_ELEMENTS:
      self._open.append(tag)
    if element_id:
      self.ids.append(element_id)
    if tag == 'card':
      self._card = _Card(view=attributes['data-report-view'])
      self.cards[element_id] = self._card
      self._texts[tag] = []
      return
    if tag == 'card-title':
      self._texts[tag] = []
    elif tag == 'script' and attributes.get('type') == 'application/json':
      self._script = element_id
      self._texts[tag] = []
    elif tag == 'chart-table':
      self._table = element_id
    elif tag == 'tr':
      self._row = attributes.get('data-design-id', '')
      if self._row:
        self.rows.setdefault(self._table, []).append(self._row)
    if 'download' in attributes:
      # Each download exports the candidate of its table row.
      if self._row:
        payload = attributes['href'].partition(',')[2]
        self.downloads.setdefault(self._row, {})[attributes['download']] = (
            base64.b64decode(payload).decode('utf-8')
        )
      else:
        self.errors.append(
            f'Download {attributes["download"]!r} is outside a candidate row'
        )
    card = self._card
    if card is None:
      return
    if 'data-candidate' in attributes:
      card.candidates.add(attributes['data-candidate'])
    if tag == 'chart-embed':
      card.charts.append(element_id)
    if 'data-copy-text' in attributes:
      card.copies.append(attributes['data-copy-text'])

  def handle_endtag(self, tag: str) -> None:
    if tag in _VOID_ELEMENTS:
      return
    if not self._open or self._open[-1] != tag:
      open_tag = self._open[-1] if self._open else None
      self.errors.append(f'</{tag}> closes <{open_tag}>')
      return
    self._open.pop()
    card = self._card
    if tag == 'card' and card is not None:
      card.text = _collapse(self._texts.pop(tag))
      self._card = None
    elif tag == 'card-title' and card is not None:
      card.title = _collapse(self._texts.pop(tag))
    elif tag == 'script' and self._script:
      self.scripts[self._script] = ''.join(self._texts.pop(tag))
      self._script = ''
    elif tag == 'chart-table':
      self._table = ''
    elif tag == 'tr':
      self._row = ''

  def handle_data(self, data: str) -> None:
    for parts in self._texts.values():
      parts.append(data)

  def close(self) -> None:
    super().close()
    self.errors.extend(f'<{tag}> is not closed' for tag in self._open)


def _parse(page: str) -> _ReportParser:
  """Returns the parts of a rendered report that the tests check."""
  parser = _ReportParser()
  parser.feed(page)
  parser.close()
  return parser


def _csv_rows(payload: str) -> list[dict[str, str]]:
  """Rows of a CSV export, keyed by its header."""
  return list(csv.DictReader(io.StringIO(payload)))


def _geo_groups(
    candidate: meridian_geox.Design, cell_groups: Mapping[str, str]
) -> dict[str, str]:
  """Group of each geo of a design, as the geo exports name it.

  Args:
    candidate: A candidate design.
    cell_groups: Group of each treatment cell.

  Returns:
    The group of each treatment, control and excluded geo, by location.
  """
  groups = dict.fromkeys(map(str, candidate.control_geos), 'Control')
  groups.update(dict.fromkeys(map(str, candidate.excluded_geos), 'Excluded'))
  for cell, group in cell_groups.items():
    treatment_geos = candidate.designs[cell].treatment_geos
    groups.update(dict.fromkeys(map(str, treatment_geos), group))
  return groups


class DesignReportE2ETest(absltest.TestCase):
  """Checks that `run_design` output renders into a consistent report.

  Each test runs one distinct `DesignSet` shape through `run_design` and
  `DesignSummarizer`, and checks only what holds across that seam. How each
  card words or draws a design is left to the unit tests of the cards, charts
  and summarizer.
  """

  def _assert_report(
      self,
      rendered: _Rendered,
      cell_groups: Mapping[str, str] = _SINGLE_CELL_GROUPS,
  ) -> _ReportParser:
    """Checks a report against its design set.

    Also saves the page to the undeclared test outputs, when set, so that the
    rendered report can be opened from the test results.

    Args:
      rendered: The design set and its report.
      cell_groups: Group of each treatment cell in the geo exports.

    Returns:
      The parsed report, for the checks of each test.
    """
    outputs_dir = os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
    if outputs_dir:
      test_name = self.id().split('.')[-1]
      formatter.write_html(rendered.page, f'{test_name}.html', outputs_dir)
    report = _parse(rendered.page)
    self._assert_page(report, rendered)
    ranked = self._assert_candidates(report, rendered)
    self._assert_exports(report, rendered, ranked, cell_groups)
    return report

  def _assert_page(self, report: _ReportParser, rendered: _Rendered) -> None:
    """Checks that the page renders cleanly, with every card and chart."""
    self.assertEmpty(report.errors)
    self.assertEqual(
        _CARDS,
        tuple(
            (card_id, card.view, card.title)
            for card_id, card in report.cards.items()
        ),
    )
    duplicate_ids = [
        element_id
        for element_id, count in collections.Counter(report.ids).items()
        if count > 1
    ]
    self.assertEmpty(duplicate_ids)
    for card_id, card in report.cards.items():
      self.assertContainsSubset(_SHARED_CHARTS[card_id], card.charts, card_id)
      # `run_design` returns only candidates whose cells all pass the pretest
      # fit and AA checks, so a metric that a card couldn't evaluate means the
      # report lost a metric of the design set, e.g. to a renamed
      # `design_metrics` column.
      self.assertNotIn('could not be evaluated', card.text, card_id)
    # The report computed every value it shows, so nothing was blanked out
    # when serialized.
    self.assertEmpty(
        list(
            itertools.chain.from_iterable(
                _non_finite(value) for value in rendered.serialized
            )
        )
    )
    # Every chart has a spec, and every spec has a chart.
    specs = json.loads(report.scripts['geox-specs'])
    self.assertCountEqual(
        specs,
        itertools.chain.from_iterable(
            card.charts for card in report.cards.values()
        ),
    )
    # Every hoisted data URI is used, and every use of one resolves.
    pointers = re.findall(
        r'"geox-resource:(\w+)"', report.scripts['geox-specs']
    )
    resources = {
        element_id.removeprefix('geox-resource-')
        for element_id in report.scripts
        if element_id.startswith('geox-resource-')
    }
    self.assertEqual(set(pointers), resources)

  def _assert_candidates(
      self, report: _ReportParser, rendered: _Rendered
  ) -> list[str]:
    """Checks that the cards agree with the design set on the candidates.

    Args:
      report: The parsed report.
      rendered: The design set and its report.

    Returns:
      Design IDs of the candidates, best-ranked first.
    """
    ranked = report.rows.get('candidate-table', [])
    self.assertCountEqual(
        rendered.design_set.design_metrics['design_id'].astype(str).unique(),
        ranked,
    )
    # Both candidate tables rank the candidates alike, and the copy buttons
    # copy their design IDs in that order.
    self.assertEqual(
        {'candidate-table': ranked, 'candidates-table': ranked}, report.rows
    )
    self.assertEqual(ranked, report.cards['design-details'].copies)
    self.assertEqual(ranked, report.cards['candidates'].copies)
    # The page opens on the recommended candidate.
    selected = re.search(r'var selected = (".*?");', rendered.page)
    self.assertIsNotNone(selected)
    self.assertEqual(ranked[0], json.loads(selected.group(1)))
    # Every card but the data quality one has blocks for every candidate; the
    # data quality checks run once, before the design search.
    self.assertEqual(
        {
            card_id: set() if card_id == 'quality' else set(ranked)
            for card_id, _, _ in _CARDS
        },
        {card_id: card.candidates for card_id, card in report.cards.items()},
    )
    return ranked

  def _assert_exports(
      self,
      report: _ReportParser,
      rendered: _Rendered,
      ranked: Sequence[str],
      cell_groups: Mapping[str, str],
  ) -> None:
    """Checks that the CSV exports of each candidate match its design.

    Args:
      report: The parsed report.
      rendered: The design set and its report.
      ranked: Design IDs of the candidates.
      cell_groups: Group of each treatment cell in the geo exports.
    """
    for design_id in ranked:
      groups = _geo_groups(rendered.design_set.designs[design_id], cell_groups)
      files = report.downloads.get(design_id, {})
      geos_file = f'geox_design_{design_id[:8]}.csv'
      targeting_file = f'geox_targeting_{design_id[:8]}.csv'
      self.assertCountEqual([geos_file, targeting_file], files)
      # Every geo is listed once, in its group.
      geo_rows = _csv_rows(files[geos_file])
      self.assertLen(geo_rows, len(groups))
      self.assertEqual(
          groups, {row['location']: row['group'] for row in geo_rows}
      )
      # Every postal code of every geo is listed once, in the geo's group.
      targeting_rows = _csv_rows(files[targeting_file])
      self.assertCountEqual(
          zip(
              rendered.targeting_map['postal_code'],
              rendered.targeting_map['location'],
          ),
          [(row['postal_code'], row['location']) for row in targeting_rows],
      )
      self.assertEqual(
          set(groups.items()),
          {(row['location'], row['group']) for row in targeting_rows},
      )

  def test_single_cell_holdback_with_kept_quality_flags(self):
    data = _example_data('example_design_data_single_cell.csv')
    design_config = meridian_geox.DesignConfig(
        experiment_duration=datetime.timedelta(days=30),
        design_output_count=3,
        n_candidates=200,
    )
    rendered = _summarize(
        data,
        design_config,
        meridian_geox.Constraints(
            budget_constraint=meridian_geox.Budget(budget=500_000.0)
        ),
        quality_check_config=meridian_geox.QualityCheckConfig(
            exclude_geos_no_response=False, exclude_outlier_dates=False
        ),
        test_start='2020-04-01',
        target_budget=500_000.0,
    )
    report = self._assert_report(rendered)

    # The data quality card suggests constraints that exclude the kept flags.
    copies = report.cards['quality'].copies
    self.assertLen(copies, 1)
    # The snippet comes from this test's own report, so it is safe to run as
    # users would. It keeps the run's constraints, with the budget that
    # run_design normalized per cell, adds the exclusions, and is valid input
    # for the next run.
    namespace = {'geox': meridian_geox, 'pd': pd}
    suggested = eval(copies[0], namespace)  # pylint: disable=eval-used
    self.assertEqual(
        meridian_geox.Constraints(
            excluded_geos={_FLAGGED_GEO},
            excluded_dates={_OUTLIER_DATE},
            budget_constraint={
                'cell_1': meridian_geox.Budget(budget=500_000.0)
            },
        ),
        suggested,
    )
    self.assertEmpty(
        validation.validate_design_input(data, design_config, suggested)
    )

  def test_multi_cell_go_dark_heavy_up(self):
    cell_groups = {'cell_1': 'Treatment 1', 'cell_2': 'Treatment 2'}
    rendered = _summarize(
        _example_data('example_design_data_multi_cell_go_dark_heavy_up.csv'),
        meridian_geox.DesignConfig(
            experiment_duration=datetime.timedelta(days=30),
            experiment_types={
                'cell_1': meridian_geox.ExperimentType.GO_DARK,
                'cell_2': meridian_geox.ExperimentType.HEAVY_UP,
            },
            cell_count=2,
            design_output_count=3,
            n_candidates=200,
        ),
        meridian_geox.Constraints(
            budget_constraint={
                'cell_1': meridian_geox.Budget(budget_pct=-1.0),
                'cell_2': meridian_geox.Budget(budget_pct=1.0),
            },
            max_conversions_percent=0.3,
        ),
        test_start='2020-04-01',
        target_mde=0.05,
        target_cpic=6.5,
    )

    self._assert_report(rendered, cell_groups)

  def test_weekly_holdback(self):
    rendered = _summarize(
        _weekly_data(),
        meridian_geox.DesignConfig(
            experiment_duration=datetime.timedelta(weeks=4),
            time_granularity=meridian_geox.TimeGranularity.WEEKLY,
            design_output_count=3,
            n_candidates=200,
            n_ranked_candidates=20,
        ),
        meridian_geox.Constraints(
            budget_constraint=meridian_geox.Budget(budget=500_000.0),
            max_conversions_percent=0.4,
        ),
        test_start='2023-04-23',
        target_budget=500_000.0,
    )

    self._assert_report(rendered)


if __name__ == '__main__':
  absltest.main()
