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

"""Tests for the GeoX report formatter."""

import base64
import json
import os
import re
import tempfile
import types
from typing import Any, cast

from absl.testing import absltest
from absl.testing import parameterized
import jinja2
import markupsafe
from meridian_geox.visualizations.templates import formatter


_SIMPLE_CHART = json.dumps({
    'mark': 'line',
    'encoding': {
        'x': {'field': 'x', 'type': 'quantitative'},
        'y': {'field': 'y', 'type': 'quantitative'},
    },
})


def _extract_specs(html: str) -> dict[str, Any]:
  match = re.search(
      r'<script type="application/json" id="geox-specs">(.*?)</script>',
      html,
      re.S,
  )
  assert match is not None
  return json.loads(match.group(1))


def _chart_spec(
    chart: dict[str, Any] | None = None, **kwargs
) -> formatter.ChartSpec:
  return formatter.ChartSpec(
      '',
      json.dumps(chart) if chart is not None else _SIMPLE_CHART,
      **kwargs,
  )


def _render(specs) -> str:
  """Renders specs in one card on a page."""
  env = formatter.create_template_env()
  card = formatter.create_card_html(env, formatter.CardSpec('c', 'C'), specs)
  return formatter.create_summary_html(
      env, 'C', [card], subtitle='S', chips=[]
  )


class CsvTest(absltest.TestCase):

  def test_without_formulas(self):
    self.assertEqual(formatter.without_formulas('=SUM(A1)'), "'=SUM(A1)")
    self.assertEqual(formatter.without_formulas(' =SUM(A1)'), "' =SUM(A1)")
    self.assertEqual(formatter.without_formulas('+1'), "'+1")
    # Numbers stay numeric, including negative ones.
    self.assertEqual(formatter.without_formulas('-1'), '-1')
    self.assertEqual(formatter.without_formulas(-0.05), '-0.05')
    self.assertEqual(formatter.without_formulas('-1+A1'), "'-1+A1")
    self.assertEqual(formatter.without_formulas('@cmd'), "'@cmd")
    self.assertEqual(formatter.without_formulas('\tx'), "'\tx")
    self.assertEqual(formatter.without_formulas(' \tBerlin'), "' \tBerlin")
    self.assertEqual(formatter.without_formulas('\x0b=1'), "'\x0b=1")
    self.assertEqual(formatter.without_formulas('\x0c+1'), "'\x0c+1")
    self.assertEqual(
        formatter.without_formulas('\xa0=SUM(A1)'), "'\xa0=SUM(A1)"
    )
    self.assertEqual(formatter.without_formulas('Berlin'), 'Berlin')
    self.assertEqual(formatter.without_formulas(None), '')
    # Numbers the reports format, with or without an interval.
    for text in ('-1,000 [-1,658, -342]', '-5.00%', '-$1,200', '-€2.50'):
      self.assertEqual(formatter.without_formulas(text), text)
    for text in ('-1+1', '-cmd', '-1 [=A1, 2]', '-1,,2', '-1_000', '-inf'):
      self.assertEqual(formatter.without_formulas(text), "'" + text)

  def test_numbers_must_match_whole_cell(self):
    self.assertEqual(formatter.without_formulas('-1.5e3'), '-1.5e3')
    self.assertEqual(formatter.without_formulas('-0.0'), '-0.0')
    self.assertEqual(formatter.without_formulas('-1\n'), "'-1\n")

  def test_to_csv(self):
    csv_text = formatter.to_csv(
        [
            {'location': '501', 'geo_name': '=HYPERLINK("x")'},
            {'location': '502'},
            {'location': 'Berlin, DE\nLine 2', 'geo_name': 'Normal'},
        ],
        ['location', 'geo_name', '=header'],
    )
    self.assertEqual(
        csv_text,
        "location,geo_name,'=header\n"
        '501,"\'=HYPERLINK(""x"")",\n'
        '502,,\n'
        '"Berlin, DE\nLine 2",Normal,\n',
    )


class JsonForScriptTest(absltest.TestCase):

  def test_escapes_script_breakers(self):
    text = formatter.json_for_script({'a': '</script><b>&'})
    self.assertNotIn('<', text)
    self.assertNotIn('>', text)
    self.assertNotIn('&', text)
    self.assertEqual(json.loads(text), {'a': '</script><b>&'})


class SafetyTest(absltest.TestCase):

  def test_json_replaces_nan_and_inf(self):
    text = formatter.json_for_script({'a': float('nan'), 'b': [float('inf')]})
    self.assertEqual(json.loads(text), {'a': None, 'b': [None]})

  def test_json_unwraps_scalars_and_tuples(self):

    class Scalar:  # Stands in for a NumPy scalar.

      def __init__(self, value):
        self.value = value

      def item(self):
        return self.value

    text = formatter.json_for_script({
        'n': Scalar(2),
        'nan': Scalar(float('nan')),
        't': (1.5, float('inf')),
    })
    self.assertEqual(json.loads(text), {'n': 2, 'nan': None, 't': [1.5, None]})

  def test_callout_and_text_reject_non_http_links(self):
    with self.assertRaises(ValueError):
      formatter.CalloutSpec('x', links=[('Bad', 'javascript:alert(1)')])
    with self.assertRaises(ValueError):
      formatter.TextSpec('x', links=[('Bad', 'javascript:alert(1)')])

  def test_button_rejects_unsafe_mime(self):
    for bad in ('text/html', 'image/svg+xml', 'text/csv,injected'):
      with self.assertRaises(ValueError):
        formatter.Button('Download', 'x', mime=cast(Any, bad))

  def test_button_rejects_unknown_action(self):
    with self.assertRaisesRegex(ValueError, 'action'):
      formatter.Button('Run', 'x', action=cast(Any, 'eval'))

  def test_copy_button_rejects_download_fields_and_href(self):
    with self.assertRaisesRegex(ValueError, 'filename or mime'):
      formatter.Button('Copy', 'x', filename='a.csv', action='copy')
    with self.assertRaisesRegex(ValueError, 'filename or mime'):
      formatter.Button('Copy', 'x', mime='text/plain', action='copy')
    button = formatter.Button('Copy', 'x', action='copy')
    self.assertIsNone(button.filename)
    self.assertIsNone(button.mime)
    with self.assertRaisesRegex(ValueError, 'download'):
      _ = button.href

  def test_copy_button_and_code_escape_their_payload(self):
    env = formatter.create_template_env()
    payload = '"><script>alert(1)</script>'
    card = formatter.create_card_html(
        env,
        formatter.CardSpec('c', 'C'),
        [
            formatter.RowSpec(
                [], infos=[formatter.Finding('Use', code=payload)]
            ),
            formatter.ButtonsSpec(
                [formatter.Button('Copy <btn>', payload, action='copy')]
            ),
        ],
    )
    self.assertNotIn('<script>alert(1)', card)
    escaped = '&#34;&gt;&lt;script&gt;alert(1)&lt;/script&gt;'
    self.assertIn(
        f'<p class="info-text">Use <code class="geox-code">{escaped}</code>'
        '</p>',
        card,
    )
    self.assertIn(
        f'<button type="button" class="geox-button" data-copy-text="{escaped}"'
        ' aria-live="polite">Copy &lt;btn&gt;</button>',
        card,
    )
    self.assertNotIn('<a class="geox-button"', card)

  def test_button_rejects_invalid_filename(self):
    for bad in (
        '',
        '.',
        '..',
        '   ',
        'dir/out.csv',
        r'dir\out.csv',
        'a\nb.csv',
        'a\rb.csv',
        'a\x00b.csv',
        'a\x7fb.csv',
        'report.html',
        'REPORT.HTML',
        'report.html.',
        'report.html. ',
        'report.csv.',
        'plot.svg',
        'evil.js',
        'x.out',
        'no_extension',
        '.csv',
    ):
      with self.assertRaises(ValueError):
        formatter.Button('Download', 'x', filename=bad)
    self.assertEqual(
        formatter.Button('Download', 'x', filename=' report.csv ').filename,
        'report.csv',
    )

  def test_legend_item_rejects_non_hex_color(self):
    bad_colors = (
        'red; background-image: url(x)',
        'rgb(0,0,0)',
        '#12',
        '#1234',
        '#12345',
        '#1234567',
        '#12345678',
        '#zzzzzz',
    )
    for bad in bad_colors:
      with self.assertRaises(ValueError):
        formatter.LegendItem(bad, 'Treatment', 5, '50%', 'NYC')

  def test_row_template_escapes_raw_strings(self):
    env = formatter.create_template_env()
    block = formatter.CustomBlockSpec(
        'row.html.jinja', {'specs': ['<script>alert(1)</script>']}
    )
    card = formatter.create_card_html(
        env, formatter.CardSpec('c', 'C'), [block]
    )
    self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;', card)
    self.assertNotIn('<script>alert(1)</script>', card)

  def test_buttons_and_legend_templates_guard_unsafe_and_empty_inputs(self):
    env = formatter.create_template_env()
    unsafe_buttons = formatter.CustomBlockSpec(
        'buttons.html.jinja',
        {
            'buttons': [
                {
                    'href': 'javascript:alert(1)',
                    'filename': 'evil.csv',
                    'label': 'Click',
                },
                {
                    'action': 'copy',
                    'label': 'Missing payload',
                    'href': 'data:text/csv;base64,YQ==',
                },
                {
                    'action': 'copy',
                    'payload': 123,
                    'label': 'Non-string',
                    'href': 'data:text/csv;base64,YQ==',
                },
            ]
        },
    )
    unsafe_legend = formatter.CustomBlockSpec(
        'legend.html.jinja',
        {
            'items': [{
                'color': 'red; background-image: url(x)',
                'title': 'Treat',
                'count': 1,
                'share': '10%',
                'names': '',
            }]
        },
    )
    card = formatter.create_card_html(
        env,
        formatter.CardSpec('c', 'C'),
        [unsafe_buttons, unsafe_legend],
    )
    self.assertNotIn('javascript:', card)
    self.assertNotIn('<a class="geox-button"', card)
    self.assertNotIn('<button', card)
    self.assertNotIn('background-image', card)
    self.assertIn('geox-dot', card)

    empty_card = formatter.create_card_html(
        env,
        formatter.CardSpec('empty', 'Empty'),
        [formatter.ButtonsSpec([]), formatter.LegendSpec([])],
    )
    self.assertNotIn('geox-buttons', empty_card)
    self.assertNotIn('geox-legend', empty_card)


class SpecTest(absltest.TestCase):

  def test_defaults(self):
    callout = formatter.CalloutSpec(
        'x', links=[('Docs', 'https://example.com')]
    )
    self.assertEqual(callout.tone, 'info')
    self.assertEqual(callout.report_view, 'all_views')
    self.assertIsNone(callout.candidate)
    self.assertEqual(list(callout.links), [('Docs', 'https://example.com')])
    table = formatter.TableSpec(['a'], [['1']])
    self.assertEqual(table.id, '')
    self.assertEqual(table.title, '')
    self.assertFalse(table.selectable)

  def test_download_button_has_filename(self):
    self.assertEqual(formatter.Button('CSV', 'a,b').filename, 'download.csv')

  def test_button_href_round_trips_payload(self):
    cases: tuple[tuple[formatter.DownloadMime, str, str], ...] = (
        ('text/csv', 'a,b\n1,2', 'x.csv'),
        ('text/plain', 'plain text', 'x.txt'),
        ('application/json', '{"ok":true}', 'x.json'),
    )
    for mime, payload, filename in cases:
      button = formatter.Button('Download', payload, filename, mime=mime)
      prefix = f'data:{mime};charset=utf-8;base64,'
      self.assertTrue(button.href.startswith(prefix))
      decoded = base64.b64decode(button.href[len(prefix) :]).decode('utf-8')
      self.assertEqual(decoded, payload)


class PageTest(absltest.TestCase):

  def _page(self):
    return formatter._Page()

  def test_only_data_url_data_uris_are_hoisted(self):
    uri = 'data:application/json;base64,' + 'A' * formatter.HOIST_MIN_CHARS
    img_uri = 'data:image/png;base64,' + 'A' * formatter.HOIST_MIN_CHARS
    https_url = 'https://example.com/' + 'A' * formatter.HOIST_MIN_CHARS
    spec = self._page().hoist({
        'data': {'url': uri, 'values': [{'url': uri}]},
        'layer': [{'data': [{'url': uri}]}],
        'mark': {'type': 'image', 'url': img_uri},
        'datasets': {'shared': [{'url': uri}]},
        'remote': {'data': {'url': https_url}},
    })
    self.assertTrue(spec['data']['url'].startswith(formatter.RESOURCE_PREFIX))
    self.assertEqual(spec['data']['values'][0]['url'], uri)
    self.assertTrue(
        spec['layer'][0]['data'][0]['url'].startswith(formatter.RESOURCE_PREFIX)
    )
    self.assertEqual(spec['mark']['url'], img_uri)
    self.assertEqual(spec['datasets']['shared'][0]['url'], uri)
    self.assertEqual(spec['remote']['data']['url'], https_url)

  def test_hoists_large_data_uris_once(self):
    payload = base64.b64encode(b'x' * 2000).decode()
    uri = 'data:application/json;base64,' + payload
    page = self._page()
    hoisted = page.hoist({'data': {'url': uri}, 'b': {'data': {'url': uri}}})
    self.assertLen(page.resources, 1)
    pointer = hoisted['data']['url']
    self.assertTrue(pointer.startswith(formatter.RESOURCE_PREFIX))
    self.assertEqual(hoisted['b']['data']['url'], pointer)

  def test_keeps_small_values_and_hoists_at_threshold(self):
    prefix = 'data:,{}'
    below = prefix + ' ' * (formatter.HOIST_MIN_CHARS - len(prefix) - 1)
    exact = prefix + ' ' * (formatter.HOIST_MIN_CHARS - len(prefix))
    page = self._page()
    self.assertEqual(
        page.hoist({'data': {'url': below}}), {'data': {'url': below}}
    )
    self.assertEmpty(page.resources)
    hoisted = page.hoist({'data': {'url': exact}})
    self.assertTrue(
        hoisted['data']['url'].startswith(formatter.RESOURCE_PREFIX)
    )
    self.assertLen(page.resources, 1)

  def test_requires_created_environment(self):
    with self.assertRaises(ValueError):
      formatter.create_card_html(
          jinja2.Environment(), formatter.CardSpec('c', 'C'), []
      )
    with self.assertRaises(ValueError):
      formatter.create_summary_html(
          jinja2.Environment(), 'T', [], subtitle='S', chips=[]
      )

  def test_renders_card_blocks_into_the_page(self):
    env = formatter.create_template_env()
    banner = formatter.CustomBlockSpec(
        'option_banner.html.jinja',
        {'warn': True, 'name': 'Option 1', 'narrative': 'Detects 1.3%.',
         'learn_more_url': 'https://example.com/doc'},
        candidate='d1',
    )
    tiles = formatter.StatsSectionSpec(
        [
            formatter.StatsSpec(
                'Feasibility', 'High chance', detail='99% chance',
                tone='success',
            ),
            formatter.StatsSpec('MDE', '1.3%', note='90% CI 1.1% to 1.5%'),
        ],
        candidate='d2',
    )
    analyst = formatter.StatsSectionSpec(
        [formatter.StatsSpec('Analyst only', 'x')], report_view='full_only'
    )
    note = formatter.CalloutSpec('Inspecting Option 2', candidate='d2')
    card = formatter.create_card_html(
        env,
        formatter.CardSpec(
            'recommended', 'Recommended design', report_view='full_only',
            cue='Select one',
        ),
        [banner, None, tiles, note, analyst],
    )
    for text in ('Option 1', 'Detects 1.3%.', 'href="https://example.com/doc"',
                 '<card id="recommended" data-report-view="full_only">',
                 '<div data-report-view="all_views" data-candidate="d1">',
                 '<stats-section data-report-view="full_only">',
                 '<stats class="geox-tone-success">', 'Feasibility',
                 'High chance', '99% chance', '<card-cue>Select one</card-cue>',
                 'Inspecting Option 2', 'data-candidate="d1"',
                 'class="geox-banner geox-banner-warn"',
                 '<stats-note>90% CI 1.1% to 1.5%</stats-note>'):
      self.assertIn(text, card)
    self.assertIn(
        '<stats-section data-report-view="all_views" data-candidate="d2">',
        card,
    )
    self.assertNotIn('geox-candidate', card)
    plain_card = formatter.create_card_html(
        env, formatter.CardSpec('plain', 'Plain design'), []
    )
    self.assertIn('<card id="plain" data-report-view="all_views">', plain_card)
    self.assertNotIn('<card-cue>', plain_card)
    page = formatter.create_summary_html(
        env, 'GeoX experiment design', [card],
        subtitle='Pick a design.',
        chips=[formatter.ChipSpec('Region', 'US')],
    )
    self.assertIn('<card id="recommended"', page.split('<cards>', 1)[1])
    self.assertIn('<span>Region:</span> US', page)

  def test_executive_only_scoping_and_full_view_query_param(self):
    env = formatter.create_template_env()
    exec_block = formatter.StatsSectionSpec(
        [formatter.StatsSpec('Executive only', 'y')],
        report_view='executive_only',
    )
    card = formatter.create_card_html(
        env,
        formatter.CardSpec(
            'exec-card', 'Executive card', report_view='executive_only',
        ),
        [exec_block],
    )
    self.assertIn(
        '<card id="exec-card" data-report-view="executive_only">', card
    )
    self.assertIn('<stats-section data-report-view="executive_only">', card)
    page = formatter.create_summary_html(
        env, 'GeoX', [card], subtitle='S', chips=[],
    )
    self.assertIn(
        'body[data-geox-view="full_only"] '
        '[data-report-view="executive_only"] { display: none !important; }',
        page,
    )
    self.assertIn(
        "initialView === 'full' || initialView === 'full_only'", page
    )

  def test_escapes_user_text(self):
    env = formatter.create_template_env()
    tiles = formatter.StatsSectionSpec(
        [
            formatter.StatsSpec(
                '<script>alert(1)</script>', 'A & B', detail='"quoted"'
            ),
        ],
        candidate='d" onclick="alert(1)',
    )
    card = formatter.create_card_html(
        env,
        formatter.CardSpec('c', 'Title <b>', cue='Pick <1> & "done"'),
        [tiles],
    )
    page = formatter.create_summary_html(
        env, 'Design <report>', [card], subtitle='"sub" & more', chips=[]
    )
    self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;', page)
    self.assertNotIn('<script>alert(1)</script>', page)
    self.assertIn('A &amp; B', page)
    self.assertIn('&#34;quoted&#34;', page)
    self.assertIn('Title &lt;b&gt;', page)
    self.assertIn('Pick &lt;1&gt; &amp; &#34;done&#34;', page)
    self.assertIn('data-candidate="d&#34; onclick=&#34;alert(1)"', page)
    self.assertIn('Design &lt;report&gt;', page)
    self.assertIn('&#34;sub&#34; &amp; more', page)

  def test_doc_link_drops_non_http_urls(self):
    env = formatter.create_template_env()
    banner = formatter.CustomBlockSpec(
        'option_banner.html.jinja',
        {'warn': False, 'name': 'Option 1', 'narrative': 'x',
         'learn_more_url': 'javascript:alert(1)'},
    )
    card = formatter.create_card_html(
        env, formatter.CardSpec('c', 'C'), [banner]
    )
    self.assertNotIn('javascript:', card)
    self.assertNotIn('Learn more', card)


class CreateSummaryHtmlTest(absltest.TestCase):

  def _html(self) -> str:
    env = formatter.create_template_env()
    card = formatter.create_card_html(
        env,
        formatter.CardSpec('summary', 'Summary <title>', cue='Select one'),
        [
            formatter.TextSpec('<script>alert(1)</script>'),
            formatter.StatsSectionSpec(
                [formatter.StatsSpec('Lift', '+5%', note='90% CI: 1% to 9%')]
            ),
            formatter.CalloutSpec('Careful', title='Note', tone='warning'),
            formatter.TableSpec(
                ['Option', 'MDE'],
                [['Option 1', '2%'], ['Option 2', '3%']],
                row_ids=['a', 'b'],
                selectable=True,
            ),
            formatter.LegendSpec(
                [formatter.LegendItem('#1A73E8', 'Treatment', 10, '50%', 'NYC')]
            ),
            formatter.SectionSpec(
                title='Checks',
                checks=[{'status': 'pass', 'text': 'Fit OK', 'detail': '0.9'}],
                paragraphs=[{'label': 'Note', 'text': 'Body'}],
            ),
            _chart_spec(
                reading_guide='Guide',
                candidate='a',
                errors=['One err'],
                warnings=['One warn'],
                infos=['One note'],
            ),
            None,
            formatter.ButtonsSpec([
                formatter.Button('Download', 'a,b\n1,2\n', 'g.csv'),
            ]),
            formatter.TextSpec('Analyst only', report_view='full_only'),
            formatter.RowSpec(
                [formatter.TextSpec('left'), None, formatter.TextSpec('right')]
            ),
        ],
    )
    return formatter.create_summary_html(
        env,
        'Design <report>',
        [card],
        subtitle='Sub',
        chips=[formatter.ChipSpec('Cells', '1')],
        default_candidate='a',
    )

  def test_structure(self):
    html = self._html()
    self.assertIn('<card id="summary" data-report-view="all_views">', html)
    self.assertIn('data-geox-view="all_views"', html)
    self.assertIn('data-report-view="full_only"', html)
    self.assertIn('data-design-id="a"', html)
    self.assertIn(
        '<chart data-report-view="all_views" data-candidate="a"'
        ' class="geox-chart-frame">',
        html,
    )
    self.assertIn('<div class="geox-row">', html)
    self.assertIn('<p data-report-view="all_views">left</p>', html)
    self.assertIn('<p data-report-view="all_views">right</p>', html)
    self.assertIn('<stats-section', html)
    self.assertIn('<chips>', html)
    self.assertIn('download="g.csv"', html)
    self.assertIn('Save Executive PDF', html)
    self.assertIn('Select one', html)
    self.assertIn('How to read', html)
    self.assertIn('.geox-half-chart { max-width: calc(50% - 12px); }', html)
    self.assertIn(
        '@container (width < 744px) { .geox-half-chart { max-width: 100%; } }',
        html,
    )
    self.assertIn(
        'card-blocks { container-type: inline-size; display: block; }', html
    )
    self.assertIn('style="background:#1A73E8"', html)
    self.assertIn('10 geos, 50% of conversions', html)
    self.assertIn('Fit OK', html)
    self.assertIn('One err', html)
    self.assertIn('One warn', html)
    self.assertIn('One note', html)
    self.assertIn('.geox-row > *', html)
    self.assertIn(
        '.geox-header-actions, card-cue, chart-tools, .geox-buttons', html
    )
    self.assertIn(
        '.geox-dot { -webkit-print-color-adjust: exact;'
        ' print-color-adjust: exact; }',
        html,
    )
    self.assertIn("document.querySelectorAll('[data-copy-text]')", html)
    specs = _extract_specs(html)
    self.assertEqual(list(specs), ['geox-chart-1'])
    self.assertEqual(specs['geox-chart-1']['mark'], 'line')

  def test_hoists_resources(self):
    payload = json.dumps({'type': 'FeatureCollection', 'pad': 'x' * 2000})
    uri = (
        'data:application/json;base64,'
        + base64.b64encode(payload.encode()).decode()
    )
    chart = {
        'data': {'url': uri, 'format': {'type': 'json'}},
        'mark': 'geoshape',
    }
    html = _render([_chart_spec(chart), _chart_spec(chart)])
    self.assertEqual(html.count('id="geox-resource-'), 1)
    self.assertEqual(html.count(uri), 1)
    specs = _extract_specs(html)
    self.assertTrue(
        specs['geox-chart-1']['data']['url'].startswith(
            formatter.RESOURCE_PREFIX
        )
    )

  def test_chart_ids(self):
    explicit = formatter.ChartSpec('geox-chart-2', _SIMPLE_CHART)
    html = _render([explicit, _chart_spec()])
    self.assertIn('id="geox-chart-2"', html)
    # Auto IDs skip the explicit one.
    self.assertEqual(
        list(_extract_specs(html)), ['geox-chart-2', 'geox-chart-3']
    )
    self.assertNotIn('<chart-description', html)
    self.assertNotIn('<chart-tools>', html)
    self.assertNotIn('<errors>', html)
    self.assertNotIn('<warnings>', html)
    self.assertNotIn('<infos>', html)

  def test_duplicate_chart_id_raises(self):
    env = formatter.create_template_env()
    chart = formatter.ChartSpec('same', _SIMPLE_CHART)
    with self.assertRaisesRegex(ValueError, 'Duplicate element id'):
      formatter.create_card_html(
          env, formatter.CardSpec('c', 'C'), [chart, chart]
      )

  def test_duplicate_table_id_raises(self):
    chart = formatter.ChartSpec('same', _SIMPLE_CHART)
    table = formatter.TableSpec(['a'], [['1']], id='same')
    for specs in ([table, table], [chart, table], [table, chart]):
      with self.subTest(kinds=[type(spec).__name__ for spec in specs]):
        env = formatter.create_template_env()
        with self.assertRaisesRegex(ValueError, "Duplicate element id 'same'"):
          formatter.create_card_html(env, formatter.CardSpec('c', 'C'), specs)

  def test_auto_chart_id_skips_table_ids(self):
    html = _render([
        formatter.TableSpec(['a'], [['1']], id='geox-chart-1'),
        _chart_spec(),
    ])
    self.assertIn('<chart-embed id="geox-chart-2">', html)

  def test_reused_env_resets_after_create_summary_html(self):
    env = formatter.create_template_env()
    payload = json.dumps({'type': 'FeatureCollection', 'pad': 'x' * 2000})
    uri = (
        'data:application/json;base64,'
        + base64.b64encode(payload.encode()).decode()
    )
    chart = json.dumps(
        {'data': {'url': uri, 'format': {'type': 'json'}}, 'mark': 'geoshape'}
    )
    card1 = formatter.create_card_html(
        env,
        formatter.CardSpec('c1', 'C1'),
        [formatter.ChartSpec('first-id', chart)],
    )
    html1 = formatter.create_summary_html(
        env, 'One', [card1], subtitle='S', chips=[]
    )
    self.assertEqual(list(_extract_specs(html1)), ['first-id'])
    self.assertEqual(html1.count('id="geox-resource-'), 1)

    card2 = formatter.create_card_html(
        env,
        formatter.CardSpec('c2', 'C2'),
        [formatter.ChartSpec('first-id', _SIMPLE_CHART)],
    )
    html2 = formatter.create_summary_html(
        env, 'Two', [card2], subtitle='S', chips=[]
    )
    self.assertEqual(list(_extract_specs(html2)), ['first-id'])
    self.assertEqual(html2.count('id="geox-resource-'), 0)

  def test_collapsed_table(self):
    html = _render([
        formatter.TableSpec(
            ['a'],
            [['1']],
            title='Geos',
            row_tones=['info'],
            collapsed_summary='Show all geos',
        )
    ])
    self.assertIn('<summary>Show all geos</summary>', html)
    self.assertIn('geox-row-info', html)
    self.assertIn('<thead>', html)
    self.assertIn('<tbody>', html)

  def test_selectable_table_uses_row_select_button(self):
    html = _render([
        formatter.TableSpec(
            ['Option', 'MDE'],
            [['Option 1', '2%'], ['Other', '3%']],
            title='Candidates',
            row_ids=['cand1', ''],
            selectable=True,
        )
    ])
    self.assertIn(
        '<tr class="chart-table-row-values" data-design-id="cand1">', html
    )
    self.assertIn(
        '<td><button type="button" class="geox-row-select"'
        ' aria-pressed="false">Option 1</button></td>',
        html,
    )
    self.assertIn(
        "button.setAttribute('aria-pressed', String(isSelected))", html
    )
    self.assertIn('<td>2%</td>', html)
    self.assertIn('<td>Other</td>', html)
    self.assertNotIn('role="button"', html)
    self.assertEqual(html.count('class="geox-row-select"'), 1)
    self.assertIn(
        '.geox-selectable tr[data-design-id]:not(.geox-selected):hover', html
    )
    self.assertNotIn("row.addEventListener('keydown'", html)

  def test_row_spec_registers_nested_charts(self):
    html = _render([
        formatter.RowSpec([
            _chart_spec(),
            formatter.LegendSpec([
                formatter.LegendItem('#abc', 'Solo', 1, '10%', ''),
            ]),
        ])
    ])
    self.assertEqual(list(_extract_specs(html)), ['geox-chart-1'])
    self.assertIn('1 geo, 10% of conversions', html)
    self.assertNotIn('<span class="geox-detail">', html)

  def test_table_findings_and_row_tones(self):
    html = _render([
        formatter.TableSpec(
            ['Option', 'MDE'],
            [['A', '1%'], ['B', '2%'], ['C', '3%']],
            title='Findings',
            row_tones=['success', 'warning', 'error'],
            errors=['Bad <err>'],
            warnings=['Check <warn>'],
            infos=['Note <info>'],
        )
    ])
    for expected in (
        'geox-row-success',
        'geox-row-warning',
        'geox-row-error',
        '<errors>',
        'Bad &lt;err&gt;',
        '<warnings>',
        'Check &lt;warn&gt;',
        '<infos>',
        'Note &lt;info&gt;',
    ):
      self.assertIn(expected, html)

  def test_row_spec_scoping(self):
    html = _render([
        formatter.RowSpec(
            [formatter.TextSpec('Only analyst')],
            report_view='full_only',
            candidate='cand1',
        )
    ])
    self.assertIn(
        '<div data-report-view="full_only" data-candidate="cand1">', html
    )

  def test_row_spec_findings_render_above_row(self):
    html = _render([
        formatter.RowSpec(
            [formatter.TextSpec('Left'), formatter.TextSpec('Right')],
            errors=['Bad <err>'],
            warnings=['Check <warn>'],
            infos=['Note <info>'],
        )
    ])
    for expected in (
        '<errors>',
        'Bad &lt;err&gt;',
        '<warnings>',
        'Check &lt;warn&gt;',
        '<infos>',
        'Note &lt;info&gt;',
    ):
      self.assertIn(expected, html)
    self.assertLess(
        html.index('Bad &lt;err&gt;'), html.index('<div class="geox-row">')
    )
    self.assertLess(
        html.index('Note &lt;info&gt;'), html.index('<div class="geox-row">')
    )

  def test_row_spec_rejects_non_sequence_findings(self):
    with self.assertRaisesRegex(TypeError, 'RowSpec warnings'):
      formatter.RowSpec(
          [formatter.TextSpec('Left')], warnings=cast(Any, 'not a sequence')
      )

  def test_findings_description_and_reading_guide(self):
    html = _render([
        _chart_spec(
            description='Big <win>',
            reading_guide='Read <this>',
            errors=['Bad <err>'],
            warnings=['Check <this>'],
            infos=['FYI <note>'],
            css_class='geox-simulator',
            candidate='cand1',
        )
    ])
    self.assertIn('→ Big &lt;win&gt;', html)
    self.assertIn('<div class="geox-chart-footer">', html)
    self.assertIn('Read &lt;this&gt;', html)
    self.assertIn('How to read', html)
    self.assertIn('<errors>', html)
    self.assertIn('Bad &lt;err&gt;', html)
    self.assertIn('<warnings>', html)
    self.assertIn('Check &lt;this&gt;', html)
    self.assertIn('<infos>', html)
    self.assertIn('FYI &lt;note&gt;', html)
    self.assertIn(
        '<chart data-report-view="all_views" data-candidate="cand1"'
        ' class="geox-chart-frame geox-simulator">',
        html,
    )
    self.assertNotIn('geox-candidate', html)

  def test_hardened_vega_embed_script(self):
    html = _render([_chart_spec()])
    self.assertIn('editor: false', html)
    self.assertIn('if (!r.ok)', html)
    self.assertIn('/^https:\\/\\//.test(url)', html)
    self.assertIn("SELECTION_SIGNAL = 'geox_selected_design'", html)
    self.assertIn('.vega-bindings', html)
    self.assertIn('(spec.usermeta || {}).geoxControls', html)
    self.assertIn("output.className = 'geox-control-value'", html)
    # The label points at the slider only; outputs and buttons go beside it.
    self.assertIn('label.htmlFor = input.id', html)
    self.assertIn('output.htmlFor = input.id', html)
    self.assertIn("'geox-control-' + chartId + '-' + input.name", html)
    self.assertIn('bind.appendChild(output)', html)
    self.assertIn('input.focus({preventScroll: true})', html)
    # A styling failure keeps Vega's controls and the chart.
    self.assertRegex(html, r'try \{\s*styleControls\(bindings, ')
    self.assertRegex(
        html, r'geoxControls \|\| \{\}, id\);\s*\} catch \(e\) \{\}'
    )
    # Capped cells show the cap in the spend readout and follow the active
    # candidate and cell.
    self.assertIn("view.signal('sim_cell')", html)
    self.assertIn("[SELECTION_SIGNAL, 'sim_cell']", html)
    # Shared blocks listed in data-hidden-for hide while one is selected.
    self.assertIn("querySelectorAll('[data-hidden-for]')", html)
    self.assertNotIn('innerHTML', html)

  def test_hidden_for_renders_an_escaped_json_attribute(self):
    html = _render([
        _chart_spec(hidden_for=('d1', "d'2")),
        formatter.CalloutSpec(text='Tip', hidden_for=('d1',)),
        formatter.TextSpec(text='Shared'),
    ])
    self.assertIn("""data-hidden-for='["d1", "d\\u00272"]'""", html)
    self.assertIn("""data-hidden-for='["d1"]'""", html)
    self.assertEqual(html.count('data-hidden-for='), 2)

  def test_custom_block_reserves_hidden_for(self):
    with self.assertRaisesRegex(ValueError, 'hidden_for'):
      formatter.CustomBlockSpec(
          template='x.html.jinja', params={'hidden_for': 1}
      )

  def test_table_reading_guide(self):
    html = _render([
        formatter.TableSpec(
            ['Option'],
            [['1']],
            id='ranked',
            selectable=True,
            row_ids=['a'],
            candidate_descriptions={'a': 'Takeaway'},
            reading_guide='Read <this>',
        )
    ])
    for expected in (
        '<div class="geox-chart-footer">',
        'aria-controls="ranked-tip">ⓘ How to read</button>',
        '<span class="geox-guide-pop" id="ranked-tip">Read &lt;this&gt;</span>',
        (
            '<div class="geox-guide-inline"><strong>How to read:</strong>'
            ' Read &lt;this&gt;</div>'
        ),
        'chart-table table.geox-selectable { border-collapse: separate;',
        # The cells carry the selected fill, inside the rounded corners.
        '.geox-selectable tr.geox-selected td { background:',
    ):
      self.assertIn(expected, html)
    self.assertLess(
        html.index('→ Takeaway'), html.index('aria-controls="ranked-tip"')
    )

  def test_write_html(self):
    tmp = self.enter_context(tempfile.TemporaryDirectory())
    path = formatter.write_html('<html></html>', 'out.html', tmp)
    self.assertEqual(path, os.path.join(tmp, 'out.html'))
    with open(path) as f:
      self.assertEqual(f.read(), '<html></html>')
    # An empty filepath writes to the current directory.
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(tmp)
    self.assertEqual(
        formatter.write_html('x', 'cwd.html', ''), os.path.join('.', 'cwd.html')
    )
    self.assertTrue(os.path.exists(os.path.join(tmp, 'cwd.html')))
    with self.assertRaises(ValueError):
      formatter.write_html('x', '', tmp)

  def test_template_env_trims_block_whitespace(self):
    env = formatter.create_template_env()
    self.assertTrue(env.trim_blocks)
    self.assertTrue(env.lstrip_blocks)
    template = env.from_string(
        '<ul>\n  {% for x in xs %}\n<li>{{ x }}</li>\n  {% endfor %}\n</ul>'
    )
    self.assertEqual(
        template.render(xs=[1, 2]), '<ul>\n<li>1</li>\n<li>2</li>\n</ul>'
    )

  def test_iframe_escapes_page(self):
    frame = formatter.iframe('<html><body data-x="1">"hi"</body></html>', 600)
    self.assertTrue(frame.startswith('<iframe srcdoc="&lt;html&gt;'))
    self.assertIn('&#34;hi&#34;', frame)
    self.assertIn('height:600px', frame)
    self.assertIn('allow-scripts', frame)
    self.assertNotIn('allow-same-origin', frame)
    with self.assertRaises(ValueError):
      formatter.iframe('<html></html>', 0)

  def test_iframe_escapes_markup_input(self):
    frame = formatter.iframe(markupsafe.Markup('<div class="x">'), 600)
    self.assertIn('srcdoc="&lt;div class=&#34;x&#34;&gt;"', frame)

  def test_write_html_creates_nested_directories(self):
    root = self.enter_context(tempfile.TemporaryDirectory())
    path = formatter.write_html('x', 'r.html', os.path.join(root, 'a', 'b'))
    self.assertTrue(os.path.exists(path))

  def test_undefined_template_variables_raise(self):
    env = formatter.create_template_env()
    with self.assertRaises(jinja2.UndefinedError):
      env.from_string('{{ missing }}').render()

  def test_chart_embed_and_reading_guide_safeguards(self):
    html = _render([_chart_spec(reading_guide='Read this')])
    self.assertIn("k === 'values' || k === 'datasets'", html)
    self.assertIn("key === 'data'", html)
    self.assertIn('resourceCache', html)
    self.assertIn('remoteCache[url].then(JSON.parse)', html)
    self.assertIn("throw new Error('Invalid data URI')", html)
    self.assertIn("tip.classList.toggle('geox-dismissed', !open)", html)
    self.assertIn(
        "!tip.contains(event.relatedTarget) && !tip.matches(':hover')", html
    )
    self.assertIn("!tip.matches(':focus-within')", html)
    self.assertIn("event.target.closest('.geox-guide-tip')", html)
    self.assertNotIn('specs[id] = full;', html)
    self.assertIn('Vega library failed to load.', html)
    self.assertIn(
        "item.datum.design_id != null && item.datum.design_id !== ''", html
    )
    self.assertIn('geox-dismissed', html)
    self.assertIn('aria-controls="geox-chart-1-tip"', html)
    self.assertNotIn('aria-describedby=', html)
    self.assertNotIn('role="tooltip"', html)
    self.assertIn("body[data-geox-view='all_views'] chart-tools", html)
    self.assertIn("if (url.indexOf('data:') === 0) { url = ''; }", html)
    self.assertNotRegex(html, r'chart-embed\s*\{[^}]*overflow:\s*hidden')

  def test_copy_button_script_and_style_safeguards(self):
    html = _render([
        formatter.ButtonsSpec([formatter.Button('Copy', 'x', action='copy')])
    ])
    for expected in (
        'navigator.clipboard.writeText',
        "window.origin !== 'null'",
        "area.style.top = '0';",
        'area.focus({preventScroll: true});',
        'area.setSelectionRange(0, area.value.length);',
        "document.execCommand('copy')",
        'active.focus({preventScroll: true});',
        'clearTimeout(resetTimer);',
        '.geox-code {',
        '.geox-buttons, .geox-button,',
    ):
      self.assertIn(expected, html)
    self.assertNotIn('a.geox-button', html)


class SpecValidationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (
          'chart_findings',
          lambda: _chart_spec(infos=cast(Any, [123])),
          'Chart infos entries must be strings or Finding',
      ),
      (
          'table_findings',
          lambda: formatter.TableSpec(['Col'], [['1']], errors=cast(Any, [1])),
          'Table errors entries must be strings or Finding',
      ),
      (
          'row_findings',
          lambda: formatter.RowSpec([], warnings=cast(Any, [None])),
          'RowSpec warnings entries must be strings or Finding',
      ),
      (
          'finding_text',
          lambda: formatter.Finding(cast(Any, 123)),
          'Finding text',
      ),
      (
          'finding_code',
          lambda: formatter.Finding('Use', code=cast(Any, 123)),
          'Finding code',
      ),
      (
          'finding_buttons',
          lambda: formatter.Finding(
              'Use', buttons=cast(Any, ['not a button'])
          ),
          'Finding buttons',
      ),
      (
          'button_payload',
          lambda: formatter.Button('Copy', cast(Any, 123), action='copy'),
          'Button payload',
      ),
  )
  def test_findings_reject_wrong_types(self, build, message):
    with self.assertRaisesRegex(TypeError, message):
      build()

  def test_findings_are_stored_as_tuples(self):
    button = formatter.Button('Copy', 'x', action='copy')
    buttons = [button]
    finding = formatter.Finding('Use', buttons=buttons)
    infos: list[str | formatter.Finding] = ['Note', finding]
    chart = _chart_spec(infos=infos)
    buttons.append(button)
    infos.append('Extra')
    self.assertEqual(finding.buttons, (button,))
    self.assertEqual(chart.infos, ('Note', finding))

  def test_callout_links_are_stored_as_tuple(self):
    links = [('Docs', 'https://example.com')]
    spec = formatter.CalloutSpec('x', links=links)
    links.append(('More', 'https://example.org'))
    self.assertEqual(spec.links, (('Docs', 'https://example.com'),))

  def test_container_specs_store_sequences_as_tuples(self):
    buttons = [formatter.Button('CSV', 'a,b')]
    buttons_spec = formatter.ButtonsSpec(buttons)
    buttons.append(formatter.Button('Extra', 'c,d'))
    self.assertIsInstance(buttons_spec.buttons, tuple)
    self.assertLen(buttons_spec.buttons, 1)

    items = [formatter.LegendItem('#1A73E8', 'Treat', 2, '50%', 'NYC')]
    legend_spec = formatter.LegendSpec(items)
    items.append(formatter.LegendItem('#34A853', 'Ctrl', 2, '50%', 'LA'))
    self.assertIsInstance(legend_spec.items, tuple)
    self.assertLen(legend_spec.items, 1)

    children: list[formatter.Spec | None] = [formatter.TextSpec('Left')]
    row_spec = formatter.RowSpec(children)
    children.append(formatter.TextSpec('Right'))
    self.assertIsInstance(row_spec.specs, tuple)
    self.assertLen(row_spec.specs, 1)

  def test_container_specs_reject_wrong_element_types(self):
    with self.assertRaisesRegex(TypeError, 'Button'):
      formatter.ButtonsSpec(cast(Any, [{'href': 'javascript:alert(1)'}]))
    with self.assertRaisesRegex(TypeError, 'LegendItem'):
      formatter.LegendSpec(cast(Any, [{'color': 'red'}]))
    with self.assertRaisesRegex(TypeError, 'sequence of items'):
      formatter.RowSpec(cast(Any, 'abc'))
    with self.assertRaisesRegex(TypeError, 'Spec instances or None'):
      formatter.RowSpec(cast(Any, [formatter.Button('x', 'y')]))
    with self.assertRaisesRegex(TypeError, 'Spec instances or None'):
      formatter.RowSpec(cast(Any, [formatter.StatsSpec('T', '1')]))

  def test_legend_custom_share_label_and_xss(self):
    items = [formatter.LegendItem('#1A73E8', 'Treatment', 5, '50%', 'NYC')]
    html = _render([
        formatter.LegendSpec(items, share_label='conversion value'),
    ])
    self.assertIn('5 geos, 50% of conversion value', html)

    xss_html = _render([
        formatter.LegendSpec(items, share_label='<script>alert(1)</script>'),
    ])
    self.assertIn(
        '5 geos, 50% of &lt;script&gt;alert(1)&lt;/script&gt;', xss_html
    )
    self.assertNotIn('<script>alert(1)</script>', xss_html)

  @parameterized.named_parameters(
      ('empty', ''),
      ('whitespace', '   '),
      ('int', 123),
      ('none', None),
  )
  def test_legend_rejects_invalid_share_label(self, bad_label: Any):
    items = [formatter.LegendItem('#1A73E8', 'Treatment', 5, '50%', 'NYC')]
    with self.assertRaisesRegex(ValueError, 'share_label'):
      formatter.LegendSpec(items, share_label=bad_label)

  def test_template_params_reject_reserved_keys(self):
    for key in ('report_view', 'candidate'):
      with self.assertRaisesRegex(ValueError, key):
        formatter.CustomBlockSpec('x.html.jinja', {key: 'y'})
    formatter.CustomBlockSpec('x.html.jinja', {'name': 'y'})

  def test_callout_and_stats_reject_unsupported_tones(self):
    with self.assertRaisesRegex(ValueError, 'Unsupported Callout tone'):
      formatter.CalloutSpec('x', tone='warn')  # type: ignore[arg-type]
    with self.assertRaisesRegex(ValueError, 'Unsupported Stats tone'):
      formatter.StatsSpec('Title', '10', tone='fail')  # type: ignore[arg-type]


class TableSpecTest(parameterized.TestCase):

  def test_valid(self):
    headers = ['a']
    rows = [['1'], ['2']]
    row_ids = ['x', 'y']
    table = formatter.TableSpec(
        headers, rows, row_ids=row_ids, selectable=True, row_tones=['info'] * 2
    )
    headers.append('b')
    rows[0].append('extra')
    row_ids.append('z')
    self.assertEqual(table.column_headers, ('a',))
    self.assertEqual(table.row_values, (('1',), ('2',)))
    self.assertEqual(table.row_ids, ('x', 'y'))

  @parameterized.named_parameters(
      (
          'row_shorter_than_headers',
          dict(column_headers=['a', 'b'], row_values=[['1']]),
          'column_headers',
      ),
      ('too_few_row_ids', dict(row_ids=['x']), 'row_ids'),
      ('too_few_row_tones', dict(row_tones=['info']), 'row_tones'),
      ('selectable_without_row_ids', dict(selectable=True), 'row_ids'),
      (
          'reading_guide_without_id',
          dict(id='', reading_guide='Read'),
          'reading_guide need an id',
      ),
      (
          'unsupported_first_tone',
          dict(row_tones=['warn', 'info']),
          'Unsupported Table row tone',
      ),
      (
          'unsupported_last_tone',
          dict(row_tones=['info', 'warn']),
          'Unsupported Table row tone',
      ),
  )
  def test_rejects_invalid_values(self, overrides, message):
    kwargs = dict(
        column_headers=['a'], row_values=[['1'], ['2']], title='T', id='t'
    )
    with self.assertRaisesRegex(ValueError, message):
      formatter.TableSpec(**(kwargs | overrides))

  @parameterized.named_parameters(
      ('string_headers', dict(column_headers='ab', row_values=[['1', '2']])),
      ('string_rows', dict(column_headers=['a'], row_values='1')),
      ('string_row', dict(column_headers=['a', 'b'], row_values=['12'])),
      (
          'string_warnings',
          dict(column_headers=['a'], row_values=[['1']], warnings='Failed'),
      ),
  )
  def test_rejects_scalar_sequences(self, kwargs):
    with self.assertRaisesRegex(TypeError, 'sequence of items'):
      formatter.TableSpec(**cast(Any, kwargs))


class CandidateDescriptionsTest(parameterized.TestCase):

  def test_render_per_design_before_the_shared_description(self):
    html = _render([
        _chart_spec(
            description='Shared',
            candidate_descriptions={'a': 'Chart <a>', 'b': 'Chart b'},
        ),
        _chart_spec(candidate_descriptions={'a': 'Only'}),
        formatter.TableSpec(
            ['Option'],
            [['1']],
            description='Columns',
            candidate_descriptions={'a': 'Table <a>'},
        ),
    ])
    for expected in (
        (
            '<chart-description class="geox-takeaway" data-candidate="a">'
            '→ Chart &lt;a&gt;</chart-description>'
        ),
        (
            '<chart-description class="geox-takeaway" data-candidate="b">'
            '→ Chart b</chart-description>'
        ),
        (
            '<chart-description class="geox-takeaway" data-candidate="a">'
            '→ Only</chart-description>'
        ),
        (
            '<chart-description class="geox-takeaway" data-candidate="a">'
            '→ Table &lt;a&gt;</chart-description>'
        ),
    ):
      self.assertIn(expected, html)
    self.assertNotIn('→ Columns', html)
    self.assertLess(html.index('→ Chart b'), html.index('→ Shared'))
    self.assertLess(
        html.index('→ Table &lt;a&gt;'),
        html.index('<div class="chart-table-description">Columns</div>'),
    )

  def test_stores_read_only_copies(self):
    texts = {'a': 'A'}
    specs = (
        _chart_spec(candidate_descriptions=texts),
        formatter.TableSpec(['x'], [['1']], candidate_descriptions=texts),
    )
    texts['b'] = 'B'
    for spec in specs:
      stored = cast(Any, spec.candidate_descriptions)
      self.assertEqual(dict(stored), {'a': 'A'})
      with self.assertRaises(TypeError):
        stored['b'] = 'B'

  @parameterized.named_parameters(
      ('non_string_text', {'a': 1}),
      ('non_string_id', {1: 'A'}),
      ('pairs', [('a', 'A')]),
      ('string', 'a'),
  )
  def test_rejects_non_string_mappings(self, texts):
    with self.assertRaisesRegex(TypeError, 'Chart candidate_descriptions'):
      _chart_spec(candidate_descriptions=texts)
    with self.assertRaisesRegex(TypeError, 'Table candidate_descriptions'):
      formatter.TableSpec(['x'], [['1']], candidate_descriptions=texts)

  def test_rejects_an_empty_design_id(self):
    texts = {'a': 'A', '': 'Never shown'}
    with self.assertRaisesRegex(ValueError, 'empty design ID'):
      _chart_spec(candidate_descriptions=texts)
    with self.assertRaisesRegex(ValueError, 'empty design ID'):
      formatter.TableSpec(['x'], [['1']], candidate_descriptions=texts)


class DefaultCandidateTest(absltest.TestCase):

  def test_default_candidate_is_selected_on_load(self):
    env = formatter.create_template_env()
    self.assertIn(
        'var selected = "";',
        formatter.create_summary_html(env, 'T', [], subtitle='S', chips=[]),
    )
    html = formatter.create_summary_html(
        env, 'T', [], subtitle='S', chips=[], default_candidate='cand1'
    )
    self.assertIn('var selected = "cand1";', html)

  def test_default_candidate_escapes_script_breakout(self):
    env = formatter.create_template_env()
    html = formatter.create_summary_html(
        env,
        'T',
        [],
        subtitle='S',
        chips=[],
        default_candidate='</script><script>alert(1)</script>',
    )
    self.assertNotIn('</script><script>alert(1)</script>', html)
    self.assertIn(
        r'var selected = "\u003c/script\u003e\u003cscript\u003ealert(1)'
        r'\u003c/script\u003e";',
        html,
    )


class TextAndSectionTest(absltest.TestCase):

  def test_text_callout_and_section_render(self):
    html = _render([
        formatter.TextSpec('Plain.'),
        formatter.TextSpec(
            'Note.', detail=True, links=(('Docs', 'https://example.com/d'),)
        ),
        formatter.TextSpec(
            'Split <A & B>.',
            takeaway=True,
            candidate='c1',
            report_view='full_only',
        ),
        formatter.TextSpec(
            'Linked takeaway.',
            takeaway=True,
            links=(('Why', 'https://example.com/w'),),
        ),
        formatter.CalloutSpec(
            'Careful',
            title='Note',
            tone='warning',
            links=(
                ('One', 'https://example.com/1'),
                ('Two', 'https://example.com/2'),
            ),
        ),
        formatter.SectionSpec(
            title='Checks',
            checks=[
                {'status': 'pass', 'text': 'Fit OK', 'detail': '0.9'},
                formatter.CheckSpec('info', 'Nominal'),
                types.SimpleNamespace(
                    status='warn', text='Short window', detail='10d'
                ),
            ],
            paragraphs=[
                {'label': 'Note', 'text': 'Body'},
                formatter.ParagraphSpec('y = a + bx'),
                types.SimpleNamespace(text='Extra note'),
            ],
            css_class='geox-equation',
        ),
        formatter.SectionSpec(title='Title only'),
    ])
    self.assertIn('<p data-report-view="all_views">Plain.</p>', html)
    self.assertIn(
        '<p class="geox-detail">Note. <a href="https://example.com/d"', html
    )
    self.assertIn(
        '<p class="geox-takeaway" data-report-view="full_only"'
        ' data-candidate="c1">→ Split &lt;A &amp; B&gt;.</p>',
        html,
    )
    self.assertIn(
        '<p class="geox-takeaway">→ Linked takeaway.'
        ' <a href="https://example.com/w"',
        html,
    )
    with self.assertRaisesRegex(ValueError, 'detail and takeaway'):
      formatter.TextSpec('Bad.', detail=True, takeaway=True)
    self.assertIn('geox-callout geox-tone-warning', html)
    self.assertIn('One</a> · <a href="https://example.com/2"', html)
    self.assertIn('Fit OK', html)
    self.assertIn('Nominal', html)
    self.assertIn('Short window', html)
    self.assertIn('(10d)', html)
    self.assertIn('<strong>Note</strong>: Body', html)
    self.assertIn('<p class="geox-equation">y = a + bx</p>', html)
    self.assertIn('<p class="geox-equation">Extra note</p>', html)
    self.assertIn('<h3>Title only</h3>', html)
    self.assertIn(
        '.geox-detail { color: var(--geox-muted); font-size: 13px; }', html
    )

  def test_download_and_copy_buttons(self):
    html = _render([
        formatter.ButtonsSpec([
            formatter.Button('Download', 'a,b', 'g.csv'),
            formatter.Button('Copy', 'x = 1', action='copy'),
        ]),
    ])
    self.assertIn('download="g.csv"', html)
    self.assertIn(
        '<button type="button" class="geox-button" data-copy-text="x = 1"'
        ' aria-live="polite">Copy</button>',
        html,
    )

  def test_finding_with_code_and_inline_buttons(self):
    html = _render([
        formatter.TableSpec(
            ['Col'],
            [['1']],
            infos=[
                formatter.Finding(
                    'Use',
                    code='geox.Constraints(<x>)',
                    buttons=[
                        formatter.Button(
                            'Copy', 'geox.Constraints(<x>)', action='copy'
                        ),
                        formatter.Button('CSV', 'a,b', 'x.csv'),
                    ],
                )
            ],
        )
    ])
    self.assertIn('infos { background: #dae8fc; }', html)
    self.assertIn('<infos>', html)
    self.assertIn(
        '<p class="info-text">Use'
        ' <code class="geox-code">geox.Constraints(&lt;x&gt;)</code>'
        ' <button type="button" class="geox-button geox-button-inline"'
        ' data-copy-text="geox.Constraints(&lt;x&gt;)"'
        ' aria-live="polite">Copy</button>'
        ' <a class="geox-button geox-button-inline"'
        ' href="data:text/csv;charset=utf-8;base64,YSxi"'
        ' download="x.csv">CSV</a></p>',
        html,
    )

  def test_code_only_finding_has_no_leading_space(self):
    html = _render(
        [formatter.RowSpec([], infos=[formatter.Finding('', code='x = 1')])]
    )
    self.assertIn(
        '<p class="info-text"><code class="geox-code">x = 1</code></p>', html
    )

  def test_row_template_renders_findings_without_code_or_buttons(self):
    # Custom blocks skip spec validation, so either can be missing or None.
    html = _render([
        formatter.CustomBlockSpec(
            'row.html.jinja',
            {'specs': [], 'infos': [{'text': 'Use', 'buttons': None}]},
        )
    ])
    self.assertIn('<p class="info-text">Use</p>', html)

  def test_stats_grid_detail_tone_and_per_tile_view(self):
    env = formatter.create_template_env()
    stats = formatter.StatsSectionSpec(
        [
            formatter.StatsSpec(
                'Spend',
                '$8.9k',
                note='formula',
                detail='within goal',
                tone='neutral',
                detail_tone='success',
                detail_first=True,
                help_text='Help?',
            ),
            formatter.StatsSpec(
                'Fit', 'Good', tone='success', report_view='full_only'
            ),
        ],
        columns=3,
        executive_columns=2,
        candidate='d1',
    )
    card = formatter.create_card_html(
        env,
        formatter.CardSpec('rec', 'Recommended'),
        [stats],
    )
    page = formatter.create_summary_html(
        env,
        'Title',
        [card],
        subtitle='Sub',
        chips=[formatter.ChipSpec('Region', 'US')],
    )
    self.assertIn(
        '<stats-title class="geox-has-help" data-help="Help?">Spend'
        '</stats-title>',
        page,
    )
    self.assertNotIn('title="Help?"', page)
    self.assertIn(
        "el.setAttribute('title', el.getAttribute('data-help'))", page
    )
    self.assertIn(
        '<stats-detail class="geox-detail-tone-success">within goal'
        '</stats-detail>',
        page,
    )
    self.assertLess(
        page.index('within goal'),
        page.index('<stats-note>formula</stats-note>'),
    )
    self.assertIn(
        '<stats class="geox-tone-success" data-report-view="full_only">', page
    )
    self.assertIn(
        'class="geox-stats-grid geox-cols-full geox-cols-exec"'
        ' style="--geox-cols-full: 3;--geox-cols-exec: 2;"',
        page,
    )

    exec_only = formatter.create_card_html(
        env,
        formatter.CardSpec('exec', 'Exec'),
        [formatter.StatsSectionSpec([], executive_columns=2)],
    )
    self.assertIn(
        'class="geox-stats-grid geox-cols-exec" style="--geox-cols-exec: 2;"',
        exec_only,
    )
    self.assertNotIn('geox-cols-full', exec_only)

    # CustomBlockSpec bypasses StatsSectionSpec.__post_init__: missing keys
    # must not fail StrictUndefined, and non-int / CSS-injection values must
    # not reach `style`.
    custom = formatter.create_card_html(
        env,
        formatter.CardSpec('custom', 'Custom'),
        [
            formatter.CustomBlockSpec(
                'stats_section.html.jinja', {'stats': []}
            ),
            formatter.CustomBlockSpec(
                'stats_section.html.jinja',
                {
                    'stats': [],
                    'columns': '1; background:url(x)',
                    'executive_columns': True,
                },
            ),
        ],
    )
    self.assertNotIn('geox-stats-grid', custom)
    self.assertNotIn('style=', custom)

    for bad_call in (
        lambda: formatter.StatsSpec('a', '1', detail_tone='bad'),  # type: ignore[arg-type]
        lambda: formatter.StatsSectionSpec([], columns=0),
        lambda: formatter.StatsSectionSpec([], executive_columns=-1),
        lambda: formatter.StatsSectionSpec([], columns=True),
        lambda: formatter.StatsSectionSpec([], columns=2.5),  # type: ignore[arg-type]
        lambda: formatter.StatsSectionSpec([], columns=float('nan')),  # type: ignore[arg-type]
        lambda: formatter.StatsSectionSpec([], executive_columns=float('inf')),  # type: ignore[arg-type]
    ):
      with self.assertRaises(ValueError):
        bad_call()

  def test_aside_chart_takeaway_preserves_newlines(self):
    html = _render([
        formatter.ChartSpec(
            'cal',
            _SIMPLE_CHART,
            description='Line 1\nLine 2',
            css_class='geox-aside-chart',
        )
    ])
    self.assertIn(
        '<chart-description class="geox-takeaway">'
        '→ Line 1\nLine 2</chart-description>',
        html,
    )
    self.assertIn(
        '.geox-aside-chart .geox-takeaway { white-space: pre-line; }', html
    )

  def test_section_freezes_and_validates_entries(self):
    raw_check = {'status': 'pass', 'text': 'Fit OK'}
    checks = [raw_check]
    raw_para = {'text': 'Details'}
    paragraphs = [raw_para]
    spec = formatter.SectionSpec(checks=checks, paragraphs=paragraphs)

    raw_check['status'] = 'bogus'
    checks.append({'status': 'fail', 'text': 'Extra'})
    raw_para['text'] = 'Changed'
    paragraphs.append({'text': 'More'})

    self.assertEqual(
        spec.checks, (formatter.CheckSpec(status='pass', text='Fit OK'),)
    )
    self.assertEqual(
        spec.paragraphs, (formatter.ParagraphSpec(text='Details'),)
    )

    with self.assertRaisesRegex(ValueError, 'Unsupported check status'):
      formatter.SectionSpec(checks=[{'status': 'warning', 'text': 'Bad'}])
    with self.assertRaisesRegex(ValueError, 'Check text'):
      formatter.SectionSpec(checks=[{'status': 'pass'}])
    with self.assertRaisesRegex(ValueError, 'Paragraph text'):
      formatter.SectionSpec(paragraphs=[{'label': 'Note'}])
    with self.assertRaisesRegex(TypeError, 'sequence of items'):
      formatter.SectionSpec(
          checks={'status': 'pass', 'text': 'Single'}  # type: ignore[arg-type]
      )

  def test_section_paragraph_buttons_render_and_validate(self):
    html = _render([
        formatter.SectionSpec(
            title='Next steps',
            paragraphs=[
                formatter.ParagraphSpec(
                    '1. Save ID:',
                    buttons=[
                        formatter.Button(
                            'Copy design ID', 'd-<1>', action='copy'
                        ),
                        formatter.Button('Download CSV', 'a,b', 'out.csv'),
                    ],
                )
            ],
        )
    ])
    self.assertIn(
        '<p>1. Save ID: <button type="button" class="geox-button'
        ' geox-button-inline" data-copy-text="d-&lt;1&gt;"'
        ' aria-live="polite">Copy design ID</button>',
        html,
    )
    self.assertIn('download="out.csv">Download CSV</a>', html)
    none_buttons = _render([
        formatter.CustomBlockSpec(
            'section.html.jinja',
            {'paragraphs': [{'text': 'Plain', 'buttons': None}]},
        )
    ])
    self.assertIn('<p>Plain</p>', none_buttons)
    with self.assertRaisesRegex(TypeError, 'Paragraph buttons'):
      formatter.SectionSpec(
          paragraphs=[{'text': '1.', 'buttons': ['not a button']}]
      )

  def test_table_row_buttons_render_and_validate(self):
    raw_buttons = [
        [
            formatter.Button('Copy design ID', 'd1', action='copy'),
            formatter.Button('Geos CSV', 'a,b\n1,2\n', 'geos.csv'),
        ],
        [],
    ]
    spec = formatter.TableSpec(
        column_headers=['Option', 'Goals'],
        row_values=[['Option 1', 'Meets goals'], ['Option 2', 'Misses MDE']],
        row_ids=['d1', 'd2'],
        selectable=True,
        row_tones=['success', 'warning'],
        row_buttons=raw_buttons,
    )
    raw_buttons[0].clear()
    self.assertLen(cast(tuple[tuple[Any, ...], ...], spec.row_buttons)[0], 2)
    html = _render([spec])
    self.assertIn(
        '<th scope="col" class="geox-table-actions">Export</th>', html
    )
    self.assertIn(
        '<td><button type="button" class="geox-row-select"'
        ' aria-pressed="false">Option 1</button></td>',
        html,
    )
    self.assertIn('<td class="geox-row-status">Meets goals</td>', html)
    self.assertIn(
        '<td class="geox-table-actions"><button type="button"'
        ' class="geox-button geox-button-inline" data-copy-text="d1"'
        ' aria-live="polite">Copy design ID</button>',
        html,
    )
    self.assertIn('download="geos.csv">Geos CSV</a></td>', html)
    self.assertIn('<td class="geox-table-actions"></td>', html)
    self.assertIn("event.target.closest('.geox-table-actions')", html)
    self.assertIn(
        '.geox-selectable td.geox-table-actions { cursor: default; }', html
    )
    self.assertIn('.geox-table-actions, .vega-embed details', html)
    self.assertIn('.geox-badge { -webkit-print-color-adjust: exact;', html)

    # Custom and explicit empty row_buttons_header are preserved; toned tables
    # without row_buttons do not add geox-row-status or an Export column.
    custom_header_html = _render([
        formatter.TableSpec(
            column_headers=['Option'],
            row_values=[['Option 1']],
            row_buttons=[[formatter.Button('Copy', 'd1', action='copy')]],
            row_buttons_header='Actions',
        ),
        formatter.TableSpec(
            column_headers=['Option'],
            row_values=[['Option 1']],
            row_buttons=[[formatter.Button('Copy', 'd1', action='copy')]],
            row_buttons_header='',
        ),
        formatter.TableSpec(
            column_headers=['Option', 'Goals'],
            row_values=[['Option 1', 'Meets goals']],
            row_tones=['success'],
        ),
    ])
    self.assertIn(
        '<th scope="col" class="geox-table-actions">Actions</th>',
        custom_header_html,
    )
    self.assertIn(
        '<th scope="col" class="geox-table-actions"></th>', custom_header_html
    )
    self.assertIn(
        '.geox-row-success td:last-child:not(.geox-table-actions)',
        custom_header_html,
    )
    self.assertIn('<td>Meets goals</td>', custom_header_html)

    base_params = {
        'id': '',
        'title': '',
        'description': None,
        'errors': None,
        'warnings': None,
        'infos': None,
        'row_ids': None,
        'selectable': False,
        'row_tones': None,
        'collapsed_summary': None,
        'column_headers': ['Option'],
        'row_values': [['Option 1']],
    }
    custom_html = _render([
        formatter.CustomBlockSpec(
            template='table.html.jinja',
            params={
                **base_params,
                'row_buttons': [
                    [formatter.Button('Copy', 'd1', action='copy')]
                ],
                'row_buttons_header': None,
            },
        ),
        formatter.CustomBlockSpec(
            template='table.html.jinja', params=base_params
        ),
    ])
    self.assertIn(
        '<th scope="col" class="geox-table-actions">Export</th>', custom_html
    )
    for bad_buttons in (
        [],
        [
            [formatter.Button('A', '1', action='copy')],
            [formatter.Button('B', '2', action='copy')],
        ],
    ):
      with self.assertRaisesRegex(
          ValueError, 'row_buttons must have one entry'
      ):
        formatter.TableSpec(
            column_headers=['Option'],
            row_values=[['Option 1']],
            row_buttons=bad_buttons,
        )
    with self.assertRaisesRegex(
        TypeError, '^Table row_buttons entries must be Button instances\\.$'
    ):
      formatter.TableSpec(
          column_headers=['Option'],
          row_values=[['Option 1']],
          row_buttons=cast(Any, [['not a button']]),
      )
    with self.assertRaisesRegex(TypeError, 'Table row_buttons_header'):
      formatter.TableSpec(
          column_headers=['Option'],
          row_values=[['Option 1']],
          row_buttons_header=cast(Any, 123),
      )

  def test_table_badge_renders_and_validates(self):
    html = _render([
        formatter.TableSpec(
            column_headers=['Option', 'Chance'],
            row_values=[
                [
                    formatter.Badge('Option <1>', tone='info'),
                    formatter.Badge('High · 96%', tone='success'),
                ],
                ['Option 2', formatter.Badge('Low · <5%', tone='error')],
                ['Option 3', formatter.Badge('Medium · 72%')],
            ],
            row_ids=['d1', 'd2', 'd3'],
            selectable=True,
        ),
        formatter.CustomBlockSpec(
            template='table.html.jinja',
            params={
                'id': '',
                'title': '',
                'description': None,
                'errors': None,
                'warnings': None,
                'infos': None,
                'row_ids': None,
                'selectable': False,
                'row_tones': None,
                'collapsed_summary': None,
                'column_headers': ['Status'],
                'row_values': [[{'text': 'Fallback', 'tone': 'bogus'}]],
            },
        ),
    ])
    self.assertIn(
        'aria-pressed="false"><span class="geox-badge geox-tone-info">'
        'Option &lt;1&gt;</span></button>',
        html,
    )
    self.assertIn(
        '<td><span class="geox-badge geox-tone-success">High · 96%</span></td>',
        html,
    )
    self.assertIn(
        '<td><span class="geox-badge geox-tone-error">'
        'Low · &lt;5%</span></td>',
        html,
    )
    self.assertIn(
        '<td><span class="geox-badge geox-tone-neutral">'
        'Medium · 72%</span></td>',
        html,
    )
    self.assertIn('<td>Fallback</td>', html)
    self.assertNotIn('geox-tone-bogus', html)
    with self.assertRaisesRegex(TypeError, 'Table row_values cells'):
      formatter.TableSpec(
          column_headers=['Option'], row_values=cast(Any, [[123]])
      )
    with self.assertRaisesRegex(TypeError, 'Badge text'):
      formatter.Badge(cast(Any, 123))
    with self.assertRaisesRegex(ValueError, 'Badge tone'):
      formatter.Badge('Bad', tone=cast(Any, 'bogus'))

  def test_chart_legends_render_and_validate(self):
    legends = [
        formatter.LegendSpec(
            [formatter.LegendItem('#1A73E8', 'Treatment', 2, '50%', 'NYC')],
            candidate='d1',
        )
    ]
    spec = formatter.ChartSpec(
        'map-chart',
        _SIMPLE_CHART,
        description='Takeaway line',
        reading_guide='How to read guide',
        legends=legends,
    )
    legends.append(formatter.LegendSpec([], candidate='d2'))
    self.assertLen(spec.legends, 1)

    html = _render([
        spec,
        formatter.CustomBlockSpec(
            template='chart.html.jinja',
            params={
                'id': 'raw-chart',
                'description': None,
                'candidate_descriptions': None,
                'errors': None,
                'warnings': None,
                'infos': None,
                'reading_guide': None,
                'css_class': '',
            },
        ),
    ])
    embed_idx = html.index('<chart-embed id="map-chart"></chart-embed>')
    legend_idx = html.index('<ul class="geox-legend">')
    footer_idx = html.index('<div class="geox-chart-footer">')
    guide_idx = html.index('<div class="geox-guide-inline">')
    self.assertLess(embed_idx, legend_idx)
    self.assertLess(legend_idx, footer_idx)
    self.assertLess(footer_idx, guide_idx)
    self.assertIn('data-candidate="d1"', html[embed_idx:footer_idx])
    self.assertIn('<chart-embed id="raw-chart"></chart-embed>', html)

    with self.assertRaisesRegex(TypeError, 'Chart legends'):
      _chart_spec(legends=cast(Any, ['not a legend']))
    with self.assertRaisesRegex(TypeError, 'Chart legends'):
      _chart_spec(legends=cast(Any, 'not a sequence'))


if __name__ == '__main__':
  absltest.main()
