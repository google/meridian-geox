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
from typing import Any

from absl.testing import absltest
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


class SpecTest(absltest.TestCase):

  def test_defaults(self):
    callout = formatter.CalloutSpec(
        'x', links=[('Docs', 'https://example.com')]
    )
    self.assertEqual(callout.tone, 'info')
    self.assertEqual(callout.report_view, 'all_views')
    self.assertIsNone(callout.candidate)
    self.assertEqual(list(callout.links), [('Docs', 'https://example.com')])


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
    with self.assertRaisesRegex(ValueError, 'Duplicate chart id'):
      formatter.create_card_html(
          env, formatter.CardSpec('c', 'C'), [chart, chart]
      )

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
    self.assertNotIn('innerHTML', html)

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


class SpecValidationTest(absltest.TestCase):

  def test_callout_links_are_stored_as_tuple(self):
    links = [('Docs', 'https://example.com')]
    spec = formatter.CalloutSpec('x', links=links)
    links.append(('More', 'https://example.org'))
    self.assertEqual(spec.links, (('Docs', 'https://example.com'),))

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


if __name__ == '__main__':
  absltest.main()
