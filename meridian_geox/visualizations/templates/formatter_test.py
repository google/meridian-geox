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

import os
import tempfile

from absl.testing import absltest
import jinja2
import markupsafe
from meridian_geox.visualizations.templates import formatter


class PageTest(absltest.TestCase):

  def test_renders_card_blocks_into_the_page(self):
    env = formatter.create_template_env()
    banner = formatter.CustomBlockSpec(
        'option_banner.html.jinja',
        {'warn': True, 'name': 'Option 1', 'narrative': 'Detects 1.3%.',
         'learn_more_url': 'https://example.com/doc'},
    )
    tiles = formatter.StatsSectionSpec([
        formatter.StatsSpec('Feasibility', 'High chance', detail='99% chance',
                            tone='success'),
        formatter.StatsSpec('MDE', '1.3%', note='90% CI 1.1% to 1.5%'),
    ])
    analyst = formatter.StatsSectionSpec(
        [formatter.StatsSpec('Analyst only', 'x')], report_view='full_only'
    )
    card = formatter.create_card_html(
        env, formatter.CardSpec('recommended', 'Recommended design'),
        [banner, None, tiles, analyst],
    )
    for text in ('Option 1', 'Detects 1.3%.', 'href="https://example.com/doc"',
                 '<stats class="geox-tone-success">', 'Feasibility',
                 'High chance', '99% chance',
                 'class="geox-banner geox-banner-warn"',
                 '<stats-note>90% CI 1.1% to 1.5%</stats-note>',
                 'data-report-view="full_only"'):
      self.assertIn(text, card)
    page = formatter.create_summary_html(
        env, 'GeoX experiment design', [card],
        subtitle='Pick a design.',
        chips=[formatter.ChipSpec('Region', 'US')],
    )
    self.assertIn('<card id="recommended"', page.split('<cards>', 1)[1])
    self.assertIn('<span>Region:</span> US', page)

  def test_escapes_user_text(self):
    env = formatter.create_template_env()
    tiles = formatter.StatsSectionSpec([
        formatter.StatsSpec('<script>alert(1)</script>', 'A & B',
                            detail='"quoted"'),
    ])
    card = formatter.create_card_html(
        env, formatter.CardSpec('c', 'Title <b>'), [tiles]
    )
    page = formatter.create_summary_html(
        env, 'Design <report>', [card], subtitle='"sub" & more', chips=[]
    )
    self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;', page)
    self.assertNotIn('<script>alert(1)</script>', page)
    self.assertIn('A &amp; B', page)
    self.assertIn('&#34;quoted&#34;', page)
    self.assertIn('Title &lt;b&gt;', page)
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


class SpecValidationTest(absltest.TestCase):

  def test_template_params_reject_reserved_keys(self):
    with self.assertRaisesRegex(ValueError, 'report_view'):
      formatter.CustomBlockSpec('x.html.jinja', {'report_view': 'y'})
    formatter.CustomBlockSpec('x.html.jinja', {'name': 'y'})


if __name__ == '__main__':
  absltest.main()
