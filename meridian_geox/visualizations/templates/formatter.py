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

"""Specs and HTML rendering for the GeoX design and analysis reports.

Each card is described by a `CardSpec` and a list of block specs. Block specs
can be limited to one report view (`report_view`) and to one design
(`candidate`). `create_card_html` renders a card through the Jinja templates
next to this module and `create_summary_html` wraps the cards in the page.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import json
import math
import os
from typing import Any, Literal

import jinja2
import markupsafe

# Executive view shows 'all_views' and 'executive_only'; Full report shows
# 'all_views' and 'full_only'.
ReportView = Literal['all_views', 'full_only', 'executive_only']
Tone = Literal['neutral', 'success', 'warning', 'error']


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Scoped:
  """Report view and candidate scoping shared by the GeoX specs.

  Attributes:
    report_view: Report view that shows the spec: 'all_views', 'full_only'
      (Full report only), or 'executive_only' (Executive view only).
    candidate: Design ID the spec belongs to, or None if it is shared by all
      candidates.
  """

  report_view: ReportView = 'all_views'
  candidate: str | None = None


@dataclasses.dataclass(frozen=True)
class CardSpec:
  """One card of the report.

  Attributes:
    id: Element ID of the card.
    title: Card title.
    subtitle: Optional line under the title.
    report_view: Report view that shows the card: 'all_views', 'full_only'
      (Full report only), or 'executive_only' (Executive view only).
    cue: Short interaction cue shown under the title.
  """

  id: str
  title: str
  subtitle: str | None = None
  report_view: ReportView = 'all_views'
  cue: str | None = None


@dataclasses.dataclass(frozen=True)
class ChartSpec(_Scoped):
  """An embedded Vega-Lite chart.

  Attributes:
    id: Element ID; leave empty to get a page-unique one.
    chart_json: Vega-Lite spec as JSON.
    description: Takeaway shown with the chart.
    errors: Error messages shown with the chart.
    warnings: Warnings shown with the chart.
    infos: Notes shown with the chart.
    reading_guide: "How to read" text: a popover in the Full report, inline
      otherwise.
    css_class: Extra CSS class of the chart frame.
  """

  id: str
  chart_json: str
  description: str | None = None
  errors: Sequence[str] | None = None
  warnings: Sequence[str] | None = None
  infos: Sequence[str] | None = None
  reading_guide: str | None = None
  css_class: str = ''


@dataclasses.dataclass(frozen=True)
class StatsSpec:
  """One tile of a stats row.

  Attributes:
    title: Tile title.
    stat: Headline value.
    note: Small muted line under the stat (above the detail), for example
      a formula, legend or confidence interval.
    detail: Detail line under the stat.
    tone: Colour tone of the tile.
  """

  title: str
  stat: str
  note: str | None = None
  detail: str | None = None
  tone: Tone = 'neutral'


@dataclasses.dataclass(frozen=True)
class StatsSectionSpec(_Scoped):
  """A row of stats inside a card.

  Attributes:
    stats: Tiles of the row.
  """

  stats: Sequence[StatsSpec]


@dataclasses.dataclass(frozen=True)
class CustomBlockSpec(_Scoped):
  """A one-off block rendered from a template next to this module with params.

  For example the option banner, and in later cards the launch steps,
  how-it-works and snippet blocks.

  Attributes:
    template: File name of the template.
    params: Template variables.
  """

  template: str
  params: Mapping[str, Any] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    # render() passes `report_view` and `candidate` as keyword arguments next
    # to the params, so a param with either name would collide.
    reserved = sorted({'report_view', 'candidate'} & set(self.params))
    if reserved:
      raise ValueError(f'CustomBlockSpec params use reserved keys: {reserved}.')


@dataclasses.dataclass(frozen=True)
class ChipSpec:
  """A label/value pair shown in the report header.

  Attributes:
    label: Chip label.
    value: Chip value.
  """

  label: str
  value: str


Spec = ChartSpec | StatsSectionSpec | CustomBlockSpec

_TEMPLATES = {
    ChartSpec: 'chart.html.jinja',
    StatsSectionSpec: 'stats_section.html.jinja',
}

_template_loader = jinja2.FileSystemLoader(
    os.path.abspath(os.path.dirname(__file__))
)


def create_template_env() -> jinja2.Environment:
  """Creates a Jinja2 template environment for one report page."""
  return _ReportEnvironment()


def create_summary_html(
    template_env: jinja2.Environment,
    title: str,
    cards: Sequence[str],
    *,
    subtitle: str,
    chips: Sequence[ChipSpec],
    default_candidate: str | None = None,
) -> str:
  """Creates the HTML for the summary page.

  Args:
    template_env: The environment the cards were rendered with.
    title: Page title.
    cards: Card HTML snippets from `create_card_html`.
    subtitle: Line under the title.
    chips: Header chips.
    default_candidate: Design ID selected when the page opens, if any.

  Returns:
    A self-contained HTML page. Clears registered charts and resources on
    `template_env` so reusing an environment does not leak across reports.
  """
  env = _report_env(template_env)
  page = env.page
  env.page = _Page()
  return template_env.get_template('summary.html.jinja').render(
      title=title,
      cards=[markupsafe.Markup(card) for card in cards],
      subtitle=subtitle,
      chips=chips,
      chart_specs=markupsafe.Markup(json_for_script(page.charts)),
      resources={
          key: markupsafe.Markup(json_for_script(value))
          for key, value in page.resources.items()
      },
      default_candidate=default_candidate or '',
  )


def create_card_html(
    template_env: jinja2.Environment,
    card_spec: CardSpec,
    specs: Sequence[Spec | None] | None = None,
) -> str:
  """Creates a card's HTML from its card spec and the blocks inside it.

  Args:
    template_env: The page's template environment.
    card_spec: The card.
    specs: Blocks shown in order, any `Spec` type; None entries are
      skipped.

  Returns:
    The card HTML.
  """
  # Reject Jinja environments not created by create_template_env().
  page = _report_env(template_env).page
  card_params: dict[str, Any] = dataclasses.asdict(card_spec)
  blocks = [spec for spec in specs or () if spec is not None]
  card_params['blocks'] = (
      [_create_spec_html(template_env, page, b) for b in blocks]
      if blocks
      else None
  )
  return template_env.get_template('card.html.jinja').render(card_params)


def _create_stats_htmls(
    template_env: jinja2.Environment, specs: Sequence[StatsSpec]
) -> Sequence[str]:
  """Creates a list of stats HTML snippets given a list of stats specs."""
  return [
      markupsafe.Markup(
          template_env.get_template('stats.html.jinja').render(
              dataclasses.asdict(spec)
          )
      )
      for spec in specs
  ]


def _create_spec_html(
    template_env: jinja2.Environment, page: '_Page', spec: Spec
) -> str:
  """Renders one spec through its template."""
  if isinstance(spec, CustomBlockSpec):
    return markupsafe.Markup(
        template_env.get_template(spec.template).render(
            **spec.params,
            report_view=spec.report_view,
            candidate=spec.candidate,
        )
    )
  template = template_env.get_template(_TEMPLATES[type(spec)])
  params: dict[str, Any] = {
      field.name: getattr(spec, field.name)
      for field in dataclasses.fields(spec)
  }
  if isinstance(spec, ChartSpec):
    params['id'] = page.register_chart(spec)
  elif isinstance(spec, StatsSectionSpec):
    params['stats'] = _create_stats_htmls(template_env, spec.stats)
  return markupsafe.Markup(template.render(params))


# ----------------------------------------------------------------- GeoX page

# Base64 data URIs at least this long are hoisted out of the chart specs and
# embedded once per page.
HOIST_MIN_CHARS = 1024
RESOURCE_PREFIX = 'geox-resource:'


class _Page:
  """Charts and shared resources of one report page."""

  def __init__(self):
    self.charts: dict[str, Any] = {}
    self.resources: dict[str, str] = {}

  def register_chart(self, spec: ChartSpec) -> str:
    """Stores a chart and returns its page-unique element ID."""
    chart_id = spec.id
    if chart_id in self.charts:
      raise ValueError(f'Duplicate chart id {chart_id!r}.')
    if not chart_id:
      n = len(self.charts) + 1
      while f'geox-chart-{n}' in self.charts:
        n += 1
      chart_id = f'geox-chart-{n}'
    self.charts[chart_id] = self.hoist(json.loads(spec.chart_json))
    return chart_id

  def hoist(
      self,
      value: Any,
      key: str | None = None,
      parent_key: str | None = None,
  ) -> Any:
    """Returns `value` with large `data.url` data URIs replaced by pointers.

    Only `url` properties directly inside a `data` object (including objects
    in a `data` array) are hoisted, skipping `values` and `datasets` to match
    the page's `geoxInlineData()` resolver.

    Args:
      value: A chart spec (or part of one).
      key: The property name that holds `value`.
      parent_key: The property name that holds the enclosing mapping.

    Returns:
      The spec with large `data.url` data URIs replaced.
    """
    if isinstance(value, dict):
      return {
          k: v if k in ('values', 'datasets') else self.hoist(v, k, key)
          for k, v in value.items()
      }
    if isinstance(value, list):
      # Preserve the enclosing key so `data: [{url: ...}]` resolves cleanly.
      return [self.hoist(v, key, parent_key) for v in value]
    if (
        key == 'url'
        and parent_key == 'data'
        and isinstance(value, str)
        and value.startswith('data:')
        and len(value) >= HOIST_MIN_CHARS
    ):
      digest = hashlib.sha256(value.encode('utf-8')).hexdigest()[:16]
      self.resources[digest] = value
      return RESOURCE_PREFIX + digest
    return value


class _ReportEnvironment(jinja2.Environment):
  """Jinja2 environment holding the charts and resources of one page."""

  def __init__(self):
    super().__init__(
        loader=_template_loader,
        autoescape=jinja2.select_autoescape(
            enabled_extensions=('html', 'htm', 'xml', 'jinja')
        ),
        trim_blocks=True,
        lstrip_blocks=True,
        undefined=jinja2.StrictUndefined,
    )
    self.page = _Page()


def _report_env(template_env: jinja2.Environment) -> _ReportEnvironment:
  """Returns `template_env` as a `_ReportEnvironment` or raises ValueError."""
  if not isinstance(template_env, _ReportEnvironment):
    raise ValueError('Use create_template_env() to create the environment.')
  return template_env


def json_for_script(value: Any) -> str:
  """Serialises a value as JSON that is safe inside a `<script>` element."""
  text = json.dumps(_finite(value), separators=(',', ':'))
  return (
      text.replace('<', '\\u003c')
      .replace('>', '\\u003e')
      .replace('&', '\\u0026')
  )


def _finite(value: Any) -> Any:
  """Replaces NaN and infinities (invalid JSON) with None, recursively."""
  if isinstance(value, float):
    return value if math.isfinite(value) else None
  if isinstance(value, dict):
    return {k: _finite(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_finite(v) for v in value]
  if hasattr(value, 'item'):  # NumPy scalars.
    return _finite(value.item())
  return value


def iframe(html: str, height: int = 1100) -> str:
  """Wraps a full report page in an `<iframe srcdoc>` for notebook display.

  Notebook frontends (Colab, Cider, Jupyter) drop the `<html>`/`<body>` tags of
  displayed HTML and may not run its scripts, which breaks charts, candidate
  selection and the Executive/Full toggle. Inside an iframe the page keeps its
  own document, exactly as when the saved file is opened in a browser.

  Args:
    html: The full report HTML.
    height: Frame height in pixels; the report scrolls inside the frame.

  Returns:
    An HTML fragment holding the iframe.
  """
  if height <= 0:
    raise ValueError(f'height must be positive, got {height}.')
  # str() first: escape() returns Markup input unchanged, which would end the
  # srcdoc attribute at the page's first quote.
  # Sandboxed so the report's scripts, downloads and popups work, but without
  # allow-same-origin it cannot reach the notebook page.
  return (
      f'<iframe srcdoc="{markupsafe.escape(str(html))}" sandbox="allow-scripts'
      ' allow-downloads allow-popups allow-modals'
      ' allow-popups-to-escape-sandbox"'
      f' style="width:100%;height:{int(height)}px;border:0" '
      'title="Meridian GeoX report"></iframe>'
  )


def write_html(html: str, filename: str, filepath: str) -> str:
  """Writes `html` to `<filepath>/<filename>` and returns the local path."""
  if not filename:
    raise ValueError('filename must be non-empty.')
  os.makedirs(filepath or '.', exist_ok=True)
  path = os.path.join(filepath or '.', filename)
  with open(path, 'w', encoding='utf-8') as f:
    f.write(html)
  return path
