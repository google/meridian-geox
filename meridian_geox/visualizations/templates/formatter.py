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

import base64
from collections.abc import Mapping, Sequence
import csv
import dataclasses
import hashlib
import io
import json
import math
import os
import re
import string
import types
from typing import Any, Literal, get_args

import jinja2
import markupsafe

# Executive view shows 'all_views' and 'executive_only'; Full report shows
# 'all_views' and 'full_only'.
ReportView = Literal['all_views', 'full_only', 'executive_only']
# Semantic status colour applied across stats tiles and callout boxes
# (mapped to `geox-tone-<tone>` CSS classes).
Tone = Literal['neutral', 'info', 'success', 'warning', 'error']
_TONES = frozenset(get_args(Tone))
CheckStatus = Literal['pass', 'warn', 'fail', 'info']
DownloadMime = Literal['text/csv', 'text/plain', 'application/json']
_DOWNLOAD_MIMES = frozenset(get_args(DownloadMime))
# What a `Button` does with its payload: download it or copy it.
ButtonAction = Literal['download', 'copy']
_BUTTON_ACTIONS = frozenset(get_args(ButtonAction))
_CHECK_STATUSES = frozenset(('pass', 'warn', 'fail', 'info'))


def _is_hex_color(value: Any) -> bool:
  """Returns whether `value` is a CSS `#RGB` or `#RRGGBB` hex colour."""
  return (
      isinstance(value, str)
      and value.startswith('#')
      and len(value) in (4, 7)
      and all(ch in string.hexdigits for ch in value[1:])
  )


def _is_positive_int(value: Any) -> bool:
  """Returns whether `value` is a positive `int` (excluding `bool`)."""
  return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_tone(value: Any) -> bool:
  """Returns whether `value` is a CSS-supported `Tone` string."""
  return isinstance(value, str) and value in _TONES


def _sequence_tuple(items: Sequence[Any], owner: str) -> tuple[Any, ...]:
  """Converts a sequence to a tuple, rejecting strings, bytes, and mappings."""
  if isinstance(items, (str, bytes, Mapping)):
    raise TypeError(
        f'{owner} must be a sequence of items, not {type(items).__name__}.'
    )
  return tuple(items)


def _typed_tuple(
    items: Sequence[Any], item_type: type[Any], owner: str
) -> tuple[Any, ...]:
  """Normalizes `items` to a tuple and checks each entry's type."""
  normalized = _sequence_tuple(items, owner)
  if not all(isinstance(item, item_type) for item in normalized):
    raise TypeError(f'{owner} entries must be {item_type.__name__} instances.')
  return normalized


def _findings_tuple(
    items: Sequence[Any], owner: str
) -> tuple['str | Finding', ...]:
  """Normalizes finding entries to a tuple of strings or `Finding` objects."""
  normalized = _sequence_tuple(items, owner)
  if not all(isinstance(item, (str, Finding)) for item in normalized):
    raise TypeError(f'{owner} entries must be strings or Finding instances.')
  return normalized


def _freeze_findings(
    spec: 'ChartSpec | TableSpec | RowSpec', owner: str
) -> None:
  """Stores the errors, warnings and infos of `spec` as validated tuples."""
  for name in ('errors', 'warnings', 'infos'):
    values = getattr(spec, name)
    if values is not None:
      object.__setattr__(spec, name, _findings_tuple(values, f'{owner} {name}'))


def _freeze_candidate_descriptions(
    spec: 'ChartSpec | TableSpec', owner: str
) -> None:
  """Stores the per-design takeaways of `spec` as a validated read-only map."""
  if spec.candidate_descriptions is not None:
    object.__setattr__(
        spec,
        'candidate_descriptions',
        _candidate_texts(
            spec.candidate_descriptions, f'{owner} candidate_descriptions'
        ),
    )


def _field_value(item: Any, name: str) -> Any:
  """Reads key or attribute `name` from a mapping or object."""
  return (
      item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)
  )


def _validate_tone(tone: Tone, owner: str) -> None:
  """Ensures `tone` is one of the CSS-supported `Tone` values."""
  if not _is_tone(tone):
    raise ValueError(
        f'Unsupported {owner} tone {tone!r}; expected one of {sorted(_TONES)}.'
    )


def _validate_http_links(
    links: Sequence[tuple[str, str]], owner: str
) -> tuple[tuple[str, str], ...]:
  """Normalizes links to a tuple and rejects non-HTTP(S) URLs."""
  normalized = tuple(links)
  for _, url in normalized:
    if not url.startswith(('https://', 'http://')):
      raise ValueError(f'{owner} links must be http(s) URLs, got {url!r}.')
  return normalized


def _candidate_texts(
    texts: Mapping[str, str], owner: str
) -> Mapping[str, str]:
  """Returns a read-only copy of per-design texts, checking they're strings."""
  if not isinstance(texts, Mapping) or not all(
      isinstance(key, str) and isinstance(value, str)
      for key, value in texts.items()
  ):
    raise TypeError(f'{owner} must map design IDs to strings.')
  # The page can never select an empty design ID, so its text would never show.
  if '' in texts:
    raise ValueError(f'{owner} must not have an empty design ID.')
  return types.MappingProxyType(dict(texts))


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Scoped:
  """Report view and candidate scoping shared by the GeoX specs.

  Attributes:
    report_view: Report view that shows the spec: 'all_views', 'full_only'
      (Full report only), or 'executive_only' (Executive view only).
    candidate: Design ID the spec belongs to, or None if it is shared by all
      candidates.
    hidden_for: Design IDs whose selection hides the spec, e.g. candidates a
      shared chart can't show.
  """

  report_view: ReportView = 'all_views'
  candidate: str | None = None
  hidden_for: Sequence[str] = ()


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
    candidate_descriptions: Takeaway of each design by design ID, shown above
      `description`, for charts that follow the design selection; only the
      selected design's takeaway shows.
    legends: Optional legends shown under the chart, above its takeaway and
      reading guide.
  """

  id: str
  chart_json: str
  description: str | None = None
  errors: Sequence['str | Finding'] | None = None
  warnings: Sequence['str | Finding'] | None = None
  infos: Sequence['str | Finding'] | None = None
  reading_guide: str | None = None
  css_class: str = ''
  candidate_descriptions: Mapping[str, str] | None = None
  legends: Sequence['LegendSpec'] = ()

  def __post_init__(self):
    _freeze_findings(self, 'Chart')
    _freeze_candidate_descriptions(self, 'Chart')
    object.__setattr__(
        self, 'legends', _typed_tuple(self.legends, LegendSpec, 'Chart legends')
    )


@dataclasses.dataclass(frozen=True)
class Badge:
  """Inline status pill rendered inside a table cell.

  Attributes:
    text: Pill text.
    tone: Colour tone of the pill (`'neutral'`, `'info'`, `'success'`,
      `'warning'`, or `'error'`).
  """

  text: str
  tone: Tone = 'neutral'

  def __post_init__(self):
    if not isinstance(self.text, str):
      raise TypeError(
          f'Badge text must be a str, got {type(self.text).__name__}.'
      )
    _validate_tone(self.tone, 'Badge')


@dataclasses.dataclass(frozen=True)
class TableSpec(_Scoped):
  """A table, optionally with selectable rows.

  Attributes:
    column_headers: Header of each column.
    row_values: Cell texts or inline status badges, one sequence per row.
    title: Optional table title.
    id: Optional element ID.
    description: Text shown with the table.
    errors: Error messages shown with the table.
    warnings: Warnings shown with the table.
    infos: Notes shown with the table.
    row_ids: Design ID per row; with `selectable`, clicking a row selects it.
    selectable: Whether clicking a row selects its design.
    row_tones: Optional per-row tone used to tint the status (last) cell.
    collapsed_summary: If set, the rows are collapsed behind a toggle with this
      label.
    row_buttons: Optional inline action buttons per row rendered in a trailing
      column.
    row_buttons_header: Header text for the `row_buttons` column.
    candidate_descriptions: Takeaway of each design by design ID, shown above
      `description`; only the selected design's takeaway shows.
    reading_guide: "How to read" text, as for charts; needs an `id`.
  """

  column_headers: Sequence[str]
  row_values: Sequence[Sequence[str | Badge]]
  title: str = ''
  id: str = ''
  description: str | None = None
  errors: Sequence['str | Finding'] | None = None
  warnings: Sequence['str | Finding'] | None = None
  infos: Sequence['str | Finding'] | None = None
  row_ids: Sequence[str] | None = None
  selectable: bool = False
  row_tones: Sequence[Tone] | None = None
  collapsed_summary: str | None = None
  row_buttons: Sequence[Sequence['Button']] | None = None
  row_buttons_header: str = 'Export'
  candidate_descriptions: Mapping[str, str] | None = None
  reading_guide: str | None = None

  def __post_init__(self):
    headers = _sequence_tuple(self.column_headers, 'Table column_headers')
    raw_rows = _sequence_tuple(self.row_values, 'Table row_values')
    rows = tuple(
        _sequence_tuple(row, 'Table row_values entries') for row in raw_rows
    )
    if any(len(row) != len(headers) for row in rows):
      raise ValueError('Each row must match column_headers length.')
    for row in rows:
      if not all(isinstance(cell, (str, Badge)) for cell in row):
        raise TypeError(
            'Table row_values cells must be strings or Badge instances.'
        )
    if not isinstance(self.row_buttons_header, str):
      raise TypeError(
          'Table row_buttons_header must be a str, got'
          f' {type(self.row_buttons_header).__name__}.'
      )
    object.__setattr__(self, 'column_headers', headers)
    object.__setattr__(self, 'row_values', rows)
    _freeze_findings(self, 'Table')
    for name in ('row_ids', 'row_tones'):
      values = getattr(self, name)
      if values is not None:
        object.__setattr__(self, name, _sequence_tuple(values, f'Table {name}'))
    for name in ('row_ids', 'row_tones'):
      values = getattr(self, name)
      if values is not None and len(values) != len(rows):
        raise ValueError(f'{name} must have one entry per row.')
    if self.row_buttons is not None:
      raw_buttons = _sequence_tuple(self.row_buttons, 'Table row_buttons')
      if len(raw_buttons) != len(rows):
        raise ValueError('row_buttons must have one entry per row.')
      object.__setattr__(
          self,
          'row_buttons',
          tuple(
              _typed_tuple(entry, Button, 'Table row_buttons')
              for entry in raw_buttons
          ),
      )
    if self.row_tones is not None:
      for tone in self.row_tones:
        _validate_tone(tone, 'Table row')
    if self.selectable and self.row_ids is None:
      raise ValueError('Selectable tables need row_ids.')
    if self.reading_guide and not self.id:
      raise ValueError('Tables with a reading_guide need an id.')
    _freeze_candidate_descriptions(self, 'Table')


@dataclasses.dataclass(frozen=True)
class StatsSpec:
  """One tile of a stats row.

  Attributes:
    title: Tile title.
    stat: Headline value.
    note: Small muted line under the stat, for example a formula, legend or
      confidence interval.
    detail: Detail line under the stat.
    tone: Colour tone of the tile (`stat`, and `detail` unless `detail_tone`
      is set).
    detail_tone: Optional override colour tone for `detail` only.
    detail_first: Whether to show `detail` above `note`.
    help_text: Optional hover tooltip shown on the tile title in Full report.
    report_view: Report view visibility for this individual tile.
  """

  title: str
  stat: str
  note: str | None = None
  detail: str | None = None
  tone: Tone = 'neutral'
  detail_tone: Tone | None = None
  detail_first: bool = False
  help_text: str | None = None
  report_view: ReportView = 'all_views'

  def __post_init__(self):
    _validate_tone(self.tone, 'Stats')
    if self.detail_tone is not None:
      _validate_tone(self.detail_tone, 'Stats detail')


@dataclasses.dataclass(frozen=True)
class StatsSectionSpec(_Scoped):
  """A row or grid of stats inside a card.

  Attributes:
    stats: Tiles of the row.
    columns: Optional fixed column count in Full report (`None` = auto-fit).
    executive_columns: Optional fixed column count in Executive view (inherits
      `columns` when `None`; auto-fits when both are `None`).
  """

  stats: Sequence[StatsSpec]
  columns: int | None = None
  executive_columns: int | None = None

  def __post_init__(self):
    for attr in ('columns', 'executive_columns'):
      val = getattr(self, attr)
      if val is not None and not _is_positive_int(val):
        raise ValueError(
            f'StatsSection {attr} must be a positive int, got {val!r}.'
        )


@dataclasses.dataclass(frozen=True)
class CalloutSpec(_Scoped):
  """A highlighted message box.

  Attributes:
    text: Message text.
    title: Optional title.
    tone: Colour tone of the box.
    links: (label, url) pairs shown after the text, for example documentation.
  """

  text: str
  title: str | None = None
  tone: Tone = 'info'
  links: Sequence[tuple[str, str]] = ()

  def __post_init__(self):
    _validate_tone(self.tone, 'Callout')
    object.__setattr__(
        self, 'links', _validate_http_links(self.links, 'Callout')
    )


@dataclasses.dataclass(frozen=True)
class TextSpec(_Scoped):
  """A paragraph of plain text.

  Attributes:
    text: Paragraph text.
    detail: Renders as a smaller, muted note instead of body text.
    takeaway: Renders as a takeaway line (`→ ...`) styled like chart
      descriptions.
    links: (label, url) documentation links shown after the text.
  """

  text: str
  detail: bool = False
  takeaway: bool = False
  links: Sequence[tuple[str, str]] = ()

  def __post_init__(self):
    if self.detail and self.takeaway:
      raise ValueError('TextSpec cannot set both detail and takeaway.')
    object.__setattr__(self, 'links', _validate_http_links(self.links, 'Text'))


@dataclasses.dataclass(frozen=True)
class CheckSpec:
  """One checklist entry in a `SectionSpec`.

  Attributes:
    status: Check outcome (`'pass'`, `'warn'`, `'fail'`, or `'info'`).
    text: Checklist item text.
    detail: Optional supporting detail shown in parentheses.
  """

  status: CheckStatus
  text: str
  detail: str | None = None

  def __post_init__(self):
    if self.status not in _CHECK_STATUSES:
      raise ValueError(
          f'Unsupported check status {self.status!r}; expected one of'
          f' {sorted(_CHECK_STATUSES)}.'
      )
    if not isinstance(self.text, str):
      raise ValueError(
          f'Check text must be a string, got {type(self.text).__name__}.'
      )


@dataclasses.dataclass(frozen=True)
class ParagraphSpec:
  """One paragraph entry in a `SectionSpec`.

  Attributes:
    text: Paragraph body text.
    label: Optional bold label prefix rendered before the paragraph text.
    buttons: Optional inline action buttons rendered after the paragraph text.
  """

  text: str
  label: str | None = None
  buttons: Sequence['Button'] = ()

  def __post_init__(self):
    if not isinstance(self.text, str):
      raise ValueError(
          f'Paragraph text must be a string, got {type(self.text).__name__}.'
      )
    object.__setattr__(
        self, 'buttons', _typed_tuple(self.buttons, Button, 'Paragraph buttons')
    )


def _as_check_spec(item: Any) -> CheckSpec:
  """Normalizes a `CheckSpec`, mapping, or check object to `CheckSpec`."""
  return CheckSpec(
      status=_field_value(item, 'status'),
      text=_field_value(item, 'text'),
      detail=_field_value(item, 'detail'),
  )


def _as_paragraph_spec(item: Any) -> ParagraphSpec:
  """Normalizes a `ParagraphSpec`, mapping, or object to `ParagraphSpec`."""
  buttons = _field_value(item, 'buttons')
  return ParagraphSpec(
      text=_field_value(item, 'text'),
      label=_field_value(item, 'label'),
      buttons=() if buttons is None else buttons,
  )


@dataclasses.dataclass(frozen=True)
class SectionSpec(_Scoped):
  """A titled section containing checklist items and/or paragraphs.

  Attributes:
    title: Optional heading.
    checks: Checklist entries (`CheckSpec`, mapping with `status`/`text` and
      optional `detail`, or object with matching attributes).
    paragraphs: Paragraph entries (`ParagraphSpec`, mapping with `text` and
      optional `label`/`buttons`, or object with matching attributes).
    css_class: Optional CSS class applied to rendered paragraphs.
  """

  title: str = ''
  checks: Sequence[Any] = ()
  paragraphs: Sequence[Any] = ()
  css_class: str = ''

  def __post_init__(self):
    for field_name in ('checks', 'paragraphs'):
      raw = getattr(self, field_name)
      if isinstance(raw, (str, bytes, Mapping)):
        raise TypeError(
            f'Section {field_name} must be a sequence of items, not '
            f'{type(raw).__name__}.'
        )
    object.__setattr__(
        self, 'checks', tuple(_as_check_spec(c) for c in self.checks)
    )
    object.__setattr__(
        self,
        'paragraphs',
        tuple(_as_paragraph_spec(p) for p in self.paragraphs),
    )


@dataclasses.dataclass(frozen=True)
class Button:
  """A button that downloads `payload` as `filename` or copies it.

  Attributes:
    label: Button text.
    payload: Text to download or copy, for example CSV or code.
    filename: Download file name (defaults to `'download.csv'` when
      `action='download'`; must be `None` when `action='copy'`).
    mime: MIME type of the download (defaults to `'text/csv'` when
      `action='download'`; must be `None` when `action='copy'`).
    action: `'download'` saves the payload as a file; `'copy'` puts it on the
      clipboard.
  """

  label: str
  payload: str
  filename: str | None = None
  mime: DownloadMime | None = None
  action: ButtonAction = 'download'

  def __post_init__(self):
    # Like `Finding`, so a wrong payload fails here instead of in the page.
    if not isinstance(self.payload, str):
      raise TypeError(
          f'Button payload must be a string, got {type(self.payload).__name__}.'
      )
    if self.action not in _BUTTON_ACTIONS:
      raise ValueError(
          f'Button action must be one of {sorted(_BUTTON_ACTIONS)}, '
          f'got {self.action!r}.'
      )
    if self.action == 'copy':
      if self.filename is not None or self.mime is not None:
        raise ValueError(
            'Copy buttons do not accept filename or mime; got '
            f'filename={self.filename!r}, mime={self.mime!r}.'
        )
      return
    mime = 'text/csv' if self.mime is None else self.mime
    if mime not in _DOWNLOAD_MIMES:
      raise ValueError(
          f'Button mime must be one of {sorted(_DOWNLOAD_MIMES)}, '
          f'got {mime!r}.'
      )
    filename = 'download.csv' if self.filename is None else self.filename
    allowed_exts = ('.csv', '.txt', '.json')
    cleaned = filename.strip()
    _, ext = os.path.splitext(cleaned.lower())
    if (
        '/' in filename
        or '\\' in filename
        or ext not in allowed_exts
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in filename)
    ):
      raise ValueError(
          f'Button filename must be a safe {allowed_exts} file name, got '
          f'{filename!r}.'
      )
    object.__setattr__(self, 'mime', mime)
    object.__setattr__(self, 'filename', cleaned)

  @property
  def href(self) -> str:
    """Data URI that downloads the payload."""
    if self.action != 'download':
      raise ValueError('Only download buttons have a data URI href.')
    encoded = base64.b64encode(self.payload.encode('utf-8')).decode('ascii')
    return f'data:{self.mime};charset=utf-8;base64,{encoded}'


@dataclasses.dataclass(frozen=True)
class Finding:
  """One finding banner (error, warning, or info) with optional code/buttons.

  Attributes:
    text: Message text.
    code: Optional code shown after the text in a monospace font.
    buttons: Optional inline buttons shown after the text and code.
  """

  text: str
  code: str | None = None
  buttons: Sequence[Button] = ()

  def __post_init__(self):
    if not isinstance(self.text, str):
      raise TypeError(
          f'Finding text must be a string, got {type(self.text).__name__}.'
      )
    if self.code is not None and not isinstance(self.code, str):
      raise TypeError(
          'Finding code must be a string or None, got '
          f'{type(self.code).__name__}.'
      )
    object.__setattr__(
        self, 'buttons', _typed_tuple(self.buttons, Button, 'Finding buttons')
    )


@dataclasses.dataclass(frozen=True)
class ButtonsSpec(_Scoped):
  """A row of buttons.

  Attributes:
    buttons: Buttons of the row.
  """

  buttons: Sequence[Button]

  def __post_init__(self):
    object.__setattr__(
        self, 'buttons', _typed_tuple(self.buttons, Button, 'ButtonsSpec')
    )


@dataclasses.dataclass(frozen=True)
class LegendItem:
  """One group entry in a map legend.

  Attributes:
    color: Validated CSS hex colour (`#RGB` or `#RRGGBB`).
    title: Display title of the group.
    count: Number of geos in the group.
    share: Formatted conversion share.
    names: Comma-separated sample geo names.
  """

  color: str
  title: str
  count: int
  share: str
  names: str

  def __post_init__(self):
    if not _is_hex_color(self.color):
      raise ValueError(
          'LegendItem color must be a hex colour (#RGB or #RRGGBB), got '
          f'{self.color!r}.'
      )


@dataclasses.dataclass(frozen=True)
class LegendSpec(_Scoped):
  """A validated colour-swatch legend for geo assignments.

  Attributes:
    items: Legend entries to render.
    share_label: Noun describing what `item.share` is a share of.
  """

  items: Sequence[LegendItem]
  share_label: str = 'conversions'

  def __post_init__(self):
    object.__setattr__(
        self, 'items', _typed_tuple(self.items, LegendItem, 'LegendSpec')
    )
    if not isinstance(self.share_label, str) or not self.share_label.strip():
      raise ValueError(
          'LegendSpec share_label must be a non-empty string, got '
          f'{self.share_label!r}.'
      )


@dataclasses.dataclass(frozen=True)
class RowSpec(_Scoped):
  """Lays out child specs side by side.

  Attributes:
    specs: Child specs, left to right; None entries are skipped.
    errors: Error messages shown full-width above the row.
    warnings: Warnings shown full-width above the row.
    infos: Notes shown full-width above the row.
  """

  specs: Sequence['Spec | None']
  errors: Sequence['str | Finding'] | None = None
  warnings: Sequence['str | Finding'] | None = None
  infos: Sequence['str | Finding'] | None = None

  def __post_init__(self):
    normalized = _sequence_tuple(self.specs, 'RowSpec specs')
    for child in normalized:
      if child is not None and not isinstance(child, Spec):
        raise TypeError(
            'RowSpec specs entries must be Spec instances or None, got '
            f'{type(child).__name__}.'
        )
    object.__setattr__(self, 'specs', normalized)
    _freeze_findings(self, 'RowSpec')


@dataclasses.dataclass(frozen=True)
class CustomBlockSpec(_Scoped):
  """A one-off block rendered from a template next to this module with params.

  Attributes:
    template: File name of the template.
    params: Template variables.
  """

  template: str
  params: Mapping[str, Any] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    # render() passes the scoping fields as keyword arguments next to the
    # params, so a param with any of those names would collide.
    reserved = sorted(
        {'report_view', 'candidate', 'hidden_for'} & set(self.params)
    )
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


Spec = (
    ChartSpec
    | TableSpec
    | StatsSectionSpec
    | CalloutSpec
    | TextSpec
    | ButtonsSpec
    | LegendSpec
    | SectionSpec
    | RowSpec
    | CustomBlockSpec
)

_TEMPLATES = {
    ChartSpec: 'chart.html.jinja',
    TableSpec: 'table.html.jinja',
    StatsSectionSpec: 'stats_section.html.jinja',
    CalloutSpec: 'callout.html.jinja',
    TextSpec: 'text.html.jinja',
    ButtonsSpec: 'buttons.html.jinja',
    LegendSpec: 'legend.html.jinja',
    SectionSpec: 'section.html.jinja',
    RowSpec: 'row.html.jinja',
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
            hidden_for=spec.hidden_for,
        )
    )
  template = template_env.get_template(_TEMPLATES[type(spec)])
  params: dict[str, Any] = {
      field.name: getattr(spec, field.name)
      for field in dataclasses.fields(spec)
  }
  if isinstance(spec, ChartSpec):
    params['id'] = page.register_chart(spec)
    params['legends'] = [
        _create_spec_html(template_env, page, legend) for legend in spec.legends
    ]
  elif isinstance(spec, TableSpec):
    page.register_id(spec.id)
  elif isinstance(spec, StatsSectionSpec):
    params['stats'] = _create_stats_htmls(template_env, spec.stats)
  elif isinstance(spec, RowSpec):
    params['specs'] = [
        _create_spec_html(template_env, page, child)
        for child in spec.specs
        if child is not None
    ]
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
    # Element IDs of the page's charts and tables.
    self.ids: set[str] = set()

  def register_id(self, element_id: str) -> None:
    """Reserves a non-empty chart or table element ID on the page."""
    if not element_id:
      return
    if element_id in self.ids:
      raise ValueError(f'Duplicate element id {element_id!r}.')
    self.ids.add(element_id)

  def register_chart(self, spec: ChartSpec) -> str:
    """Stores a chart and returns its page-unique element ID."""
    chart_id = spec.id
    if not chart_id:
      n = len(self.charts) + 1
      while f'geox-chart-{n}' in self.ids:
        n += 1
      chart_id = f'geox-chart-{n}'
    self.register_id(chart_id)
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
    self.tests['hex_color'] = _is_hex_color
    self.tests['positive_int'] = _is_positive_int
    self.tests['tone'] = _is_tone


def _report_env(template_env: jinja2.Environment) -> _ReportEnvironment:
  """Returns `template_env` as a `_ReportEnvironment` or raises ValueError."""
  if not isinstance(template_env, _ReportEnvironment):
    raise ValueError('Use create_template_env() to create the environment.')
  return template_env


# Numbers as the reports format them ('-$1,200', '-5.00%'), optionally with an
# interval ('-1,000 [-1,658, -342]'); these stay unprefixed.
_AMOUNT = r'-?[$€£¥₹]?(?:[1-9]\d{0,2}(?:,\d{3})+|\d+)(?:\.\d+)?%?'
_FORMATTED = re.compile(rf'{_AMOUNT}( \[{_AMOUNT}, {_AMOUNT}\])?')
# Characters that make spreadsheet apps evaluate a cell as a formula.
_FORMULA_PREFIXES = ('=', '+', '-', '@', '\t', '\r', '\n')


def _is_finite_number(text: str) -> bool:
  """Returns whether `text` is a finite number without `+`, `_`, or padding."""
  if text.startswith('+') or '_' in text or text != text.strip():
    return False
  try:
    return math.isfinite(float(text))
  except ValueError:
    return False


def without_formulas(value: Any) -> str:
  """Neutralises spreadsheet formulas in a CSV cell value.

  Numbers (including negative ones) are kept as they are.

  Args:
    value: The cell value.

  Returns:
    The value as text, prefixed with `'` if a spreadsheet would evaluate it.
  """
  text = '' if value is None else str(value)
  if _is_finite_number(text) or _FORMATTED.fullmatch(text):
    return text
  if text.lstrip(' ').startswith(_FORMULA_PREFIXES) or text.lstrip().startswith(
      _FORMULA_PREFIXES
  ):
    return "'" + text
  return text


def to_csv(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
  """Serialises rows to CSV text with formula neutralisation."""
  buffer = io.StringIO()
  writer = csv.writer(buffer, lineterminator='\n')
  writer.writerow([without_formulas(c) for c in columns])
  for row in rows:
    writer.writerow([without_formulas(row.get(c)) for c in columns])
  return buffer.getvalue()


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
