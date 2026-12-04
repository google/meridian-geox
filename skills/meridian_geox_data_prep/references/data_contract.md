# Data contract for `prepared_data.csv`

Source of truth: `meridian_geox.api.DataSchema` and `validation.py` (1.0.x);
the GeoX docs page "Prepare your pretest data"
(`https://developers.google.com/meridian/geox/prepare-your-pretest-data`).

## Schema

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Column         | Type                | Rules                                                              |
| -------------- | ------------------- | ------------------------------------------------------------------ |
| `date`         | date (`YYYY-MM-DD`) | Required, non-null, **daily** cadence.                             |
| `location`     | string              | Required, non-empty. Keep as string (ZIP leading zeros).           |
| `conversions`  | float               | Required, non-null. Total over all rows must be > 0.               |
| `spend`        | float, ≥ 0          | Single-cell only. Required for GO_DARK / HEAVY_UP.                 |
| `spend_cell_k` | float, ≥ 0          | Multi-cell (k = 1..cells). Required for GO_DARK / HEAVY_UP cell k. |

<!-- mdformat on -->

*   `run_design` and `analyze` lower-case column names;
    `check_design_data_quality` does not (a `Date` column raises `KeyError`), so
    rename columns to these lower-case names before calling it.
*   Use either `spend` (one cell) or `spend_cell_k` (several cells), never both.
    For a single-cell study, use `spend`, not `spend_cell_1`: analysis only
    reads `spend` when `cell_count == 1`, so a single-cell `spend_cell_1`
    silently drops iCPD (and therefore calibration). For a multi-cell study,
    drop any `spend` column: when it exists, `run_design` uses it as cell 1's
    spend and ignores every `spend_cell_k`, while multi-cell `analyze` reads
    only `spend_cell_k`.
*   For multi-cell studies that change the **same** campaigns in every cell, the
    `spend_cell_k` columns are identical; for different channels they differ
    ("Prepare your pretest data" in the GeoX docs). For identical columns, map
    the spend column to `spend_cell_1` in the prep script and copy it to the
    other cells with `SPEND_COPIES`.
*   One row per (date, location). The library sums duplicates and fills a
    missing (date, location) cell with 0 only when that date has data for
    another geo; a date with no data for any geo is dropped, and the days around
    it are treated as consecutive.
*   Store `conversions` and spend as decimals (float64): the schema doesn't
    convert types, so an integer column fails validation.
*   Read the file back with `pd.read_csv(path, dtype={"location": str},
    parse_dates=["date"], keep_default_na=False)`: the library doesn't parse
    date strings, `location` must stay a string, and `keep_default_na=False`
    keeps a geo named `NA` (Namibia's country code) from turning into a blank.

## Validation rules the library enforces (hard errors)

*   Schema above; total conversions > 0; no weekly pattern (all date gaps = 7).
    The skill is stricter: it stops unless the most common date gap is 1 day.
*   Design: unique dates ≥ 3 × `experiment_duration` days; geos left after
    `excluded_geos` ≥ 2 × (`cell_count` + 1); `excluded_geos` ∩
    `included_control_geos` = ∅; `max_conversions_percent` < 0.5. Both counts
    run before the quality checks: they include every date and every outlier
    geo, and subtract only the manual `excluded_geos`.
*   Analysis: analysis-data geos (minus design exclusions) must equal the
    design's geos exactly; pretest dates ≥ 3 × duration.

## Cleaning rules (skill-level)

Each default below is what to use when the user gives a generic approval (Core
Principle 3). Report every default you applied. Rows with no default need the
user's own answer; a generic approval doesn't settle them.

<!-- mdformat off(GitHub renders a table row only when it is on one line) -->

| Issue                     | Rule |
| ------------------------- | ---- |
| Ambiguous dates           | If every day value ≤ 12, ask the user for the order. Never guess, so there is no default. |
| Numbers as text           | Strip currency symbols, spaces, and thousands separators. Ask which decimal separator the export uses if unclear (never guess per cell). By default, use the separator the raw profile points to. Any other text (`N/A`, `-`, `12.5k`) stops the script, with no default. Never turn it into 0 or guess a multiplier; only the text the user says means no data (`BLANK_TOKENS`) counts as blank. |
| Negative KPI              | Ask. The GeoX docs say not to use metrics that can contain negative values (such as net revenue after refunds). Recommend gross values, with a net-to-gross ratio applied post-test. By default, keep the exported values, quote the docs to the user, and record the deviation in the report. |
| Negative spend            | Stop and ask; the schema rejects it. No default. |
| Null KPI/spend            | Count only cells empty in the export (and `BLANK_TOKENS`). Report count by column; ask whether 0 is correct. By default, fill KPI and spend blanks with 0 and drop rows with no date or geo. |
| Duplicates                | Report count; ask whether summing is intended (library default) or a data error. By default, sum them. |
| Missing (date, geo) cells | Report count and share; the library zero-fills them on dates that exist. They count as zeros in the 50% zero-response check. The 30% missing-days check counts only calendar days with no positive total across all geos (dates absent from the file, or with a zero or negative total). |
| Dates with no data        | Ask. The library drops them and treats the days around them as consecutive. Record genuine zero days so that the script adds zero rows for every geo. By default, continue without them and list them in the report. |
| Non-daily data            | Stop unless the most common date gap is 1 day. Never disaggregate; no default. |

<!-- mdformat on -->
