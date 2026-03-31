# Normalized point schema (after `raw_loader` / `field_cleaning`)

## Canonical dynamic state (model-facing)

`S(t) = {LON, LAT, SOG, COG}`

All four are required columns after normalization. Units:

- `LON`, `LAT`: decimal degrees (WGS84)
- `SOG`: knots
- `COG`: degrees [0, 360) when valid

## Core columns

| Column       | Type / semantics |
|--------------|------------------|
| `MMSI`       | int or str, vessel id |
| `TIMESTAMP`  | `datetime64[ns]` UTC-normalized **naive** (parsed from UTC sources; see `time_utils.ensure_utc_datetime_series`) |
| `LON`        | float |
| `LAT`        | float |
| `SOG`        | float, knots |
| `COG`        | float; NaN if invalid (e.g. raw 360.0) |
| `HEADING`    | optional float; NaN if invalid (e.g. raw 511) |
| `region_id`  | str, set after bbox slice |
| `COG_valid`  | optional bool; False when raw COG was 360.0 |
| `HEADING_valid` | optional bool; False when raw Heading was 511 |

## Invalid AIS codes

- **Heading = 511**: not a valid heading; stored as NaN (or marked invalid), never used as a real angle.
- **COG = 360.0**: not a valid course; stored as NaN (or marked invalid), distinct from 0°.

## Derived (Round 2+)

- `voyage_id`, `cluster_id`, normalized features — not part of Round 1 baseline tables.
