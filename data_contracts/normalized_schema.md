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
| `SOG_valid`  | optional bool; False when raw SOG used the “unavailable” sentinel (MarineCadastre: 102.3 kn) |
| `DRAFT`      | optional float, meters after `draft_normalization` (may rescale per MMSI from decimeters) |

## Invalid AIS codes

- **Heading = 511**: not a valid heading; stored as NaN (or marked invalid), never used as a real angle.
- **COG = 360.0**: not a valid course; stored as NaN (or marked invalid), distinct from 0°.
- **SOG = 102.3**: “speed not available” sentinel on many AIS exports; stored as NaN with `SOG_valid=False` (see `configs/preprocess.yaml` `invalid_ais_codes`).

## Derived (Round 2+)

- `voyage_id`, `cluster_id`, normalized features — not part of Round 1 baseline tables.
