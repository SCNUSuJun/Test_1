# Online payload contract (Round 3+ placeholder)

Round 1 does **not** implement online ingestion. This document reserves the shape for future real-time stages.

## Intended future fields (informative)

- Latest window of normalized points for one `MMSI`: `LON`, `LAT`, `SOG`, `COG`, `TIMESTAMP`
- `region_id` / matched `cluster_id` (after Round 2–3)
- Optional multifork candidate branch ids and scores

Exact JSON/binary schema will be defined when `inference` module is implemented.
