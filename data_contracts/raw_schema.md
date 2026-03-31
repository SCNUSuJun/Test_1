# Raw AIS schema (inside daily ZIP / CSV)

## Constraints

- Raw ZIP archives and extracted CSVs are **read-only**; downstream writes go to `artifacts/` only.
- Files are large; readers must support **chunked** reads and **column subsetting**.

## MarineCadastre-style columns (typical 17 attributes)

Logical fields and example raw headers (exact mapping in `configs/dataset.yaml` under `read.raw_column_map` / `raw_column_aliases`):

| Logical field        | Example raw names                                      |
|----------------------|--------------------------------------------------------|
| MMSI                 | `MMSI`, `mmsi`                                         |
| Timestamp            | `BaseDateTime`, `timestamp`, `Time`                    |
| Longitude            | `LON`, `longitude`, `LNG`                              |
| Latitude             | `LAT`, `latitude`                                      |
| SOG (knots)          | `SOG`, `Speed over ground`                             |
| COG (degrees)        | `COG`, `Course over ground`                            |
| Heading              | `Heading`, `heading` (511 = invalid)                   |
| Vessel name          | `VesselName`                                           |
| IMO                  | `IMO`                                                  |
| Call sign            | `CallSign`                                             |
| Vessel type (code)   | `VesselType`                                           |
| Navigational status  | `Status`                                               |
| Length               | `Length`                                               |
| Width                | `Width`, `Beam`                                        |
| Draft                | `Draft`                                                |
| Cargo type code      | `Cargo`                                                |
| Transceiver class    | `TransceiverClass`                                     |

## ZIP layout

- One ZIP per calendar day (naming convention is site-specific).
- Each ZIP contains one or more `.csv` files (possibly nested); `archive_reader` enumerates CSV members.
