"""Canonical column names and AIS sentinel values."""

# --- Core columns (normalized tables) ---
COL_MMSI = "MMSI"
COL_TIMESTAMP = "TIMESTAMP"
COL_LON = "LON"
COL_LAT = "LAT"
COL_SOG = "SOG"
COL_COG = "COG"
COL_HEADING = "HEADING"
# MarineCadastre / normalized static attributes (optional after ingestion)
COL_VESSEL_TYPE = "VESSEL_TYPE"
COL_STATUS = "STATUS"
COL_LENGTH = "LENGTH"
COL_WIDTH = "WIDTH"
COL_DRAFT = "DRAFT"
COL_CARGO = "CARGO"
COL_TRANSCEIVER_CLASS = "TRANSCEIVER_CLASS"
COL_VESSEL_NAME = "VESSEL_NAME"
COL_IMO = "IMO"
COL_CALL_SIGN = "CALL_SIGN"
COL_REGION_ID = "region_id"
COL_VOYAGE_ID = "voyage_id"
COL_COARSE_CLUSTER_ID = "coarse_cluster_id"
COL_FINE_CLUSTER_ID = "fine_cluster_id"
COL_CLUSTER_ID = "cluster_id"

# --- Required for model state S(t) = {LON, LAT, SOG, COG} ---
CANONICAL_STATE_COLUMNS = (COL_LON, COL_LAT, COL_SOG, COL_COG)

# --- AIS invalid encodings (do not treat as real angles) ---
INVALID_HEADING_AIS = 511
INVALID_COG_AIS = 360.0
# MarineCadastre / ITU-R: 102.3 kn denotes SOG not available
INVALID_SOG_AIS = 102.3

# --- Optional validity flags (set by field_cleaning) ---
COL_COG_VALID = "COG_valid"
COL_HEADING_VALID = "HEADING_valid"
COL_SOG_VALID = "SOG_valid"

REQUIRED_NORMALIZED_COLUMNS = (
    COL_MMSI,
    COL_TIMESTAMP,
    COL_LON,
    COL_LAT,
    COL_SOG,
    COL_COG,
)

# --- Physical / unit constants (filters, geometry) ---
# International nautical mile definition: 1 kn = 1 NM/h = 1852 m / 3600 s
KNOTS_TO_METERS_PER_SECOND = 1852.0 / 3600.0
NANOSECONDS_PER_SECOND = 1_000_000_000
# WGS84 mean Earth radius (m), common approximation for short-range haversine
EARTH_MEAN_RADIUS_METERS = 6_371_000.0
