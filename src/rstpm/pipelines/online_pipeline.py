"""Load registry + resampled context and replay rows through ``OnlinePredictionService``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from rstpm.clustering.cddtw_pipeline import load_resampled_day
from rstpm.domain.enums import ArtifactKind
from rstpm.inference.service_core import OnlinePredictionService, PredictionResult, load_registry
from rstpm.pipelines.offline_pipeline import artifact_store
from rstpm.utils.io_utils import resolve_path

logger = logging.getLogger(__name__)


def run_online_replay(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    day_str: str,
    replay_df: pd.DataFrame,
    horizon: int = 6,
) -> list[PredictionResult]:
    """
    ``replay_df`` must contain MMSI, TIMESTAMP, LON, LAT, SOG, COG (normalized names).

    Loads optional multifork ``channel_graph`` JSON and cluster ``assignments.parquet`` for the
    same partition as the registry, then injects them into ``OnlinePredictionService`` (Round 3
    routing closure).

    Returns list of ``PredictionResult`` (only when buffer filled).
    """
    from rstpm.utils.time_utils import date_to_dataframe_partition_str, parse_iso_date

    day = parse_iso_date(day_str)
    part = date_to_dataframe_partition_str(day)
    store = artifact_store(project_root, cfg)
    resampled = load_resampled_day(store, region_id, day)
    reg = load_registry(project_root, cfg, store, region_id, part)

    on = (cfg.get("inference") or {}).get("online") or {}
    channel_graph: dict[str, Any] | None = None
    gp = str(on.get("channel_graph_path", "")).strip()
    if gp:
        pth = resolve_path(project_root, gp)
        if pth.is_file():
            channel_graph = json.loads(pth.read_text(encoding="utf-8"))
        else:
            logger.warning("channel_graph_path set but file missing: %s", pth)

    ap = store.parquet_path(ArtifactKind.CLUSTERS, region_id, part, "assignments.parquet")
    assignments_df = pd.read_parquet(ap) if ap.is_file() else pd.DataFrame()

    svc = OnlinePredictionService(
        project_root,
        cfg,
        store,
        region_id,
        part,
        resampled,
        reg,
        horizon_default=horizon,
        channel_graph=channel_graph,
        assignments_df=assignments_df,
    )
    rows = (replay_df.iloc[i] for i in range(len(replay_df)))
    return svc.replay_stream(rows, horizon=horizon)


def iter_replay_from_parquet(path: Path) -> Iterator[pd.Series]:
    df = pd.read_parquet(path)
    for i in range(len(df)):
        yield df.iloc[i]
