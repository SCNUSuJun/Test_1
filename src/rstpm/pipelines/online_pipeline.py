"""Load registry + resampled context and replay rows through ``OnlinePredictionService``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from rstpm.clustering.cddtw_pipeline import load_resampled_day, load_resampled_merged
from rstpm.domain.enums import ArtifactKind
from rstpm.inference.service_core import OnlinePredictionService, PredictionResult, load_registry
from rstpm.io.artifact_layout import static_artifact_partition
from rstpm.io.artifact_store import ArtifactStore
from rstpm.pipelines.offline_pipeline import artifact_store
from rstpm.utils.io_utils import resolve_path

logger = logging.getLogger(__name__)


def load_cluster_assignments_df(store: ArtifactStore, region_id: str, partition: str) -> pd.DataFrame:
    ap = store.parquet_path(ArtifactKind.CLUSTERS, region_id, partition, "assignments.parquet")
    if ap.is_file():
        return pd.read_parquet(ap)
    ap2 = store.region_level_path(ArtifactKind.CLUSTERS, region_id, "assignments.parquet")
    return pd.read_parquet(ap2) if ap2.is_file() else pd.DataFrame()


def run_online_replay(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    day_str: str | None,
    replay_df: pd.DataFrame,
    horizon: int = 6,
    *,
    resampled_source: str = "merged",
    artifact_partition: str | None = None,
) -> list[PredictionResult]:
    """
    ``replay_df`` must contain MMSI, TIMESTAMP, LON, LAT, SOG, COG (normalized names).

    ``resampled_source``: ``merged`` loads ``all_voyages.parquet`` + ``artifact_partition`` static;
    ``daily`` uses ``day_str`` dated partition.
    """
    from rstpm.utils.time_utils import date_to_dataframe_partition_str, parse_iso_date

    store = artifact_store(project_root, cfg)
    if resampled_source == "merged":
        resampled = load_resampled_merged(store, region_id)
        part = artifact_partition or static_artifact_partition(cfg)
    else:
        if not day_str:
            raise ValueError("day_str is required when resampled_source=daily")
        day = parse_iso_date(day_str)
        part = artifact_partition or date_to_dataframe_partition_str(day)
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

    assignments_df = load_cluster_assignments_df(store, region_id, part)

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
