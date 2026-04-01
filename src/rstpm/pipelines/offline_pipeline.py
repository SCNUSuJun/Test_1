"""Offline chain: region slice → preprocess → voyages → resampled trajectories."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from rstpm.domain import constants as C
from rstpm.domain.enums import ArtifactKind
from rstpm.domain.schemas import region_from_config
from rstpm.io.archive_reader import enumerate_zip_paths, first_csv_name, read_zip_csv_chunks
from rstpm.io.artifact_store import ArtifactStore
from rstpm.io.raw_loader import load_normalized_chunk, raw_csv_usecols_from_config
from rstpm.io.region_extractor import extract_region
from rstpm.preprocess.preprocess_pipeline import run_preprocess_pipeline
from rstpm.trajectory.resampling import resample_all_voyages
from rstpm.trajectory.segmentation import build_voyages
from rstpm.io.artifact_layout import (
    CLEAN_POINTS_FILENAME,
    LEGACY_CLEAN_POINTS_FILENAME,
    MERGED_RESAMPLED_FILENAME,
    clustering_train_year,
)
from rstpm.utils.io_utils import resolve_path
from rstpm.utils.time_utils import date_to_dataframe_partition_str, iter_dates_inclusive

logger = logging.getLogger(__name__)


def preprocess_block(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Build the preprocess subsection from merged config.

    ``configs/preprocess.yaml`` merges ``quality``, ``stay``, ``voyages``, ``resample`` at top level.
    """
    return {
        "quality": cfg.get("quality") or {},
        "invalid_ais_codes": cfg.get("invalid_ais_codes") or {},
        "draft_normalization": cfg.get("draft_normalization") or {},
        "vessel_filters": cfg.get("vessel_filters") or {},
        "stay": cfg.get("stay") or {},
        "voyages": cfg.get("voyages") or {},
        "resample": cfg.get("resample") or {},
    }


def _artifacts_store(project_root: Path, cfg: dict[str, Any]) -> ArtifactStore:
    root = resolve_path(project_root, cfg["paths"]["artifacts_root"])
    return ArtifactStore(artifacts_root=root)


def artifact_store(project_root: Path, cfg: dict[str, Any]) -> ArtifactStore:
    """Public accessor for ``ArtifactStore`` from merged config."""
    return _artifacts_store(project_root, cfg)


def _raw_root(project_root: Path, cfg: dict[str, Any]) -> Path:
    raw = (cfg.get("paths") or {}).get("raw_data_root") or ""
    if not str(raw).strip():
        raise ValueError("paths.raw_data_root is empty; set in configs/dataset.yaml or AIS_DATA_ROOT")
    return resolve_path(project_root, raw)


def _read_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("read") or {}


def iter_zip_paths_for_config(project_root: Path, cfg: dict[str, Any]) -> list[Path]:
    """Enumerate ZIP paths under raw root using dataset glob."""
    root = _raw_root(project_root, cfg)
    glob_pat = (cfg.get("paths") or {}).get("raw_zip_glob", "**/*.zip")
    return enumerate_zip_paths(root, glob_pat)


def run_region_slice_day(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    day: date,
    zip_path: Path | None = None,
) -> tuple[Path, int]:
    """
    Read one daily ZIP, normalize columns, bbox-slice, write region_slices artifact.

    Returns (parquet_path, row_count).
    """
    read_c = _read_cfg(cfg)
    chunk_rows = int(read_c.get("chunk_rows", 200_000))
    regions_map = cfg.get("regions") or {}
    bbox = region_from_config(region_id, regions_map)

    if zip_path is None:
        candidates = iter_zip_paths_for_config(project_root, cfg)
        ds = day.isoformat()
        ds_compact = ds.replace("-", "")
        matching = [p for p in candidates if ds in p.name or ds_compact in p.name]
        if not matching:
            raise FileNotFoundError(f"No ZIP found for date {ds} under {_raw_root(project_root, cfg)}")
        zip_path = matching[0]
        if len(matching) > 1:
            logger.warning("Multiple ZIPs match %s; using %s", ds, zip_path)

    store_early = _artifacts_store(project_root, cfg)
    from rstpm.io.archive_health import load_unreadable_zip_paths

    if zip_path.name in load_unreadable_zip_paths(store_early.artifacts_root):
        logger.warning("Skipping ZIP marked unreadable in archive health report: %s", zip_path)
        part = date_to_dataframe_partition_str(day)
        path = store_early.write_parquet(
            pd.DataFrame(), ArtifactKind.REGION_SLICES, region_id, part, "slice.parquet"
        )
        store_early.write_json(
            {"rows": 0, "skipped": "unreadable_zip", "zip_path": str(zip_path)},
            ArtifactKind.REGION_SLICES,
            region_id,
            part,
            "manifest.json",
        )
        return path, 0

    csv_name = first_csv_name(zip_path)
    if not csv_name:
        raise FileNotFoundError(f"No CSV in ZIP: {zip_path}")

    parts: list[pd.DataFrame] = []
    for chunk in _iter_slice_chunks(zip_path, csv_name, read_c, chunk_rows):
        norm = load_normalized_chunk(chunk, read_c)
        if norm.empty:
            continue
        sliced = extract_region(norm, bbox, region_id)
        if not sliced.empty:
            parts.append(sliced)

    if not parts:
        df = pd.DataFrame()
    else:
        df = pd.concat(parts, ignore_index=True)

    store = store_early
    part = date_to_dataframe_partition_str(day)
    path = store.write_parquet(df, ArtifactKind.REGION_SLICES, region_id, part, "slice.parquet")
    store.write_json(
        {"rows": len(df), "zip_path": str(zip_path), "csv_member": csv_name},
        ArtifactKind.REGION_SLICES,
        region_id,
        part,
        "manifest.json",
    )
    return path, len(df)


def read_clean_points_partition(store: ArtifactStore, region_id: str, part: str) -> pd.DataFrame:
    """Load clean_points; prefer ``points.parquet`` (正式方案 §5.3), else legacy ``clean.parquet``."""
    p_new = store.parquet_path(ArtifactKind.CLEAN_POINTS, region_id, part, CLEAN_POINTS_FILENAME)
    if p_new.is_file():
        return store.read_parquet(ArtifactKind.CLEAN_POINTS, region_id, part, CLEAN_POINTS_FILENAME)
    return store.read_parquet(ArtifactKind.CLEAN_POINTS, region_id, part, LEGACY_CLEAN_POINTS_FILENAME)


def run_preprocess_day(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    day: date,
) -> tuple[Path, int]:
    """Load region slice, run preprocess pipeline, write clean_points."""
    store = _artifacts_store(project_root, cfg)
    part = date_to_dataframe_partition_str(day)
    df = store.read_parquet(ArtifactKind.REGION_SLICES, region_id, part, "slice.parquet")
    pcfg = preprocess_block(cfg)
    clean = run_preprocess_pipeline(df, pcfg)
    path = store.write_parquet(clean, ArtifactKind.CLEAN_POINTS, region_id, part, CLEAN_POINTS_FILENAME)
    store.write_json({"rows": len(clean)}, ArtifactKind.CLEAN_POINTS, region_id, part, "manifest.json")
    return path, len(clean)


def run_voyages_and_resample_day(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    day: date,
) -> tuple[Path, Path, int, int]:
    """Load clean_points, build voyages, resample; write both artifacts."""
    store = _artifacts_store(project_root, cfg)
    part = date_to_dataframe_partition_str(day)
    df = read_clean_points_partition(store, region_id, part)
    pcfg = preprocess_block(cfg)
    voy = build_voyages(df, pcfg)
    vpath = store.write_parquet(voy, ArtifactKind.VOYAGES, region_id, part, "voyages.parquet")
    store.write_json({"rows": len(voy)}, ArtifactKind.VOYAGES, region_id, part, "manifest.json")
    res = resample_all_voyages(voy, pcfg)
    rpath = store.write_parquet(
        res, ArtifactKind.RESAMPLED_TRAJECTORIES, region_id, part, "resampled.parquet"
    )
    store.write_json(
        {"rows": len(res)}, ArtifactKind.RESAMPLED_TRAJECTORIES, region_id, part, "manifest.json"
    )
    return vpath, rpath, len(voy), len(res)


def merge_clean_points_range(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    date_start: date,
    date_end: date,
) -> pd.DataFrame:
    """
    Concatenate daily clean_points over ``[date_start, date_end]`` (正式方案 §9.1, 陷阱七).

    Rows are sorted by MMSI and TIMESTAMP for voyage construction.
    """
    store = _artifacts_store(project_root, cfg)
    frames: list[pd.DataFrame] = []
    for d in iter_dates_inclusive(date_start, date_end):
        part = date_to_dataframe_partition_str(d)
        p_legacy = store.parquet_path(
            ArtifactKind.CLEAN_POINTS, region_id, part, LEGACY_CLEAN_POINTS_FILENAME
        )
        p_new = store.parquet_path(ArtifactKind.CLEAN_POINTS, region_id, part, CLEAN_POINTS_FILENAME)
        if not p_new.is_file() and not p_legacy.is_file():
            logger.warning("Missing clean_points for %s region=%s; skip day.", part, region_id)
            continue
        frames.append(read_clean_points_partition(store, region_id, part))
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values([C.COL_MMSI, C.COL_TIMESTAMP], kind="mergesort")
    return merged


def run_voyages_and_resample_merged_range(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    date_start: date,
    date_end: date,
) -> tuple[Path, int, int]:
    """
    Build voyages and resampled trajectories on merged clean_points; write
    ``resampled_trajectories/{region_id}/all_voyages.parquet`` (正式方案 §5.3).
    """
    store = _artifacts_store(project_root, cfg)
    merged = merge_clean_points_range(project_root, cfg, region_id, date_start, date_end)
    if merged.empty:
        raise FileNotFoundError(
            f"No clean_points found for region {region_id} in range {date_start}..{date_end}"
        )
    pcfg = preprocess_block(cfg)
    voy = build_voyages(merged, pcfg)
    res = resample_all_voyages(voy, pcfg)
    rpath = store.write_region_level_parquet(
        res, ArtifactKind.RESAMPLED_TRAJECTORIES, region_id, MERGED_RESAMPLED_FILENAME
    )
    store.write_region_level_json(
        {
            "rows": len(res),
            "voyage_rows": len(voy),
            "date_start": date_start.isoformat(),
            "date_end": date_end.isoformat(),
            "merged_clean_sources": "daily clean_points partitions",
        },
        ArtifactKind.RESAMPLED_TRAJECTORIES,
        region_id,
        "all_voyages_manifest.json",
    )
    return rpath, len(voy), len(res)


def iter_days(date_start: date, date_end: date) -> Iterator[date]:
    """Inclusive date iterator."""
    yield from iter_dates_inclusive(date_start, date_end)


def _iter_slice_chunks(
    zip_path: Path,
    csv_name: str,
    read_c: dict[str, Any],
    chunk_rows: int,
) -> Iterator[pd.DataFrame]:
    """
    Yield CSV chunks from a ZIP member, preferring config-driven ``usecols``.

    Falls back to reading all columns if ``usecols`` does not match the file
    (e.g. alternate raw headers), so large-file runs stay chunked either way.
    """
    usecols = raw_csv_usecols_from_config(read_c)
    base_kw: dict[str, Any] = {
        "zip_path": zip_path,
        "csv_name": csv_name,
        "chunksize": chunk_rows,
        "low_memory": False,
    }
    if usecols:
        try:
            gen = read_zip_csv_chunks(**base_kw, usecols=usecols)
            first = next(gen)
        except (ValueError, TypeError, OSError) as exc:
            logger.warning("Chunk read with usecols failed (%s); retrying without usecols.", exc)
            yield from read_zip_csv_chunks(**base_kw, usecols=None)
            return
        except StopIteration:
            return
        yield first
        yield from gen
        return
    yield from read_zip_csv_chunks(**base_kw, usecols=None)


def run_cddtw_day(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    day: date,
) -> dict[str, Path]:
    """Load resampled partition, run CDDTW, write Round 2 clustering artifacts."""
    from rstpm.clustering.cddtw_pipeline import (
        load_resampled_day,
        run_cddtw_from_resampled_df,
        write_cddtw_artifacts,
    )

    store = _artifacts_store(project_root, cfg)
    df = load_resampled_day(store, region_id, day)
    result = run_cddtw_from_resampled_df(df, cfg)
    return write_cddtw_artifacts(store, region_id, day, result)


def run_cddtw_merged_train_year(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
) -> dict[str, Path]:
    """
    Load ``all_voyages.parquet``, restrict to clustering train-year rows, CDDTW, region-level artifacts.
    """
    from rstpm.clustering.cddtw_pipeline import (
        filter_resampled_for_clustering_train_year,
        load_resampled_merged,
        run_cddtw_from_resampled_df,
        write_cddtw_artifacts_region_level,
    )

    store = _artifacts_store(project_root, cfg)
    df = load_resampled_merged(store, region_id)
    df_c = filter_resampled_for_clustering_train_year(df, cfg)
    if df_c.empty:
        raise ValueError(
            "CDDTW input empty after clustering-year filter; check eval.clustering.train_year_only "
            "and merged resampled coverage."
        )
    result = run_cddtw_from_resampled_df(df_c, cfg)
    return write_cddtw_artifacts_region_level(store, region_id, result)


def run_build_datasets_day(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    day: date,
) -> Any:
    """Build per-cluster scaled window datasets from clusters + resampled artifacts."""
    from rstpm.datasets.dataset_pipeline import build_datasets_from_artifacts

    store = _artifacts_store(project_root, cfg)
    return build_datasets_from_artifacts(store, region_id, day, cfg)


def run_train_rstpm_day(
    project_root: Path,
    cfg: dict[str, Any],
    region_id: str,
    day: date,
    cluster_id: int | None = None,
    train_all: bool = False,
) -> Any:
    """Thin wrapper: train RSTPM LSTM for one day partition (single cluster or all)."""
    from rstpm.training.trainer import train_all_clusters, train_one_cluster
    from rstpm.utils.time_utils import date_to_dataframe_partition_str

    store = _artifacts_store(project_root, cfg)
    part = date_to_dataframe_partition_str(day)
    if train_all:
        return train_all_clusters(
            project_root,
            cfg,
            store,
            region_id,
            part,
            "rstpm_lstm",
            registry_filename="registry.json",
        )
    if cluster_id is None:
        raise ValueError("run_train_rstpm_day requires cluster_id or train_all=True")
    return train_one_cluster(
        project_root,
        cfg,
        store,
        region_id,
        part,
        int(cluster_id),
        "rstpm_lstm",
        registry_filename="registry.json",
    )
