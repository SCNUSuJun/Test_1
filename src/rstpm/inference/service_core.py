"""Single-record and stream replay entrypoints for online prediction."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch

from rstpm.domain import constants as C
from rstpm.domain.enums import ArtifactKind
from rstpm.features.history_priors import estimate_vessel_branch_prior
from rstpm.inference.cluster_matcher import ClusterMatcher
from rstpm.inference.online_buffer import OnlineBuffer
from rstpm.inference.postprocess import future_timestamps, inverse_state, resample_interval_seconds
from rstpm.inference.predictor import RollingPredictor
from rstpm.io.artifact_store import ArtifactStore
from rstpm.models.model_registry import ModelRegistry
from rstpm.preprocess.field_cleaning import run_field_cleaning
from rstpm.routing.branch_candidates import candidates_from_channel_graph
from rstpm.routing.branch_prediction import predict_paths_for_branches_from_raw
from rstpm.routing.branch_scoring import score_branches
from rstpm.utils.io_utils import resolve_path

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """One online prediction outcome."""

    mmsi: Any
    cluster_id: int
    match_distance: float
    next_state_raw: np.ndarray
    timestamps_future: list[pd.Timestamp] = field(default_factory=list)
    path_raw: np.ndarray | None = None
    branch_id_selected: str | None = None
    multifork_scores: list[dict[str, Any]] | None = None


class OnlinePredictionService:
    """
    Buffers AIS rows, matches cluster, runs RSTPM for matched cluster.

    Models are loaded lazily per cluster_id from ``registry.json``.
    Optional channel graph + assignments enable multifork scoring near configured forks.
    """

    def __init__(
        self,
        project_root: Path,
        cfg: dict[str, Any],
        store: ArtifactStore,
        region_id: str,
        partition: str,
        resampled_df: pd.DataFrame,
        registry: ModelRegistry,
        horizon_default: int | None = None,
        top_k_match: int | None = None,
        channel_graph: dict[str, Any] | None = None,
        assignments_df: pd.DataFrame | None = None,
    ) -> None:
        self.project_root = project_root
        self.cfg = cfg
        self.store = store
        self.region_id = region_id
        self.partition = partition
        self.registry = registry
        on = (cfg.get("inference") or {}).get("online") or {}
        self.horizon_default = int(horizon_default if horizon_default is not None else on.get("default_horizon", 6))
        self.top_k_match = int(top_k_match if top_k_match is not None else on.get("top_k_clusters", 3))
        self._fork_proximity_deg = float(on.get("fork_proximity_threshold_deg", 0.02))
        mf = on.get("multifork") or {}
        self._mf_w_prior = float(mf.get("w_prior", 1.0))
        self._mf_w_geom = float(mf.get("w_geom", 0.01))

        dcfg = cfg.get("dataset") or {}
        self.buffer = OnlineBuffer(maxlen=int(dcfg.get("window_length", 12)))
        mp = (cfg.get("inference") or {}).get("online") or {}
        self.matcher = ClusterMatcher(
            project_root,
            cfg,
            store,
            region_id,
            partition,
            resampled_df,
            max_points_feature=int(mp.get("matcher_max_points_feature", 500)),
        )
        self._predictors: dict[int, RollingPredictor] = {}
        self._device = torch.device(str(cfg.get("training", {}).get("device", "cpu")))

        if channel_graph is not None:
            self._channel_graph = channel_graph
        else:
            gp = str(on.get("channel_graph_path", "")).strip()
            if gp:
                pth = resolve_path(project_root, gp)
                if pth.is_file():
                    self._channel_graph = json.loads(pth.read_text(encoding="utf-8"))
                else:
                    logger.warning("channel_graph_path set but file missing: %s", pth)
                    self._channel_graph = None
            else:
                self._channel_graph = None

        if assignments_df is not None:
            self._assignments_df = assignments_df
        else:
            ap = store.parquet_path(ArtifactKind.CLUSTERS, region_id, partition, "assignments.parquet")
            if ap.is_file():
                self._assignments_df = pd.read_parquet(ap)
            else:
                self._assignments_df = pd.DataFrame()

    def _get_predictor(self, cluster_id: int) -> RollingPredictor:
        if cluster_id in self._predictors:
            return self._predictors[cluster_id]
        entry = self.registry.get(cluster_id)
        if entry is None:
            raise KeyError(f"no registry entry for cluster {cluster_id}")
        pred = RollingPredictor.from_checkpoint(
            self.project_root,
            self.cfg,
            entry.weights_path,
            entry.scaler_path,
            entry.window_length,
            self._device,
        )
        self._predictors[cluster_id] = pred
        return pred

    def _try_multifork_prediction(
        self,
        mmsi: Any,
        w_raw: np.ndarray,
        h: int,
        match_distance: float,
        ts_list: list[pd.Timestamp],
        clean: pd.Series,
    ) -> PredictionResult | None:
        """Return a multifork ``PredictionResult`` or ``None`` to fall back to single-branch logic."""
        if not self._channel_graph:
            return None
        lon, lat = float(w_raw[-1, 0]), float(w_raw[-1, 1])
        fork_ctx = candidates_from_channel_graph(
            self._channel_graph, (lon, lat), top_k=self.top_k_match, max_candidates=16
        )
        fx, fy = fork_ctx.fork_position_lonlat
        dist_deg = np.hypot(lon - fx, lat - fy)
        if dist_deg > self._fork_proximity_deg:
            return None

        predict_paths = predict_paths_for_branches_from_raw(
            self._get_predictor, fork_ctx.candidates, w_raw, h
        )
        sc_cands = [c for c in fork_ctx.candidates if c.branch_id in predict_paths]
        if len(sc_cands) < 2:
            return None

        prior_map = estimate_vessel_branch_prior(
            mmsi, fork_ctx.fork_id, self._assignments_df, fork_ctx.candidates
        )
        paths_for_score: dict[str, np.ndarray] = {}
        for br in sc_cands:
            pn = predict_paths[br.branch_id]
            pred_b = self._get_predictor(int(br.cluster_id))  # type: ignore[arg-type]
            paths_for_score[br.branch_id] = inverse_state(pred_b.scaler, pn)

        ranked = score_branches(
            sc_cands,
            prior_map,
            paths_for_score,
            w_prior=self._mf_w_prior,
            w_geom=self._mf_w_geom,
        )
        if not ranked:
            return None
        winner = ranked[0]
        win_br = next(b for b in sc_cands if b.branch_id == winner.branch_id)
        pred_w = self._get_predictor(int(win_br.cluster_id))  # type: ignore[arg-type]
        path_n = predict_paths[winner.branch_id]
        path_raw = inverse_state(pred_w.scaler, path_n)
        next_raw = np.asarray(path_raw[0], dtype=np.float64).reshape(-1) if len(path_raw) else np.zeros(4)

        last_ts = ts_list[-1] if ts_list else clean[C.COL_TIMESTAMP]
        if not isinstance(last_ts, pd.Timestamp):
            last_ts = pd.Timestamp(last_ts)
        ts_future = future_timestamps(last_ts, h, resample_interval_seconds(self.cfg))

        summary = [
            {
                "branch_id": s.branch_id,
                "total_score": float(s.total_score),
                "prior_log": float(s.prior_log),
                "geom_score": float(s.geom_score),
            }
            for s in ranked
        ]

        return PredictionResult(
            mmsi=mmsi,
            cluster_id=int(win_br.cluster_id),  # type: ignore[arg-type]
            match_distance=match_distance,
            next_state_raw=next_raw,
            timestamps_future=ts_future,
            path_raw=np.asarray(path_raw, dtype=np.float64),
            branch_id_selected=winner.branch_id,
            multifork_scores=summary,
        )

    def on_record(self, row: pd.Series, horizon: int | None = None) -> PredictionResult | None:
        """
        Ingest one record; return prediction when buffer full else ``None``.

        Applies field cleaning for invalid AIS angles.
        """
        h = horizon if horizon is not None else self.horizon_default
        clean = run_field_cleaning(pd.DataFrame([row]), self.cfg).iloc[0]
        if pd.isna(clean.get(C.COL_LON)) or pd.isna(clean.get(C.COL_LAT)):
            return None
        self.buffer.push_row(clean)
        mmsi = clean[C.COL_MMSI]
        w_raw, ts_list = self.buffer.window_array(mmsi)
        if w_raw is None:
            return None

        matches = self.matcher.match(w_raw, top_k=self.top_k_match)
        if not matches:
            return None
        best = matches[0]

        mf = self._try_multifork_prediction(mmsi, w_raw, h, best.distance, ts_list, clean)
        if mf is not None:
            return mf

        pred = self._get_predictor(best.cluster_id)
        w_norm = pred.window_raw_to_norm(w_raw)
        next_n = pred.predict_one_step_normalized(w_norm)
        next_raw = inverse_state(pred.scaler, next_n)
        path_n = pred.predict_recursive_normalized(w_norm, h)
        path_raw = inverse_state(pred.scaler, path_n)

        last_ts = ts_list[-1] if ts_list else clean[C.COL_TIMESTAMP]
        if not isinstance(last_ts, pd.Timestamp):
            last_ts = pd.Timestamp(last_ts)
        ts_future = future_timestamps(last_ts, h, resample_interval_seconds(self.cfg))

        return PredictionResult(
            mmsi=mmsi,
            cluster_id=best.cluster_id,
            match_distance=best.distance,
            next_state_raw=np.asarray(next_raw, dtype=np.float64).reshape(-1),
            timestamps_future=ts_future,
            path_raw=np.asarray(path_raw, dtype=np.float64),
        )

    def replay_stream(self, rows: Iterator[pd.Series], horizon: int | None = None) -> list[PredictionResult]:
        out: list[PredictionResult] = []
        for row in rows:
            r = self.on_record(row, horizon=horizon)
            if r is not None:
                out.append(r)
        return out


def load_registry(project_root: Path, cfg: dict[str, Any], store: ArtifactStore, region_id: str, partition: str) -> ModelRegistry:
    path = ModelRegistry.default_registry_path(store, region_id, partition)
    if not path.is_file():
        raise FileNotFoundError(f"missing registry: {path}")
    return ModelRegistry.load(path)
