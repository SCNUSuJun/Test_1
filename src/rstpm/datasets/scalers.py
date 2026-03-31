"""Per-cluster StandardScaler persistence (fit on train voyages only)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.preprocessing import StandardScaler

from rstpm.domain import constants as C


@dataclass
class ClusterScaler:
    """Wraps ``StandardScaler`` with JSON round-trip."""

    cluster_id: int
    scaler: StandardScaler
    feature_names: list[str] = field(
        default_factory=lambda: list(C.CANONICAL_STATE_COLUMNS)
    )

    def fit(self, X: npt.NDArray[np.floating[Any]]) -> ClusterScaler:
        """Fit on 2-D array (n_samples, n_features)."""
        self.scaler.fit(X)
        return self

    def transform(self, X: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.floating[Any]]:
        return self.scaler.transform(X).astype(np.float64, copy=False)

    def inverse_transform(self, X: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.floating[Any]]:
        return self.scaler.inverse_transform(X).astype(np.float64, copy=False)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "feature_names": self.feature_names,
            "mean_": self.scaler.mean_.tolist(),
            "scale_": self.scaler.scale_.tolist(),
            "n_features_in_": int(self.scaler.n_features_in_),
        }

    @classmethod
    def from_json_dict(cls, d: dict[str, Any]) -> ClusterScaler:
        sc = StandardScaler()
        sc.mean_ = np.array(d["mean_"], dtype=np.float64)
        sc.scale_ = np.array(d["scale_"], dtype=np.float64)
        sc.n_features_in_ = int(d["n_features_in_"])
        sc.var_ = sc.scale_ ** 2
        sc.n_samples_seen_ = np.array([0], dtype=np.int64)
        return cls(cluster_id=int(d["cluster_id"]), scaler=sc, feature_names=list(d["feature_names"]))

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_json_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: Path) -> ClusterScaler:
        with path.open("r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_json_dict(d)


def fit_scalers_per_cluster(
    train_arrays_by_cluster: dict[int, npt.NDArray[np.floating[Any]]],
) -> dict[int, ClusterScaler]:
    """Fit one scaler per cluster from concatenated train features."""
    out: dict[int, ClusterScaler] = {}
    for cid, arr in train_arrays_by_cluster.items():
        cs = ClusterScaler(cluster_id=cid, scaler=StandardScaler())
        if len(arr) == 0:
            continue
        cs.fit(arr)
        out[cid] = cs
    return out
