"""Persist cluster_id -> model weights, scaler, feature refs, config snapshot."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from rstpm.domain.enums import ArtifactKind
from rstpm.io.artifact_store import ArtifactStore


@dataclass
class RegistryEntry:
    """One trained bundle for a trajectory cluster."""

    cluster_id: int
    model_type: str
    weights_path: str
    scaler_path: str
    window_length: int
    hidden_size: int
    input_dim: int = 4
    feature_library_row: dict[str, Any] | None = None
    training_config_snapshot: dict[str, Any] = field(default_factory=dict)
    version: str = "1"
    best_val_loss: float | None = None

    def to_json_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_json_dict(cls, d: Mapping[str, Any]) -> RegistryEntry:
        fl = d.get("feature_library_row")
        return cls(
            cluster_id=int(d["cluster_id"]),
            model_type=str(d["model_type"]),
            weights_path=str(d["weights_path"]),
            scaler_path=str(d["scaler_path"]),
            window_length=int(d["window_length"]),
            hidden_size=int(d["hidden_size"]),
            input_dim=int(d.get("input_dim", 4)),
            feature_library_row=dict(fl) if isinstance(fl, dict) else None,
            training_config_snapshot=dict(d.get("training_config_snapshot") or {}),
            version=str(d.get("version", "1")),
            best_val_loss=float(d["best_val_loss"]) if d.get("best_val_loss") is not None else None,
        )


class ModelRegistry:
    """Load/save ``registry.json`` under a model_bundles partition."""

    def __init__(self, entries: dict[int, RegistryEntry]) -> None:
        self.entries = dict(entries)

    @classmethod
    def load(cls, path: Path) -> ModelRegistry:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        ent: dict[int, RegistryEntry] = {}
        for k, v in (raw.get("entries") or {}).items():
            e = RegistryEntry.from_json_dict(v)
            ent[e.cluster_id] = e
        return cls(ent)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1",
            "entries": {str(k): v.to_json_dict() for k, v in sorted(self.entries.items())},
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def get(self, cluster_id: int) -> RegistryEntry | None:
        return self.entries.get(int(cluster_id))

    def upsert(self, entry: RegistryEntry) -> None:
        if not str(entry.weights_path).strip() or not str(entry.scaler_path).strip():
            raise ValueError("RegistryEntry requires non-empty weights_path and scaler_path")
        self.entries[int(entry.cluster_id)] = entry

    @staticmethod
    def default_registry_path(
        store: ArtifactStore,
        region_id: str,
        day_partition: str,
        filename: str = "registry.json",
    ) -> Path:
        # 正式方案 §5.3: artifacts/model_registry/{region_id}/registry.json
        # day_partition kept for API compatibility; registry is region-scoped.
        _ = day_partition
        return store.artifacts_root / ArtifactKind.MODEL_REGISTRY.value / region_id / filename


def resolve_artifact_path(project_root: Path, rel: str) -> Path:
    """Resolve registry path: absolute, or relative to project root."""
    p = Path(rel)
    if p.is_absolute():
        return p
    return (project_root / p).resolve()
