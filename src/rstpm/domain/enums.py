"""Enumerations for artifacts and pipeline stages."""

from enum import Enum


class ArtifactKind(str, Enum):
    """Kinds of persisted offline artifacts."""

    REGION_SLICES = "region_slices"
    CLEAN_POINTS = "clean_points"
    VOYAGES = "voyages"
    RESAMPLED_TRAJECTORIES = "resampled_trajectories"
    # Round 2
    CLUSTERS = "clusters"
    FEATURE_TRAJECTORIES = "feature_trajectories"
    SCALERS = "scalers"
    DATASETS = "datasets"
    CLUSTER_EVAL = "cluster_eval"
    # Round 3: per-cluster checkpoints + registry + evaluation artifacts
    MODEL_BUNDLES = "model_bundles"
    EVAL_REPORTS = "eval_reports"
    # Central registry index (正式方案 §5.3; per-region file)
    MODEL_REGISTRY = "model_registry"
