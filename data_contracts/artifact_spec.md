# Artifact layout (Round 1 + Round 2)

Root: `paths.artifacts_root` from `configs/base.yaml` (default `artifacts/`), resolved relative to the project root unless absolute.

## Round 1 tree

```text
artifacts/
  region_slices/{region_id}/{YYYY-MM-DD}/slice.parquet
  clean_points/{region_id}/{YYYY-MM-DD}/clean.parquet
  voyages/{region_id}/{YYYY-MM-DD}/voyages.parquet
  resampled_trajectories/{region_id}/{YYYY-MM-DD}/resampled.parquet
```

## Round 2 tree

```text
artifacts/
  clusters/{region_id}/{YYYY-MM-DD}/
    assignments.parquet       # voyage_id, MMSI, coarse_cluster_id, fine_cluster_id, cluster_id (final)
    manifest.json
  feature_trajectories/{region_id}/{YYYY-MM-DD}/
    library.parquet           # cluster_id, voyage_id (feature source), n_points, ...
    manifest.json
  scalers/{region_id}/{YYYY-MM-DD}/
    cluster_{id}.json         # mean_, scale_, feature_names (StandardScaler JSON)
    manifest.json
  datasets/{region_id}/{YYYY-MM-DD}/
    X_train_cluster_{id}.npz  # optional per-split bundles
    y_train_cluster_{id}.npz
    ... / or windows.parquet + arrays referenced by indexes
    manifest.json
  cluster_eval/{region_id}/{YYYY-MM-DD}/
    report.json               # intra-cluster metrics, parameters used
```

## Round 3 tree

```text
artifacts/
  model_bundles/{region_id}/{YYYY-MM-DD}/
    cluster_{id}_rstpm_best.pt   # or cluster_{id}_gru_best.pt
    cluster_{id}_rstpm_last.pt
    registry.json                # cluster_id -> paths, arch, window_length, version
    manifest.json
  eval_reports/{region_id}/{YYYY-MM-DD}/
    metrics.json                 # RSTPM vs GRU, trajectory / SOG / COG errors
    manifest.json
```

Datasets partition uses `cluster_{cluster_id}_{split}.npz` with arrays `X` (n, window_length, 4), `y` (n, 4).

## Naming rules

- `region_id`: slug from `configs/regions.yaml` keys.
- Date folder: ISO date partition matching the resampled input day (or run key).
- Parquet / JSON / npz are written only under `artifacts/`; raw ZIP/CSV remain read-only.

## Properties

- Reproducible from upstream artifacts + configs.
- Never overwrites raw ZIP/CSV.
- Paths configurable; consumers resolve via `artifact_store` helpers.
