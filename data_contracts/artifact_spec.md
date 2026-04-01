# Artifact layout（对齐 RSTPM_正式方案报告 §5.3 / §3.3）

Root: `paths.artifacts_root` from `configs/base.yaml` (default `artifacts/`), resolved relative to the project root unless absolute.

## Meta（原始归档清单与健康度）

```text
artifacts/meta/
  archive_manifest.json      # 各 ZIP 路径、size、mtime
  archive_health_report.csv   # 行数、首末时间戳、status（含 unreadable）
```

由 `scripts/00_archive_health_check.py` 写入；`scripts/01` 会跳过报告中标记为 `unreadable` 的 ZIP。

## 按日分区（区域切片 / 清洗 / 可选按日航次）

```text
artifacts/
  region_slices/{region_id}/{YYYY-MM-DD}/slice.parquet
  clean_points/{region_id}/{YYYY-MM-DD}/points.parquet   # 兼容读取 legacy: clean.parquet
  voyages/{region_id}/{YYYY-MM-DD}/voyages.parquet       # 仅在使用 --per_day_only 时
  resampled_trajectories/{region_id}/{YYYY-MM-DD}/resampled.parquet
```

## 跨日合并（默认航次 + 重采样出口）

```text
artifacts/resampled_trajectories/{region_id}/all_voyages.parquet
  all_voyages_manifest.json
```

由 `scripts/03_build_voyages.py` 在 `--date_start`/`--date_end` 且未加 `--per_day_only` 时写出。

## 聚类（区域级，默认）

```text
artifacts/clusters/{region_id}/assignments.parquet
  manifest.json
artifacts/feature_trajectories/{region_id}/library.parquet
  manifest.json
artifacts/cluster_eval/{region_id}/report.json
  od_scan.parquet            # 可选
```

`scripts/04_run_cddtw.py --mode merged` 写入上述路径；`--mode daily` 仍写入 `.../{YYYY-MM-DD}/` 子目录。

## 数据集 / 标定器 / 模型权重（静态分区名）

默认分区目录名来自 `configs/eval.yaml` → `eval.artifacts.static_partition`（如 `static`）：

```text
artifacts/scalers/{region_id}/{static}/cluster_{id}.json
artifacts/datasets/{region_id}/{static}/
  cluster_{id}_train.npz
  cluster_{id}_val.npz
  cluster_{id}_test.npz
  indexes.parquet
  manifest.json
artifacts/model_bundles/{region_id}/{static}/
  cluster_{id}_rstpm_best.pt
  cluster_{id}_gru_best.pt
  manifest.json
```

## 模型注册表（按区域）

```text
artifacts/model_registry/{region_id}/registry.json
```

训练脚本可另写 `registry_gru.json` 等同目录文件。

## 评估产物

```text
artifacts/eval_reports/{region_id}/{partition}/
  metrics.json
  manifest.json
```

## Naming rules

- `region_id`: slug from `configs/regions.yaml` keys.
- **Date folder**: ISO date for daily stages; **merged** clustering uses region-level files without date.
- Parquet / JSON / npz are written only under `artifacts/`; raw ZIP/CSV remain read-only.

## Properties

- Reproducible from upstream artifacts + configs.
- Never overwrites raw ZIP/CSV.
- Paths configurable; consumers resolve via `artifact_store` helpers and `io/artifact_layout.py`.
