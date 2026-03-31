# RSTPM — AIS 船舶轨迹预测（论文忠实实现）

本仓库实现论文《Construction of a Real-Time Ship Trajectory Prediction Model Based on Ship Automatic Identification System Data》方法链的工程化版本。规范见根目录 `.cursorrules` 与 `docs/` 文档。

## 环境（推荐使用 `.venv`）

```bash
cd /path/to/this/repo
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

`pyproject.toml` 已声明 `torch` 等核心依赖；使用 `pip install -e .` 时也会安装训练/推理所需包。开发工具（pytest、ruff、black）在 `requirements.txt` 与 `[project.optional-dependencies].dev` 中；若只装 editable 包且需跑测试，可执行 `pip install -e ".[dev]"` 并单独安装 `pytest` 等。

可选：复制 `.env.example` 为 `.env` 并设置 `AIS_DATA_ROOT`（与 `configs/dataset.yaml` 一致即可）。

## 全量终端日志（重要）

所有重要命令应通过 `tools/run_logged.sh` 执行，日志写入 `outputs/logs/full_terminal_YYYYMMDD_HHMMSS.log`：

```bash
tools/run_logged.sh "/path/to/this/repo" 'pytest -q'
tools/run_logged.sh "/path/to/this/repo" 'python -u scripts/01_build_region_slice.py --help'
```

脚本会自动创建 `outputs/logs/`、进入项目目录，并在存在时激活 `.venv/bin/activate`。macOS 与 Linux 使用各自的 `script` 行为。

在无伪终端环境（如部分 CI）下若 `script` 报错，可强制使用 `tee` 记录：

```bash
RSTPM_FORCE_TEE=1 tools/run_logged.sh "/path/to/this/repo" 'PYTHONPATH=src python3 -m pytest -q'
```

## Round 1 脚本（离线链路）

1. **区域切片**（原始 ZIP → `region_slices`）  
   默认研究区见 `configs/regions.yaml`（如 `la_lb_port_bbox`）。示例：  
   `python -u scripts/01_build_region_slice.py --config configs --region_id la_lb_port_bbox --date 2023-01-01`

2. **清洗与去停留**（`region_slices` → `clean_points`）  
   `python -u scripts/02_run_preprocess.py --config configs --region_id <id> --date 2023-01-01`

3. **航次与重采样**（`clean_points` → `voyages` + `resampled_trajectories`）  
   `python -u scripts/03_build_voyages.py --config configs --region_id <id> --date 2023-01-01`

日期范围可用 `--date_start` / `--date_end`（含端点，按日迭代）。配置目录默认 `configs`（加载 `base.yaml`、`dataset.yaml`、`regions.yaml`、`preprocess.yaml` 等）。

## Round 2 脚本（CDDTW 与数据集）

前提：对应 `region_id` 与日期分区下已存在 `resampled_trajectories/.../resampled.parquet`。

4. **CDDTW**（`resampled` → `clusters`、`feature_trajectories`、`cluster_eval`）  
   `PYTHONPATH=src python -u scripts/04_run_cddtw.py --config configs --region_id <id> --date 2023-01-01`

5. **按簇样本**（`clusters` + `resampled` → `scalers`、`datasets`）  
   `PYTHONPATH=src python -u scripts/05_build_datasets.py --config configs --region_id <id> --date 2023-01-01`

主要参数见 `configs/clustering.yaml`（OD DBSCAN、DTW、细分/合并、窗口与划分比例）。也可用 `rstpm.pipelines.offline_pipeline.run_cddtw_day` / `run_build_datasets_day` 从代码调用。

## 规范与契约

- 数据契约：`data_contracts/`
- 预处理顺序：噪声过滤 → 停留段删除 → 航次提取 → 重采样 →（后续轮次归一化）
- 规范状态：`S(t) = {LON, LAT, SOG, COG}`；Heading=511、COG=360.0 视为无效方向值

## 测试

```bash
tools/run_logged.sh "/path/to/repo" 'pytest -q'
```
