# RSTPM 全链路工程技术报告

**版本说明**：本报告以仓库根目录 **[RSTPM_正式方案报告.md](../RSTPM_正式方案报告.md)** 为工程基准，并结合 `docs/RSTPM_IMMUTABLE_SPEC.md`、`data_contracts/` 契约及 `src/rstpm/` 当前实现整理。**不宣称复现论文中的实验数值或精度**；凡仓库未实现或未文档化的能力，文中单独标注。

---

## 1. 执行摘要

RSTPM（Real-Time Ship Trajectory Prediction Model，实时船舶轨迹预测模型）工程将论文《Construction of a Real-Time Ship Trajectory Prediction Model Based on Ship Automatic Identification System Data》中的方法链落实为**可分区、可分日、可复跑**的 Python 工程：历史 AIS 经预处理与 CDDTW（Constrained / layered clustering with DTW，本仓库实现为起终点粗聚类 + 改进 DTW 细分 + 特征轨迹 + 特征级合并）得到轨迹簇；**每个最终簇独立训练** LSTM 结构的 RSTPM（及 GRU 基线对照）；在线阶段在**实时缓冲区**上先做**簇匹配（top-k）**，再对匹配簇的 scaler 与 checkpoint 做**单步或递归滚动多步预测**；在多分叉场景保留**多候选分支**及基于历史先验与几何一致性的**评分决策**。

数据侧，实现方案与 README 所描述的数据现实是：**按日 ZIP 归档、单日 CSV 可达数百万行**，全量时间跨度与压缩体量在方案文档中记为约 **731 个日粒度 ZIP、压缩总量约 227 GB**（解压后约 1.1–1.6 TB 为常见工程估算，以实际磁盘为准）。因此工程必须采用**区域裁剪（region slice）**、**分块读取（chunked read）**与 **`usecols` 列子集**，避免将全量数据一次性载入内存。

**诚实边界**：本仓库对原始 ZIP/CSV **只读**；中间结果落在 `artifacts/` 下可追溯路径。增量重训练闭环在 **`retrain_pipeline` 中为显式骨架**（`NotImplementedError`），设计意图与当前代码状态在第 8 节区分说明。**SOG=102.3** 与 **按 MMSI 的 Draft 分米/米推断**已在 `preprocess/field_cleaning.py` 与 `configs/preprocess.yaml` 中实现；**Status** 仍主要作为数值列保留，停留段判定以 `stay_points` 几何/时长逻辑为主（见第 4.2 节）。

---

## 2. 项目背景与核心目标

### 2.1 论文方案与工程落地的映射关系

不可变规范 `docs/RSTPM_IMMUTABLE_SPEC.md` 将规范目标表述为：

> Historical AIS preprocessing → CDDTW clustering → per-cluster RSTPM training → online cluster matching → recursive real-time prediction → multifork candidate-branch reasoning.

与《RSTPM_正式方案报告》所强调的论文主链一致：**AIS 预处理 → CDDTW 聚类 → 按簇 RSTPM（LSTM）训练 → 在线实时预测**；其中预处理包含噪声过滤、停留段处理、航次（voyage）提取、插值重采样与归一化准备；聚类包含 Ball-Tree 优化的 DBSCAN、改进 DTW、特征轨迹提取与合并；**规范动态状态**为：

**S(t) = {LON, LAT, SOG, COG}**（经度 Longitude、纬度 Latitude、对地航速 Speed Over Ground、对地航向 Course Over Ground）。

工程上，该状态贯穿 `data_contracts/normalized_schema.md`、`domain/constants.py` 中的 `CANONICAL_STATE_COLUMNS`、数据集滑窗与 LSTM/GRU 的 `input_dim=4`。

### 2.2 十二条硬约束的工程意义分析

下列 12 条来自《RSTPM_正式方案报告》第一节，是后续实现的边界条件；此处归纳每条**工程意义**及**仓库中的落点**（文件或目录级）。

| 序号 | 约束要点 | 工程意义 | 仓库落点（示例） |
|------|----------|----------|------------------|
| 1 | 离线训练与在线推理**严格分离** | 避免训练逻辑污染在线路径，便于部署、扩缩容与审计 | `pipelines/offline_pipeline.py` vs `pipelines/online_pipeline.py`、`scripts/` 分阶段脚本 |
| 2 | 原始数据层**只读** | 保证可复现、可重建，避免破坏证据链 | `data_contracts/raw_schema.md`、`io/archive_reader.py` 只读 ZIP |
| 3 | **先区域裁剪**再主流程 | 在全量日频 AIS 上直接聚类/训练不可行；裁剪降维是可行性前提 | `configs/regions.yaml`、`io/region_extractor.py`、`scripts/01_build_region_slice.py` |
| 4 | 早期**字段标准化与不可用编码清洗** | 防止无效角度进入几何与模型，统一语义 | `io/raw_loader.py`、`preprocess/field_cleaning.py`、`domain/constants.py` |
| 5 | 预处理**顺序固定** | 与论文技术路线一致，避免因果颠倒（如先归一化再删停留会失真） | `preprocess/preprocess_pipeline.py` + 航次/重采样在 `scripts/03` |
| 6 | 聚类必须为 **CDDTW 分层结构** | 区分“同起终点不同路径”，避免单次 DBSCAN 过度简化 | `clustering/cddtw_pipeline.py` 及子模块 |
| 7 | **每簇一模型族**，非统一模型 | 不同运动模式混合会损害可解释性与精度 | `training/trainer.py`、`model_registry.py`、按簇 `scaler`/`checkpoint` |
| 8 | 在线必须先**判簇**再调模型 | 保证使用与离线一致的簇内分布（scaler） | `inference/cluster_matcher.py` |
| 9 | 多分叉须**多候选并行**，不得单路径糊弄 | 与论文多分叉实验设定一致 | `routing/branch_*`、`features/history_priors.py` |
| 10 | 支持**重聚类、重训、在线版本切换**闭环 | 持续 AIS 流入后的系统演进能力 | 设计见 `artifacts/model_registry/{region_id}/registry.json`；**实现见第 8 节诚实说明** |
| 11 | 关键参数**配置化** | 可调参、可复现实验、禁止魔法数散落 | `configs/*.yaml` |
| 12 | 中间产物**可追溯、可重建、可版本化** | 多轮 AI/多人协作下的工程可维护性 | `data_contracts/artifact_spec.md`、`io/artifact_store.py`、各阶段 `manifest.json` |

`docs/PROJECT_NON_NEGOTIABLES.md` 从项目身份与方法学角度重申了其中多条（如禁止默认全局单模型、禁止用 plain DBSCAN 替代 CDDTW 全流程），与上表互补。

---

## 3. 整体架构设计

### 3.1 双阶段架构：边界、数据流、输入输出

**离线阶段（学习）** 输入：只读日 ZIP（内嵌 CSV）。输出：按 `region_id` 与日期分区（partition）落盘的 Parquet/JSON/Npz 等，直至 `model_bundles` 与 `eval_reports`。

**在线阶段（推理）** 输入：实时或回放 AIS 记录流（规范化列名后与离线一致）。输出：单步/多步预测轨迹；若启用多分叉，输出候选分支及评分。

```mermaid
flowchart LR
  subgraph offline [OfflineTrain]
    RawZIP[RawDailyZIP]
    RS[region_slices]
    CP[clean_points]
    VY[voyages]
    RT[resampled_trajectories]
    CL[clusters_feature_lib]
    DS[datasets_scalers]
    MB[model_bundles]
    RawZIP --> RS
    RS --> CP
    CP --> VY
    VY --> RT
    RT --> CL
    CL --> DS
    DS --> MB
  end
  subgraph online [OnlineInfer]
    AIS[AISStream]
    BUF[online_buffer]
    MAT[cluster_matcher_topk]
    PR[predictor_rolling]
    BR[branch_scoring]
    AIS --> BUF
    BUF --> MAT
    MAT --> PR
    PR --> BR
  end
  MB -.->|load_registry_scaler_ckpt| MAT
  MB -.->|load| PR
```

**阶段边界要点**：

- **原始层**：只读；所有写入限制在 `paths.artifacts_root`（默认 `artifacts/`，见 `configs/base.yaml`）。
- **归一化与簇专属变换**：训练用 `scalers/cluster_{id}.json`；在线判簇时在 `ClusterMatcher` 内对各候选簇将窗口与特征轨迹变换到**同一簇的归一化空间**再算 DTW，与离线假设一致。

### 3.2 目录结构设计哲学

与《RSTPM_正式方案报告》及 `.cursorrules` 一致，职责分层如下：

| 路径 | 职责 |
|------|------|
| `configs/` | 唯一权威的可调参数；含 `pipeline/` 下离线/在线编排占位 YAML |
| `data_contracts/` | 字段与产物形状说明；非可执行逻辑 |
| `src/rstpm/domain/` | 枚举、常量、schema 型结构 |
| `src/rstpm/io/` | 读写、ZIP/CSV、区域切片、artifact 落盘 |
| `src/rstpm/preprocess/` | 字段清洗、质量过滤、停留剔除 |
| `src/rstpm/trajectory/` | 航次切分、重采样、几何与校验 |
| `src/rstpm/clustering/` | CDDTW 全链 |
| `src/rstpm/features/` | 弯曲系数、历史先验、航道图等 |
| `src/rstpm/datasets/` | 滑窗、划分、scaler |
| `src/rstpm/models/` | 网络结构定义 |
| `src/rstpm/training/` | 训练循环、回调、超参建议 |
| `src/rstpm/inference/` | 缓冲区、匹配、滚动预测 |
| `src/rstpm/routing/` | 多分叉候选与评分 |
| `src/rstpm/evaluation/` | 指标与对照 |
| `src/rstpm/pipelines/` | 阶段编排 |
| `scripts/` | CLI 入口 |
| `tests/` | 单元与契约测试 |
| `artifacts/` | 运行产物（默认不提交大文件） |

该划分的目的在于：**防止“万能 pipeline 文件”吞没业务逻辑**，并保证论文方法链可在代码审查中逐层对齐。

---

## 4. 数据工程层

### 4.1 数据规模与存储约束

实现方案文档指出：数据为 **2023-01-01 至 2024-12-31 的按日 ZIP**，共约 **731** 个文件，**压缩总量约 227 GB**，单日行数可达数百万。在此规模下：

- **分块读取**：`configs/dataset.yaml` 中 `read.chunk_rows`（默认 `200_000`）传入 `archive_reader.read_zip_csv_chunks` 的 `chunksize`。
- **usecols 限制**：`raw_loader.raw_csv_usecols_from_config` 根据 `raw_column_map` 与 `raw_column_aliases` 生成 `pandas.read_csv(..., usecols=...)` 的列名集合，减少 IO 与内存。
- **按日迭代**：`scripts/01_build_region_slice.py` 等支持 `--date_start` / `--date_end`，符合“不要假设全量可一次读入内存”的规范（`.cursorrules` 第 3 节）。

### 4.2 数据质量与特殊编码

**已在契约与代码中明确处理的内容**（`data_contracts/normalized_schema.md`、`preprocess/field_cleaning.py`）：

- **Heading = 511**：AIS 表示真航向不可用；置为 NaN，并设 `HEADING_valid=False`。
- **COG = 360.0**：视为无效对地航向（与 0° 区分）；置为 NaN，并设 `COG_valid=False`。
- **SOG = 102.3 kn**（MarineCadastre 不可用航速编码）：置为 NaN，并设 `SOG_valid=False`（见 `invalid_ais_codes.sog`）。
- **Draft**：在字段清洗阶段按 MMSI 统计，若高于阈值的样本比例超过配置，则将该 MMSI 的吃水统一除以 10（分米→米），见 `draft_normalization`。

**点级质量过滤**（`preprocess/quality_filters.py` + `configs/preprocess.yaml`）包括：经纬范围、SOG/COG 范围、重复点剔除、时间倒退行剔除、基于最大合理对地速度的跳点过滤等。可选 **船型过滤**（MarineCadastre VesselType 货船 70–79、油轮 80–89）由 `vessel_filters.enabled` 控制。

**仍主要依赖几何/时长而非单独 Status 规则链的内容**：

- **Status 港口语义**：`STATUS` 列被保留并数值化；停留段识别仍以 `stay_points` 为主（与正式方案中 Status 为辅助描述一致时可接受）。

### 4.3 区域裁剪的降维效益

`configs/regions.yaml` 定义 **`la_lb_port`**（与正式方案 §4.3 对齐的默认研究区）、`la_lb_port_bbox` 与更紧的 `la_lb_main_routes`。`region_extractor` 在读取阶段过滤 bbox 内点并附着 `region_id`。

**效益**：在固定算力与存储预算下，裁剪直接降低后续 parquet 体量、聚类 pairwise 计算规模与训练样本构造时间，使“先研究区、后方法链”成为**可执行**工程而非纸面流程（对应 12 条约束第 3 条）。

### 4.4 原始归档与分阶段产物的“健康度”与可追溯性

- **`scripts/00_archive_health_check.py`**：遍历原始 ZIP，写入 `artifacts/meta/archive_manifest.json` 与 `archive_health_report.csv`（实现见 `io/archive_health.py`）。
- **`scripts/01_build_region_slice.py`**：若健康报告中将某 ZIP 标为 `unreadable`，`run_region_slice_day` 将跳过该日并写出空切片与说明性 `manifest.json`。
- **读取时失败可观测**：未跑 00 脚本时，`zipfile` / `read_csv` 异常仍由调用链抛出。
- **阶段 manifest**：各分区 `manifest.json` 见 `data_contracts/artifact_spec.md`。

### 4.5 预处理严格顺序（与代码对齐）

不可变规范中的顺序为：异常/噪声过滤 → 停留/锚泊段删除 → 航次提取 → 插值与重采样 → 归一化准备。

**点级管道**（`preprocess/preprocess_pipeline.py`）实际顺序为：

1. **字段清洗**：时间戳 UTC naive、`Heading`/`COG`/`SOG` 不可用编码、Draft 单位推断、核心列转数值。
2. **可选船型过滤**。
3. **质量过滤**：范围、重复、时间单调、跳点。
4. **停留段删除**：`stay_points.run_stay_removal`（速度阈值、最短持续时间、最大半径，见 `configs/preprocess.yaml`）。

随后由 **`scripts/03_build_voyages.py`** 与 `trajectory` 模块完成 **航次切分**与 **固定间隔重采样**：默认在提供 `--date_start`/`--date_end` 时**合并全日 `clean_points` 后**构建航次，并写出 `resampled_trajectories/{region_id}/all_voyages.parquet`（`--per_day_only` 可恢复按日产物）。**滑窗数据集**阶段再按簇拟合 `StandardScaler` 并导出 npz。

---

## 5. 聚类层

### 5.1 CDDTW 分层结构逐层拆解

实现集中在 `clustering/cddtw_pipeline.py` 的 `run_cddtw_from_resampled_df`，逻辑与不可变规范第四节一致：

1. **阶段 A — 起终点粗聚类（OD DBSCAN）**  
   - `build_od_feature_table`：每航次一行，取按时间排序的首末点 `(start_lon, start_lat, end_lon, end_lat)`。  
   - `cluster_od_points`：`sklearn.cluster.DBSCAN` 在四维特征上聚类；欧氏度量下 `algorithm='ball_tree'`，`leaf_size` 来自配置（Ball-Tree 优化近邻）。  
   - 可选 `scan_dbscan_parameter_grid`：对 `eps`×`min_samples` 网格扫描簇数与噪声点数，结果可写入 `cluster_eval/.../od_scan.parquet`（配置中列表非空时）。

2. **阶段 B — 簇内改进 DTW 细分**  
   - 每个粗簇内取轨迹的采样数组（长度上限 `dtw.max_points_per_trajectory`），若航迹数超过 `max_trajectories_per_coarse_cluster` 则随机子采样并记 warning。  
   - `refine_cluster_by_dtw`：计算**改进 DTW** 的全对全距离矩阵，用距离分位数得到阈值，再**基于阈值图做连通分量**得到细簇标签（`cluster_refinement.py`）。  
   - `configs/clustering.yaml` 的 `refinement` 段仅包含距离分位数/阈值字段，与上述实现一致。

3. **阶段 C — 特征轨迹提取**  
   - 对每个 `(coarse, fine)` 组，`select_feature_trajectory` 在簇内选**全对全改进 DTW 距离和最小**的轨迹作为代表（medoid 型），并记录 `representative_voyage_id` 等元数据。

4. **阶段 D — 特征轨迹级合并**  
   - `merge_similar_feature_clusters`：对特征轨迹两两计算改进 DTW；若配置 `merge_reverse_direction: true`，与**反向序列**的距离取较小者，缓解起终点对调导致的同类航线分裂。  
   - 再按分位数或固定阈值做并查集合并，得到最终 `cluster_id`。

### 5.2 Ball-Tree 与 DBSCAN 参数策略

当前默认（`configs/clustering.yaml`）：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `od_dbscan.eps` | `0.001` | 起终点四维欧氏邻域半径（度量级，需结合研究区尺度调参） |
| `od_dbscan.min_samples` | `5` | MinPts |
| `od_dbscan.ball_tree_leaf_size` | `40` | Ball-Tree 叶大小 |
| `od_dbscan.metric` | `euclidean` | 距离度量 |
| `scan_eps_candidates` / `scan_min_samples_candidates` | `[]` | 默认关闭网格扫描；需要时填入列表以生成诊断表 |

改进 DTW 权重（经纬度相对 SOG/COG 的量纲平衡）：

- `lon`/`lat`: `1.0`  
- `sog`/`cog`: `0.01`

### 5.3 聚类产物格式

见 `data_contracts/artifact_spec.md`：

- **默认（合并管线）**：`artifacts/clusters/{region_id}/assignments.parquet` 与同级 `manifest.json`；`scripts/04_run_cddtw.py --mode merged` 仅在 `eval.clustering.train_year_only` 对应日历年内的轨迹上建簇。  
- **按日遗留布局**：`artifacts/clusters/{region_id}/{YYYY-MM-DD}/...` 仍支持（`--mode daily`）。  
- `feature_trajectories`、`cluster_eval` 与上同理（区域根目录或日期子目录）。

---

## 6. 模型层

### 6.1 按簇独立建模的设计理由

论文设定与 `PROJECT_NON_NEGOTIABLES` 均强调：不同轨迹簇运动模式不同，**混合训练会损害精度与可解释性**。工程实现上：

- 每个 `cluster_id` 拥有独立的 `StandardScaler`（`datasets/scalers.py` → `artifacts/scalers/cluster_{id}.json`）。  
- 每个簇独立导出训练数组（`datasets` 阶段 npz）。  
- `model_registry.RegistryEntry` 记录 `weights_path`、`scaler_path`、`window_length`、`hidden_size` 等；**注册表文件**路径为 `artifacts/model_registry/{region_id}/registry.json`（权重仍位于 `model_bundles/{region_id}/{partition}/`）。

### 6.2 LSTM 架构与 GRU 基线对照

- **RSTPM（规范结构）**：`Input → LSTM → Dropout → Dense → Output`，输出下一时刻四维状态。实现见 `models/rstpm_lstm.py`。  
- **GRU 基线**：同维度输入输出，用于对照评估。实现见 `models/gru_baseline.py`。  
- 训练入口：`scripts/06_train_rstpm.py`、`scripts/07_train_gru.py`；设备、轮数、早停等见 `configs/training.yaml`。

### 6.3 弯曲系数（sinuosity）与超参先验

弯曲系数定义为 **C = L / L'**（`features/sinuosity.py`）：`L` 为航迹弧长，`L'` 为首末直线距离。`configs/model.yaml` 中 `sinuosity_priors` 给出低/高阈值及对应的 `window_length`、`hidden_size` 边界；中间区间线性插值。`training/param_initializer.py` 的 `suggest_training_hyperparams` 在无弯曲系数时回退到 `default_window_length` / `default_hidden_size`，**batch_size** 默认取 `training.batch_size` 或规范先验 **128**。

### 6.4 训练 / 验证 / 测试划分原则

`datasets/window_builder.py` 中 **`split_voyage_ids_by_eval_config`**：当 `configs/eval.yaml` 中 `eval.train_test_split_strategy: annual` 时，按航次**首个点时间**所在年月将航次划入 **2023 训练**、**2024-01～09 验证**、**2024-10～12 测试**（与《正式方案》§20.1 一致）。若策略为 `random_fractions`，则回退为按比例随机划分航次（仍保证**不跨 voyage 边界**构造滑窗）。静态分区名由 `eval.artifacts.static_partition` 控制（默认 `static`），用于 `datasets/`、`scalers/`、`model_bundles/` 子目录。

---

## 7. 在线推理层

### 7.1 实时缓冲区设计

`inference/online_buffer.py` 按 MMSI 维护时间有序点列；提取窗口时取最近 `window_length` 个四维状态 **(LON, LAT, SOG, COG)**，与训练张量形状一致。

### 7.2 判簇机制（top-k）

`inference/cluster_matcher.py` 中 `ClusterMatcher.match(window_raw, top_k)`：

- 从 `feature_trajectories/.../library.parquet`（支持区域根目录或日期分区）与 **`all_voyages.parquet` 或当日 resampled** 重建各簇特征轨迹；  
- 对每个候选簇，用**该簇 scaler** 将**当前窗口**与**特征轨迹**归一化；若特征轨迹长度与窗口不等，用线性索引重采样对齐；  
- 计算**改进 DTW** 距离，按升序取前 **top_k** 个簇。  

默认 `top_k` 由 `configs/inference.yaml` 的 `online.top_k_clusters`（默认 3）控制。

### 7.3 多步滚动预测流程

`inference/predictor.py` 中 `RollingPredictor.predict_recursive_normalized`：每一步用当前 `(T,4)` 窗口调用模型得到下一状态，再将窗口**向左滚动**（丢弃最旧点、append 预测），重复 `horizon` 次。这是**递归滚动预测**，符合不可变规范对多步形式的约束，而非直接多步解码头。

默认预测步数由 `configs/inference.yaml` 的 `online.default_horizon` 等配置。

### 7.4 多分叉候选分支与路径决策

`routing/branch_candidates.py` 生成候选分支；`branch_prediction.py` 组织并行预测；`branch_scoring.py` 将 **历史先验**（`features/history_priors.py`）与 **到航道中心折线的平均距离**（Haversine）按权重 `w_prior`、`w_geom` 合成得分（见 `configs/inference.yaml` 的 `multifork`）。可选 `channel_graph_path` 由 `scripts/09_build_channel_graph.py` 生成。测试见 `tests/test_online_multifork.py` 等。

---

## 8. 工程规范

### 8.1 配置文件体系

| 文件 | 主要职责 |
|------|----------|
| `base.yaml` | 工程名、日志级别、`artifacts_root`、`outputs_logs` |
| `dataset.yaml` | 原始根路径、ZIP glob、列映射、分块行数、日期范围 |
| `regions.yaml` | 研究区 bbox、`default_region_id` |
| `preprocess.yaml` | 质量阈值、停留、航次间隔、重采样间隔、船型过滤 |
| `clustering.yaml` | OD DBSCAN、DTW、细分、合并、数据集划分与滑窗 |
| `model.yaml` | RSTPM/GRU 结构默认值、弯曲系数先验、默认窗口/隐层 |
| `training.yaml` | batch、学习率、epoch、早停、设备、可选网格搜索列表 |
| `inference.yaml` | top_k、horizon、多分叉权重、航道图路径 |
| `eval.yaml` | 年度划分、评估指标元数据、`static_partition`、CDDTW 训练年 |
| `pipeline/offline_full.yaml`、`pipeline/online_service.yaml` | 全链路/在线编排占位参数 |

配置合并与加载逻辑见 `utils/io_utils.load_merged_config`（测试见 `tests/test_config_loading.py`）。

### 8.2 数据契约层

- `raw_schema.md`：原始 ZIP/CSV 字段与只读约束。  
- `normalized_schema.md`：规范状态与无效 AIS 码。  
- `artifact_spec.md`：Round 1–3 目录树与命名规则。  
- `online_payload.md`：在线 JSON 载荷的预留说明（实现演进时可收紧）。

领域结构体见 `domain/schemas.py`，与契约文档相互印证。

### 8.3 中间产物可追溯机制

- 路径模式：按日分区 `artifacts/{stage}/{region_id}/{YYYY-MM-DD}/...`；合并管线另含 `resampled_trajectories/{region_id}/all_voyages.parquet` 与 `clusters/{region_id}/assignments.parquet` 等区域根文件（见 `artifact_spec.md`）。  
- 各阶段 `manifest.json` 记录元数据。  
- **终端审计**：重要命令应通过 `tools/run_logged.sh` 执行，日志写入 `outputs/logs/full_terminal_YYYYMMDD_HHMMSS.log`（`README.md`、`.cursorrules`）。

### 8.4 离线重训练与在线热更新：设计意图与当前实现状态

**设计意图**（与 12 条约束第 10 条及 artifact 布局一致）：新数据累积后，可重新跑区域切片→预处理→CDDTW→数据集→训练，生成新分区或新 `registry.json` 版本；在线服务侧通过切换加载的 `registry.json` 与 checkpoint 路径实现**模型包版本切换**。

**当前代码状态（诚实说明）**：

- `pipelines/retrain_pipeline.py` 仅提供 `plan_incremental_retrain` 与 **`run_incremental_retrain` 占位**，后者 **显式 `NotImplementedError`**，注释要求先定义数据筛选、重聚类范围与微调/冷启动策略。  
- `scripts/12_incremental_retrain.py` 默认只打印 plan；`--execute` 会触发上述未实现错误。

因此：闭环的**数据与产物契约已预留**，**增量策略与自动化重训尚未落地**，不应在对外材料中表述为“已具备完整增量重训流水线”。

---

## 附录：关键源码锚点（便于审查）

| 主题 | 路径 |
|------|------|
| 预处理顺序 | `src/rstpm/preprocess/preprocess_pipeline.py` |
| Heading/COG 不可用编码 | `src/rstpm/preprocess/field_cleaning.py` |
| ZIP 分块读 | `src/rstpm/io/archive_reader.py` |
| 归档健康扫描 | `src/rstpm/io/archive_health.py`、`scripts/00_archive_health_check.py` |
| usecols 生成 | `src/rstpm/io/raw_loader.py` |
| CDDTW 总控 | `src/rstpm/clustering/cddtw_pipeline.py` |
| OD DBSCAN | `src/rstpm/clustering/dbscan_od.py` |
| 改进 DTW | `src/rstpm/clustering/dtw_improved.py` |
| 在线判簇 | `src/rstpm/inference/cluster_matcher.py` |
| 滚动预测 | `src/rstpm/inference/predictor.py` |
| 模型注册表 | `src/rstpm/models/model_registry.py` |
| 增量重训占位 | `src/rstpm/pipelines/retrain_pipeline.py` |

---

*文档结束。*
