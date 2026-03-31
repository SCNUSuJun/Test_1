# 第一轮实现

------

## 一、先定总原则：这个项目必须遵守的 12 条硬约束

这 12 条不是建议，而是后续 AI 实现时必须服从的边界条件。

1. 这个项目必须是“双阶段架构”，即离线训练阶段和在线推理阶段严格分离，不能一上来就把实时服务和训练逻辑混在一起。
2. 原始数据层必须保持只读，不允许后续模块直接修改原始 ZIP 或原始 CSV。
3. 必须先做“区域裁剪/研究区提取”，再做论文主流程。因为论文研究的是武汉非分叉河段和浙江多分叉河段，而你的数据集是按天全量 AIS 数据组织的，不先裁区域，后面的预处理、聚类和训练都不现实。
4. 必须先做“统一字段标准化”和“不可用编码清洗”，特别是 Heading=511、COG=360、空值、异常值，必须在 very early stage 就转成统一语义。
5. 预处理顺序不能乱。必须是：
   异常过滤 → 停泊/停留段识别删除 → 航次切分 → 插值与重采样 → 归一化准备。
   这个顺序是论文技术路线的一部分。
6. 聚类不能直接“只做一次 DBSCAN”完事，必须保留 CDDTW 的分层结构：
   起终点粗聚类 → 簇内改进 DTW 细分 → 特征轨迹提取 → 特征轨迹级别再合并。
7. 模型不是一个统一模型，而是“每个轨迹簇一个模型族”。这是论文成立的关键。
8. 在线预测时不能直接用任意模型，必须先做“所属簇匹配/判簇”，再调用对应模型。
9. 多分叉河段必须支持“多候选分支并行预测”，不能只输出一条路径。论文在多分叉实验里明确就是这么做的。
10. 整个项目必须支持“离线重聚类 + 重训练 + 在线模型热更新/版本切换”的闭环，而不是只做一次性实验代码。论文明确提到持续接收更新船位并用于持续优化模型。
11. 所有关键参数都必须通过配置文件管理，不能把阈值和路径硬编码散落在各个脚本里。
12. 所有中间产物必须可追溯、可重建、可版本化。后续你让 AI 继续开发时，必须能明确知道“这一步输入是什么、输出是什么、文件在哪、格式是什么”。

------

## 二、项目最终应该长成什么样

你这个项目最后不应该是一堆脚本，而应该是一个“可训练、可评估、可在线推理、可扩展”的标准 Python 工程。

推荐总目录如下。

项目根目录

1. README.md
2. pyproject.toml
3. requirements.txt 或 environment.yml
4. configs/
5. data_contracts/
6. src/
7. scripts/
8. artifacts/
9. tests/
10. docs/
11. notebooks/
12. logs/

我下面逐层拆。

------

## 三、最推荐的目录骨架

### 1. configs/

这个目录只放配置，不放逻辑。

建议包含这些文件：

1. configs/base.yaml
   全局默认配置。包括随机种子、日志等级、默认路径、并行度、缓存开关、默认时间格式等。
2. configs/dataset.yaml
   数据集根目录、按日 ZIP 读取方式、CSV 编码、字段映射、日期范围、是否保留静态字段、是否启用分块读取。
3. configs/regions.yaml
   研究区配置。至少支持多个 region，每个 region 包含：
   region_id、名称、经纬度边界、是否多分叉、航道中心线文件路径、分叉图文件路径。
4. configs/preprocess.yaml
   异常过滤阈值、停留检测阈值、切航次的最大时间间隔、最小轨迹长度、重采样间隔、是否做角度解缠绕等。
5. configs/clustering.yaml
   Ball-Tree 参数、DBSCAN 参数扫描范围、默认 MinP、默认 R、DTW 阈值策略、特征轨迹提取策略、是否合并反向轨迹。
6. configs/model.yaml
   默认 batch size、epoch、early stopping、学习率、dropout、隐藏层神经元数候选集、时间步长候选集、按弯曲系数初始化参数的经验表。
7. configs/inference.yaml
   在线缓冲区长度策略、判簇 top-k 数量、多分叉分支数量上限、多步预测步数、分支评分权重。
8. configs/eval.yaml
   位置误差、航速误差、航向误差、簇内距离评估、GRU 对照评估参数。
9. configs/pipeline/offline_full.yaml
   离线全流程跑批任务配置。
10. configs/pipeline/online_service.yaml
    在线服务配置。

------

### 2. data_contracts/

这个目录只定义“数据长什么样”，不放算法。

建议包含：

1. data_contracts/raw_schema.md
   原始 AIS 字段说明，结合你的数据集 17 列来写，重点标明：
   MMSI、BaseDateTime、LAT、LON、SOG、COG、Heading、Status、Length、Width、Draft、Cargo、TransceiverClass 等。
2. data_contracts/normalized_schema.md
   项目内部标准字段说明。比如统一改成：
   mmsi、timestamp、lat、lon、sog、cog、heading、status、vessel_type、length、width、draft、cargo、transceiver_class、source_file、region_id。
3. data_contracts/intermediate_artifacts.md
   定义中间产物格式：
   clean_points parquet、voyage trajectories parquet、cluster assignments parquet、feature trajectories geojson/parquet、scalers json、model checkpoints、evaluation reports 等。
4. data_contracts/online_payload.md
   定义在线输入和输出的 JSON 结构：
   实时点、当前缓冲窗口、预测结果、候选分支结果、最终路径判定结果。

------

### 3. src/

这是主代码目录。建议主包名统一为：

src/rstpm/

然后细分成下面这些子包。

#### 3.1 src/rstpm/domain/

只放领域对象与类型定义。

建议文件：

1. domain/enums.py
   定义枚举：
   TransceiverClassEnum、TrajectoryDirectionEnum、RegionTypeEnum、ModelStatusEnum、SplitReasonEnum 等。
2. domain/schemas.py
   定义核心 dataclass / pydantic 模型：
   RawAISRecord
   NormalizedAISRecord
   TrajectoryPoint
   VoyageTrajectory
   TrajectorySegment
   ClusterAssignment
   FeatureTrajectory
   ClusterProfile
   ScalerBundle
   WindowSample
   ModelBundle
   PredictionContext
   BranchCandidate
   PredictionResult
   EvaluationResult
3. domain/constants.py
   定义常量：
   INVALID_HEADING=511
   INVALID_COG=360.0
   DEFAULT_BATCH_SIZE=128
   DEFAULT_DBSCAN_MINP=5
   DEFAULT_DBSCAN_R=0.001
   等等。论文实验里 batch size=128，聚类起始建议 MinP=5、R=0.001，可作为默认经验值。

------

#### 3.2 src/rstpm/io/

只负责“读”和“写”。

建议文件：

1. io/archive_reader.py
   负责按日 ZIP 读取数据。

建议先定函数：
list_daily_archives(root_dir, start_date, end_date)
resolve_archive_for_date(date)
iter_csv_rows_from_zip(zip_path)
load_daily_dataframe(zip_path, usecols=None, chunksize=None)

1. io/raw_loader.py
   负责从 ZIP/CSV 读取原始 DataFrame，并统一字段名。

建议函数：
load_raw_day(zip_path)
load_raw_range(date_range)
select_columns(df)
rename_columns(df)

1. io/region_extractor.py
   负责先从全量数据里裁出目标研究区。

建议函数：
filter_points_by_bbox(df, bbox)
assign_region_id(df, regions)
extract_region_slice_for_day(zip_path, region_id)
extract_region_slice_for_range(region_id, start_date, end_date)

1. io/artifact_store.py
   负责所有中间结果落盘和读取。

建议函数：
save_clean_points(...)
load_clean_points(...)
save_voyages(...)
load_voyages(...)
save_clusters(...)
load_clusters(...)
save_scalers(...)
load_scalers(...)
save_model_bundle(...)
load_model_bundle(...)

------

#### 3.3 src/rstpm/preprocess/

这是非常关键的一层。

建议文件：

1. preprocess/field_cleaning.py
   先做字段级清洗。

建议函数：
normalize_datetime_column(df)
coerce_numeric_columns(df)
normalize_missing_codes(df)
replace_invalid_heading(df)
replace_invalid_cog(df)

这里要明确把 `Heading=511` 和 `COG=360.0` 当作不可用编码处理。

1. preprocess/quality_filters.py
   负责异常过滤。

建议函数：
filter_lat_lon_bounds(df, bbox)
filter_invalid_sog(df, max_sog)
filter_invalid_cog_range(df)
filter_duplicate_reports(df)
filter_time_reversal(df)
filter_jump_points(df, speed_factor)
apply_quality_pipeline(df, config)

1. preprocess/stay_points.py
   负责停留/停泊检测与删除。

建议函数：
detect_stay_segments(points, radius_m, min_duration_sec)
remove_stay_segments(df, stay_segments)
label_stay_points(df)

论文明确给了停留超过 30 min 的过滤思路。

1. preprocess/status_handling.py
   负责利用 `Status` 字段辅助判断航行/锚泊/系泊。

建议函数：
normalize_status_codes(df)
is_stationary_status(status)
mark_mooring_candidates(df)

1. preprocess/preprocess_pipeline.py
   将这一层串起来。

建议函数：
run_preprocess_for_day(...)
run_preprocess_for_region(...)
run_preprocess_pipeline(...)

------

#### 3.4 src/rstpm/trajectory/

负责“从点变轨迹”。

建议文件：

1. trajectory/segmentation.py
   负责航次切分。

建议函数：
split_by_mmsi(df)
split_by_time_gap(points, max_gap_sec)
split_by_status_transition(points)
split_by_region_exit(points)
build_voyage_trajectories(df, config)

1. trajectory/resampling.py
   负责插值与重采样。

建议函数：
interpolate_linear_series(...)
interpolate_heading_circular(...)
resample_trajectory(traj, interval_sec)
resample_all_trajectories(...)

论文明确写了动态数据用线性插值与重采样，使相邻点时间间隔一致。

1. trajectory/geometry.py
   负责几何计算。

建议函数：
haversine_distance(...)
point_to_linestring_distance(...)
trajectory_length(...)
compute_start_end_points(...)
reverse_trajectory(...)
project_to_local_xy(...)

1. trajectory/validators.py
   负责轨迹级校验。

建议函数：
drop_short_trajectories(...)
drop_low_information_trajectories(...)
validate_monotonic_time(...)
validate_resample_spacing(...)

------

#### 3.5 src/rstpm/clustering/

这是第二个核心层。

建议文件：

1. clustering/balltree_index.py
   负责 Ball-Tree 包装。

建议函数：
build_balltree(points, leaf_size)
query_radius(tree, point, radius)
batch_query_radius(tree, points, radius)

论文明确用 Ball-Tree 优化 DBSCAN 邻域查询。

1. clustering/dbscan_od.py
   负责起终点粗聚类。

建议函数：
build_od_features(trajectories)
scan_dbscan_params(od_features, r_candidates, minp_candidates)
cluster_od_points(od_features, r, minp)
assign_initial_cluster_labels(trajectories, start_labels, end_labels)

1. clustering/dtw_improved.py
   负责改进 DTW。

建议函数：
point_distance(p1, p2)
compute_improved_dtw(seq_a, seq_b)
compute_pairwise_dtw_matrix(trajectories)
trace_dtw_path(...)

论文给出的改进 DTW 递推是：
DTW(m,n)=dis(m,n)+min{DTW(m−1,n−1),DTW(m−2,n−1),DTW(m−1,n−2)}，
这是必须保留的主函数。

1. clustering/cluster_refinement.py
   负责簇内 DTW 细分。

建议函数：
refine_cluster_by_dtw(initial_cluster)
split_cluster_on_similarity_threshold(...)
refine_all_clusters(...)

1. clustering/feature_trajectory.py
   负责特征轨迹提取。

建议函数：
compute_total_distance_to_cluster_members(...)
select_feature_trajectory(cluster)
build_feature_trajectory_library(...)

论文定义的特征轨迹是“与簇内其他轨迹总距离最小的轨迹”。

1. clustering/cluster_merge.py
   负责特征轨迹级别的再合并。

建议函数：
compute_feature_similarity(...)
merge_reverse_direction_clusters(...)
merge_similar_feature_clusters(...)
finalize_cluster_profiles(...)

1. clustering/metrics.py
   负责聚类评估。

建议函数：
compute_intra_cluster_distance(...)
evaluate_cluster_compactness(...)
compare_clustering_methods(...)

论文用簇内平均距离 S(C_i) 评价聚类紧致性，并对比 DTW、CDDTW、HDBSCAN、OPTICS。

1. clustering/cddtw_pipeline.py
   这是整层的入口。

建议函数：
fit_cddtw(trajectories, config)
save_cluster_library(...)
load_cluster_library(...)

------

#### 3.6 src/rstpm/features/

这里专门放“河道/航道特征”和“规则化经验”。

建议文件：

1. features/sinuosity.py
   负责弯曲系数。

建议函数：
compute_river_sinuosity(channel_centerline)
compute_cluster_sinuosity(cluster_profile)
suggest_step_and_hidden_by_sinuosity(c)

论文公式是
C=L/L'，
并且实验表明随着弯曲系数增加，时间步更短、隐藏神经元更多。

1. features/channel_graph.py
   负责多分叉河段拓扑。

建议函数：
load_channel_centerlines(...)
build_branch_graph(...)
find_fork_nodes(...)
enumerate_downstream_candidates(...)

1. features/history_priors.py
   负责多分叉先验概率。

建议函数：
estimate_vessel_branch_priors(mmsi, fork_id)
estimate_global_branch_priors(fork_id)
blend_branch_priors(...)

论文在多分叉实验里用历史轨迹频率得到 80% / 20% 这样的分支先验。

------

#### 3.7 src/rstpm/datasets/

负责把轨迹变成训练数据。

建议文件：

1. datasets/scalers.py
   负责归一化器。

建议函数：
fit_cluster_scaler(points)
transform_cluster_points(...)
inverse_transform_state(...)
save_scaler_bundle(...)
load_scaler_bundle(...)

1. datasets/window_builder.py
   负责滑动窗口样本生成。

建议函数：
build_windows_from_trajectory(traj, step_size)
build_cluster_windows(cluster_trajectories, step_size)
split_train_val_test_by_trajectory(...)
serialize_window_dataset(...)

1. datasets/indexes.py
   负责样本索引和数据集清单。

建议函数：
build_cluster_dataset_index(...)
load_cluster_dataset_index(...)

------

#### 3.8 src/rstpm/models/

只放模型定义，不放训练流程。

建议文件：

1. models/rstpm_lstm.py
   主模型定义。

建议函数/类：
RSTPMLSTMConfig
RSTPMLSTMModel
build_rstpm_lstm(config)

论文结构就是 input → LSTM → Dropout → Dense → output。

1. models/gru_baseline.py
   用于论文式对照实验。

建议函数/类：
GRUBaselineConfig
GRUBaselineModel

1. models/model_registry.py
   负责模型注册和查找。

建议函数：
register_cluster_model(...)
resolve_model_for_cluster(...)
load_model_registry(...)

------

#### 3.9 src/rstpm/training/

只放训练与调参逻辑。

建议文件：

1. training/losses.py
   建议函数：
   mse_loss(...)
   masked_mse_loss(...)

论文训练里核心看 MSE。

1. training/trainer.py
   建议函数：
   train_one_cluster_model(cluster_id, dataset, model_config)
   train_all_cluster_models(...)
   resume_training(...)
   save_best_checkpoint(...)
2. training/hyperparam_search.py
   建议函数：
   search_batch_size(...)
   search_hidden_units(...)
   search_step_size(...)
   search_cluster_model_params(...)

论文在非分叉河段专门实验了 batch size、隐藏层神经元数、step size，并发现 batch size=128 是良好选择。

1. training/param_initializer.py
   建议函数：
   init_model_params_from_sinuosity(c)
   get_default_batch_size()
   get_default_hidden_candidates()
   get_default_step_candidates()
2. training/callbacks.py
   建议函数：
   build_early_stopping(...)
   build_checkpoint_callback(...)
   build_lr_scheduler(...)

------

#### 3.10 src/rstpm/inference/

这是在线预测主层。

建议文件：

1. inference/online_buffer.py
   负责每条船的最近窗口缓存。

建议函数：
create_buffer_manager(...)
update_vessel_buffer(mmsi, record)
get_recent_window(mmsi)
reset_vessel_buffer(mmsi)

1. inference/cluster_matcher.py
   负责实时判簇。

建议函数：
score_window_against_cluster(window, cluster_profile)
match_window_to_best_cluster(window, cluster_library)
match_window_topk_clusters(window, cluster_library, k)

1. inference/predictor.py
   负责单步/多步预测。

建议函数：
predict_one_step(window, model_bundle)
predict_multi_step(window, model_bundle, horizon)
roll_window_with_prediction(window, pred_state)

论文明确是单步模型，靠滑动窗口递推做多步预测。

1. inference/postprocess.py
   负责反归一化和结果结构化。

建议函数：
inverse_transform_prediction(...)
attach_prediction_timestamps(...)
build_prediction_result(...)

1. inference/service_core.py
   这是在线服务主入口。

建议函数：
predict_for_live_record(...)
predict_for_live_stream(...)
route_to_cluster_model(...)

------

#### 3.11 src/rstpm/routing/

专门负责多分叉逻辑。

建议文件：

1. routing/branch_candidates.py
   建议函数：
   get_candidate_clusters_for_fork(...)
   enumerate_candidate_segments(...)
2. routing/branch_prediction.py
   建议函数：
   predict_all_candidate_branches(window, candidate_models)
   rank_candidate_branches(...)
3. routing/branch_scoring.py
   建议函数：
   compute_centerline_deviation(pred_path, centerline)
   compute_branch_score(prior, deviation, weights)
   select_final_branch(...)

论文案例中就是通过“历史概率 + 到航道中心线偏差”来决定最终路径，且一个候选模型 2 min 时偏离中心线超过 10 m，另一个小于 10 m，因此选后者。这个思想必须框进独立模块。

------

#### 3.12 src/rstpm/evaluation/

专门负责评估。

建议文件：

1. evaluation/trajectory_metrics.py
   建议函数：
   position_error(...)
   speed_error(...)
   heading_error(...)
   mean_max_errors(...)
2. evaluation/clustering_metrics.py
   建议函数：
   intra_cluster_distance(...)
   cluster_purity_proxy(...)
   cluster_size_distribution(...)
3. evaluation/baseline_compare.py
   建议函数：
   compare_rstpm_vs_gru(...)
   generate_comparison_report(...)

论文在非分叉和多分叉场景都对比了 RSTPM 与 GRU，并给出位置、速度、航向误差。

1. evaluation/plots.py
   建议函数：
   plot_prediction_vs_truth(...)
   plot_error_curve(...)
   plot_multi_branch_candidates(...)
   plot_cluster_trajectories(...)

------

#### 3.13 src/rstpm/pipelines/

只负责编排，不直接写算法。

建议文件：

1. pipelines/offline_pipeline.py
   建议函数：
   run_offline_full_pipeline(...)
   run_region_training_pipeline(...)
   run_cluster_rebuild_pipeline(...)
2. pipelines/online_pipeline.py
   建议函数：
   run_online_prediction_loop(...)
   run_online_batch_simulation(...)
3. pipelines/retrain_pipeline.py
   建议函数：
   run_incremental_reclustering(...)
   run_model_retraining(...)
   promote_new_model_version(...)

------

#### 3.14 src/rstpm/utils/

通用工具层。

建议文件：

1. utils/time_utils.py
2. utils/geo_utils.py
3. utils/io_utils.py
4. utils/logging_utils.py
5. utils/parallel_utils.py
6. utils/hash_utils.py

------

### 4. scripts/

这个目录给后续 AI 一个非常明确的“执行入口”，不要让它自己乱造脚本。

建议包含：

1. scripts/01_extract_region_data.py
2. scripts/02_preprocess_region_data.py
3. scripts/03_build_voyages.py
4. scripts/04_run_cddtw.py
5. scripts/05_build_cluster_datasets.py
6. scripts/06_train_rstpm_models.py
7. scripts/07_train_gru_baseline.py
8. scripts/08_evaluate_models.py
9. scripts/09_build_channel_graph.py
10. scripts/10_simulate_online_prediction.py
11. scripts/11_run_online_service.py
12. scripts/12_incremental_retrain.py

这样后续 AI 一眼就知道该从哪一步开始，不会直接把所有逻辑堆进一个 notebook。

------

### 5. artifacts/

这是中间产物和最终产物目录，必须提前定。

建议层级：

artifacts/raw_index/
artifacts/region_slices/
artifacts/clean_points/
artifacts/voyages/
artifacts/resampled_trajectories/
artifacts/cluster_inputs/
artifacts/clusters/
artifacts/feature_trajectories/
artifacts/scalers/
artifacts/datasets/
artifacts/models/rstpm/
artifacts/models/gru/
artifacts/model_registry/
artifacts/online_cache_snapshots/
artifacts/evaluation/
artifacts/reports/

每个阶段都要明确写入什么：

1. region_slices
   按研究区切出来的轻量数据分片。
2. clean_points
   字段清洗 + 异常过滤后的点级数据。
3. voyages
   切好航次后的轨迹级数据。
4. resampled_trajectories
   插值和重采样后的轨迹集。
5. clusters
   聚类标签、簇内成员、簇元信息。
6. feature_trajectories
   每个簇的代表轨迹。
7. scalers
   每个簇的归一化器参数。
8. datasets
   每个簇的训练/验证/测试样本。
9. models
   每个簇一个模型文件。
10. model_registry
    记录 cluster_id → model_path → scaler_path → feature_trajectory_path → version 的映射。

------

## 四、核心对象必须先定下来

这一步非常关键。后续 AI 最容易出错的地方，就是没搞清楚“一个对象到底长什么样”。

我建议你强制项目里存在下面 12 个核心对象。

### 1. RawAISRecord

对应原始 CSV 一行。

字段至少包括：
mmsi
base_datetime
lat
lon
sog
cog
heading
vessel_name
imo
call_sign
vessel_type
status
length
width
draft
cargo
transceiver_class
source_file

这个对象完全贴合你的原始数据 17 列。

### 2. NormalizedAISRecord

清洗后的统一对象。

字段至少包括：
mmsi
timestamp
lat
lon
sog
cog
heading
status
vessel_type
length
width
draft
cargo
transceiver_class
region_id
valid_flags

### 3. TrajectoryPoint

只表示一个可建模点。

字段：
mmsi
traj_id
timestamp
lat
lon
x
y
sog
cog
heading
status

### 4. VoyageTrajectory

表示一条完整航次。

字段：
traj_id
mmsi
region_id
points
start_time
end_time
start_point
end_point
num_points
is_resampled
split_reason

### 5. ClusterProfile

表示一个最终轨迹簇。

字段：
cluster_id
region_id
member_traj_ids
feature_traj_id
start_cluster_label
end_cluster_label
direction_mode
sinuosity
size
scaler_id
model_id

### 6. FeatureTrajectory

表示一个簇的特征轨迹。

字段：
cluster_id
traj_id
points
length_m
mean_speed
heading_pattern_summary

### 7. ScalerBundle

表示一个簇专属的归一化器。

字段：
cluster_id
lon_min/lon_max
lat_min/lat_max
sog_min/sog_max
cog_min/cog_max
or mean/std version

### 8. WindowSample

表示一个训练样本。

字段：
cluster_id
traj_id
window_id
input_states
target_state
step_size

### 9. ModelBundle

表示一个簇完整模型包。

字段：
cluster_id
model_type
checkpoint_path
scaler_path
feature_path
config_path
metrics_path
version

### 10. PredictionContext

表示在线预测上下文。

字段：
mmsi
region_id
current_window
matched_cluster_ids
topk_scores
current_timestamp

### 11. BranchCandidate

表示一个多分叉候选路径。

字段：
fork_id
candidate_cluster_id
prior_prob
predicted_path
centerline_deviation
final_score

### 12. PredictionResult

表示最终输出。

字段：
mmsi
region_id
predicted_states
best_cluster_id
candidate_branches
chosen_branch
horizon
generated_at

------

## 五、必须先把“实现顺序”定死，避免 AI 后续乱写

这个项目不能并行胡写，必须按层推进。

我建议后续 AI 的实现顺序固定为 10 个阶段。

### 阶段 A：仓库骨架与配置系统

先把目录、配置、日志、对象定义搭好。

只做这些文件：
configs/
domain/
io/
utils/
README
不碰算法。

### 阶段 B：数据读取与区域裁剪

原因很简单：你的数据是 731 个按日 ZIP、总压缩约 227GB，如果不先做好按日、按区域、按字段的轻量读取，后面所有 AI 都会走歪。

### 阶段 C：预处理

统一处理异常值、不可用编码、停留段、航次切分、插值重采样。

### 阶段 D：轨迹对象化

把点级数据变成结构化轨迹对象，并落盘。

### 阶段 E：CDDTW 聚类

先实现 DBSCAN+Ball-Tree，再实现改进 DTW，再串成 CDDTW。

### 阶段 F：特征库和样本集

提取特征轨迹、生成簇级归一化器、构造滑动窗口训练样本。

### 阶段 G：RSTPM 模型训练

先只做单簇训练，再扩展到全簇批量训练。

### 阶段 H：评估与 GRU 对照

先保证 RSTPM 单簇和多簇训练能出结果，再做 GRU baseline 对照。

### 阶段 I：在线预测主链路

在线缓冲 → 判簇 → 单步预测 → 多步滚动 → 结果输出。

### 阶段 J：多分叉与增量重训

最后再加候选分支评分、历史先验、中心线偏差判定，以及增量优化闭环。

------

## 六、后续 AI 实现时，最容易犯错的地方，我先替你锁死

### 1. 不能把整个两年数据一次读进内存

因为你的数据集体量决定了必须按日/按区域/按字段分批处理。

### 2. 不能把 Heading=511、COG=360 当成正常角度

这会直接污染时序模型输入。

### 3. 不能随机打散点后再切训练集/测试集

必须按整条轨迹切分，否则同一条轨迹会泄漏到训练和测试两边。

### 4. 不能跨航次构造滑动窗口

窗口必须只在单条连续轨迹内部滑动。

### 5. 不能把聚类和训练揉在一个脚本里

CDDTW 结果是模型训练的上游资产，必须单独保存与版本化。

### 6. 不能把归一化器做成全局唯一

严格说应优先保留“每簇一个归一化器”的接口，因为论文主线是按簇建模。

### 7. 不能在线阶段直接用所有模型平均输出

论文不是这么做的。必须先判簇，再调用对应模型。

### 8. 多分叉场景不能只输出一条硬路径

必须支持候选路径集合，再做评分决策。

------

## 七、你这个项目里，哪些逻辑现在就该定，哪些先别定

### 现在就应该定死的

1. 项目分层
2. 目录结构
3. 中间产物格式
4. 核心对象字段
5. 模块职责边界
6. 函数命名
7. 流程顺序
8. 配置驱动原则
9. 评估接口
10. 在线/离线分离原则

### 现在先不要定死的

1. 异常跳点阈值的最终数值
2. 停留点半径阈值的最终数值
3. 重采样间隔最终取 60 秒还是 120 秒
4. DTW 细分阈值策略
5. 特征轨迹再合并阈值
6. 不同区域的最终 step size
7. 不同区域的最终 hidden size
8. 多分叉分支评分权重
9. 在线缓存过期策略
10. 增量重训周期

这些后面都应该作为 config 驱动的实验型参数，而不是框架阶段就写死。

------

## 八、我最推荐的“第一版仓库骨架”

如果你后面要让 AI 真开始搭，我建议第一轮只先生成下面这些空文件和空函数，不写算法。

第一批必须生成的文件：

1. README.md
2. pyproject.toml
3. configs/base.yaml
4. configs/dataset.yaml
5. configs/preprocess.yaml
6. configs/clustering.yaml
7. configs/model.yaml
8. configs/inference.yaml
9. src/rstpm/domain/schemas.py
10. src/rstpm/domain/constants.py
11. src/rstpm/io/archive_reader.py
12. src/rstpm/io/raw_loader.py
13. src/rstpm/io/region_extractor.py
14. src/rstpm/io/artifact_store.py
15. src/rstpm/preprocess/field_cleaning.py
16. src/rstpm/preprocess/quality_filters.py
17. src/rstpm/preprocess/stay_points.py
18. src/rstpm/trajectory/segmentation.py
19. src/rstpm/trajectory/resampling.py
20. src/rstpm/trajectory/geometry.py
21. src/rstpm/clustering/balltree_index.py
22. src/rstpm/clustering/dbscan_od.py
23. src/rstpm/clustering/dtw_improved.py
24. src/rstpm/clustering/cluster_refinement.py
25. src/rstpm/clustering/feature_trajectory.py
26. src/rstpm/clustering/cluster_merge.py
27. src/rstpm/clustering/cddtw_pipeline.py
28. src/rstpm/features/sinuosity.py
29. src/rstpm/features/channel_graph.py
30. src/rstpm/features/history_priors.py
31. src/rstpm/datasets/scalers.py
32. src/rstpm/datasets/window_builder.py
33. src/rstpm/models/rstpm_lstm.py
34. src/rstpm/models/gru_baseline.py
35. src/rstpm/training/trainer.py
36. src/rstpm/training/hyperparam_search.py
37. src/rstpm/inference/online_buffer.py
38. src/rstpm/inference/cluster_matcher.py
39. src/rstpm/inference/predictor.py
40. src/rstpm/inference/postprocess.py
41. src/rstpm/routing/branch_candidates.py
42. src/rstpm/routing/branch_prediction.py
43. src/rstpm/routing/branch_scoring.py
44. src/rstpm/evaluation/trajectory_metrics.py
45. src/rstpm/evaluation/clustering_metrics.py
46. src/rstpm/evaluation/baseline_compare.py
47. src/rstpm/pipelines/offline_pipeline.py
48. src/rstpm/pipelines/online_pipeline.py
49. src/rstpm/pipelines/retrain_pipeline.py
50. tests/ 下面的基础占位测试文件

这第一版的目标只有一个：
把项目骨架彻底规范化。

------

## 九、给后续 AI 的实现指令模板，也应该提前定

后续你一旦开始让 AI 真写代码，你应该始终要求它遵守以下规则：

1. 只允许在既定文件里填充逻辑，不允许擅自新造一套平行结构。
2. 每实现一个函数，必须明确输入、输出、异常、日志。
3. 每一层实现完成后，先补 tests，再进入下一层。
4. 先写离线，再写在线；先单簇，再写多簇；先单路径，再写多分叉。
5. 所有参数必须进 config。
6. 所有中间结果必须可落盘、可回读。
7. 所有核心流程必须能跑 dry-run。
8. 不能为了“先出结果”而跳过 CDDTW 分层聚类。
9. 不能把论文主线改造成别的模型范式。
10. 若要参考其他文献，只能作为增强项，不能破坏主线。

------

## 十、这一轮框架搭建的最终结论

你现在最需要的，不是继续推公式，而是先把项目搭成一个“不会乱”的工程母体。

因此，第一版正确目标不是“马上实现全部算法”，而是：

先把
数据契约
→ 目录骨架
→ 模块边界
→ 核心对象
→ 函数占位
→ 配置系统
→ 中间产物体系
→ 执行顺序
→ 评估接口
→ 在线/离线闭环

这 10 件事情一次性钉死。

只要这一步搭准了，后面不管是预处理、CDDTW、特征轨迹、按簇 LSTM、在线判簇、多分叉候选路径还是增量重训，AI 都是在“填血肉”，不是在“改骨架”。

而且这个骨架是和你的数据集规模、字段结构、论文主线完全匹配的：论文要求 CDDTW + 按簇 RSTPM + 在线判簇 + 多分叉处理；你的数据集又是 731 天、按日 ZIP、17 列 AIS、大体量日频全量数据，所以项目天然必须走“分阶段、分层、分区域、分产物”的工程路线。

下一步最合适的是直接把这套框架继续落成“严格到文件级、类级、函数级的开发蓝图文档”，也就是把每个文件里应该有哪些类、哪些函数、每个函数的输入输出契约、暂定参数名、返回对象名，全部继续细化到可以直接让 AI 开工的程度。

# 第二轮实现

好，下面我就把“下一步”直接推进到你后续最需要的那一层：不是再讲抽象框架，而是把它细化成“文件级、类级、函数级”的开发蓝图。这样后面你让 AI 真正开始搭项目时，它面对的不是一个模糊目标，而是一套已经规定好边界、顺序、职责、命名和上下游契约的工程母体。

这一步我会坚持三个原则。

第一，坚持论文主线不动。因为论文已经把主链路明确成了“AIS 预处理 → CDDTW 聚类 → 按簇训练 LSTM 形式的 RSTPM → 在线实时预测”，其中预处理包含噪声过滤、停留点剔除、轨迹提取、插值重采样和归一化；聚类包含 Ball-Tree 优化 DBSCAN、改进 DTW、特征轨迹提取和特征轨迹再比较；模型输入状态是 {LON, LAT, SOG, COG}，并通过滑动时间窗做多步递推预测。

第二，充分适配你的数据集现实。你的数据集是 2023-01-01 到 2024-12-31 的 731 个按日 ZIP，压缩总量约 227.08 GB，每个 ZIP 内一个同名 CSV，字段共 17 列，且存在 `Heading = 511`、`COG = 360.0` 这类不可直接作为有效角度使用的编码。也就是说，这个项目从一开始就必须是“分日、分区、分层、可增量”的工程，而不能是“一把读全量、一个脚本跑到底”的实验脚本。

第三，这一步只定骨架，不定血肉。也就是先把“有哪些文件、每个文件放什么、有哪些类、有哪些函数、函数输入输出是什么、哪些东西可以后填、哪些东西不能改”全部定死，但暂时不把具体实现逻辑写进去。

下面开始进入正式蓝图。

------

## 一、这一步真正要交付的东西是什么

这一步你后续应该要求 AI 交付的，不是“完整算法代码”，而是下面四类东西。

第一类是仓库骨架。也就是完整目录、空文件、模块边界、包初始化和最小可导入结构。

第二类是数据契约。也就是原始数据、标准化数据、轨迹对象、聚类对象、模型对象、在线预测对象分别长什么样，字段是什么，哪些字段必须有，哪些字段是可选增强项。

第三类是函数契约。也就是每个文件里应该存在哪些函数，这些函数的输入输出是什么，谁调用谁，谁不能越层调用谁。

第四类是流水线编排。也就是离线主流程、在线主流程、重训练主流程分别如何串起来，脚本入口是什么，artifact 产物写到哪里。

你可以把这一轮的目标理解成：先让 AI 帮你把“工程施工图纸”画出来，而不是立刻开始砌墙。

------

## 二、这套项目接下来最合理的分层

我建议把整个项目固定成 8 层，而不是任由 AI 随意发挥。

第 1 层是配置层。所有阈值、路径、研究区、训练参数都必须由配置文件管理。

第 2 层是数据输入输出层。负责读 ZIP、读 CSV、裁研究区、写 artifact。

第 3 层是领域对象层。负责定义点、轨迹、簇、模型包、预测结果等“项目内部语言”。

第 4 层是离线数据处理层。负责清洗、切航次、重采样、几何运算。

第 5 层是聚类与特征层。负责 CDDTW、特征轨迹、弯曲系数、多分叉图结构。

第 6 层是数据集与模型层。负责窗口样本构造、归一化器、RSTPM 模型和对照基线。

第 7 层是训练与评估层。负责单簇训练、批量训练、超参搜索、实验评估。

第 8 层是在线推理与闭环层。负责实时缓冲、判簇、滚动预测、多分叉候选路径评分和增量重训。

这样分层的原因很直接：论文本身就把“历史预处理—聚类—建模—实时预测”切成了结构明确的多阶段流水线，而不是一个黑盒模型。你现在的项目骨架也必须忠实映射这种结构。

------

## 三、推荐的最终仓库目录

你后续应要求 AI 按下面这个目录生成仓库第一版。

根目录下应至少有：

README.md
pyproject.toml
requirements.txt 或 environment.yml
configs/
data_contracts/
src/rstpm/
scripts/
artifacts/
tests/
docs/
notebooks/
logs/

其中最重要的是 `src/rstpm/`，它是主代码包；`configs/` 是全局控制中心；`artifacts/` 是中间产物和最终产物仓；`scripts/` 是显式入口；`tests/` 是后续 AI 每完成一层就必须补的测试。

------

## 四、配置层必须先搭好

### 1. configs/base.yaml

职责：全局公共配置。

必须先定的字段：

project_name
random_seed
timezone
log_level
artifact_root
temp_root
num_workers
chunk_size
default_date_format
default_crs
local_projection_strategy

这里的 `chunk_size` 很关键，因为你的数据是大体量分日 ZIP，后续读取必须支持分块，而不是整日整表一次性吞进内存。

### 2. configs/dataset.yaml

职责：数据集读写与字段约定。

必须字段：

dataset_root
archive_name_pattern
inner_csv_name_pattern
date_start
date_end
compression_type
raw_columns
required_columns
optional_columns
timestamp_column
mmsi_column
lat_column
lon_column
sog_column
cog_column
heading_column
status_column
static_columns

这里的字段命名必须直接映射到你数据集实际 17 列，尤其要明确 `BaseDateTime`、`MMSI`、`LAT`、`LON`、`SOG`、`COG`、`Heading`、`Status`、`Length`、`Width`、`Draft`、`Cargo`、`TransceiverClass` 的原始列名。

### 3. configs/regions.yaml

职责：研究区定义。

建议字段：

region_id
region_name
region_type
bbox
is_multifork
channel_centerline_path
fork_graph_path
description

理由是：论文做的是两个具体区域，一个是武汉树枝状河系中的非分叉河段，一个是浙江北部网状河系中的多分叉河段，所以你整个系统必须天然支持多区域、多类型河段，而不是只硬编码一个全局场景。

### 4. configs/preprocess.yaml

职责：预处理阈值。

建议字段：

invalid_heading_values
invalid_cog_values
max_reasonable_sog
max_jump_speed_factor
stay_radius_m
stay_min_duration_sec
voyage_max_gap_sec
min_trajectory_points
resample_interval_sec
normalize_strategy
drop_duplicate_policy
heading_unwrap_enabled

这里至少要提前写死 `Heading=511`、`COG=360.0` 为不可用编码。

### 5. configs/clustering.yaml

职责：CDDTW 参数。

建议字段：

balltree_leaf_size
dbscan_r_candidates
dbscan_minp_candidates
default_dbscan_r
default_dbscan_minp
dtw_similarity_threshold_strategy
feature_merge_threshold_strategy
reverse_direction_merge_enabled
intra_cluster_metric

论文给出 CDDTW 的核心思路、Ball-Tree 加速和 DBSCAN 参数搜索逻辑，并在浙江例子中把 MinP 设为 5、R 设为 0.001；这些值不一定是你全项目永久固定值，但必须先作为默认经验参数进入配置系统。

### 6. configs/model.yaml

职责：模型与训练参数。

建议字段：

model_type
input_features
batch_size_default
epochs
learning_rate
dropout
hidden_units_candidates
step_size_candidates
early_stopping_patience
optimizer
loss_type
sinuosity_param_table

论文实验中 batch size 的结论是 128 较平衡，且 step size 和隐藏层神经元数会随河道弯曲系数变化，所以这些经验也应先进入配置，而不是后面散落在训练脚本中。

### 7. configs/inference.yaml

职责：在线推理参数。

建议字段：

online_buffer_max_points
cluster_match_topk
prediction_horizon_steps
branch_candidate_topk
branch_score_weights
online_refresh_policy
unknown_cluster_threshold

### 8. configs/eval.yaml

职责：评估参数。

建议字段：

position_metric
speed_metric
heading_metric
baseline_models
max_eval_horizon
report_formats

------

## 五、领域对象层：必须先把“项目内部语言”定义出来

这一层极其关键。因为后续 AI 最容易犯的错，就是没有统一对象语言，导致一个模块传 DataFrame，一个模块传 dict，一个模块传 list，最后全项目失控。

### 1. RawAISRecord

职责：原始 CSV 一行的标准对象。

字段建议：

mmsi
base_datetime
lat
lon
sog
cog
heading
vessel_name
imo
call_sign
vessel_type
status
length
width
draft
cargo
transceiver_class
source_file

### 2. NormalizedAISRecord

职责：内部统一后的 AIS 点对象。

字段建议：

mmsi
timestamp
lat
lon
sog
cog
heading
status
vessel_type
length
width
draft
cargo
transceiver_class
region_id
quality_flags

### 3. TrajectoryPoint

职责：可直接参与轨迹计算的点。

字段建议：

mmsi
traj_id
timestamp
lat
lon
x
y
sog
cog
heading
status

这里建议同时保留经纬度和局部投影坐标。因为轨迹距离、DTW、中心线偏差这类计算更适合在局部平面坐标中完成，而论文的 DTW 点间距离就是欧氏距离语义。

### 4. VoyageTrajectory

职责：一条连续航次。

字段建议：

traj_id
mmsi
region_id
points
start_time
end_time
start_point
end_point
num_points
is_resampled
split_reason

### 5. ClusterProfile

职责：一个最终轨迹簇的元信息。

字段建议：

cluster_id
region_id
member_traj_ids
feature_traj_id
od_label
direction_mode
sinuosity
size
scaler_id
model_id

### 6. FeatureTrajectory

职责：簇代表轨迹。

字段建议：

cluster_id
traj_id
points
length_m
mean_speed
heading_pattern_summary

### 7. ScalerBundle

职责：归一化器。

字段建议：

cluster_id
feature_names
lon_min
lon_max
lat_min
lat_max
sog_min
sog_max
cog_min
cog_max
strategy

### 8. WindowSample

职责：训练样本。

字段建议：

cluster_id
traj_id
window_id
input_states
target_state
step_size

### 9. ModelBundle

职责：一个簇完整模型包。

字段建议：

cluster_id
model_type
checkpoint_path
scaler_path
feature_path
config_path
metrics_path
version

### 10. PredictionContext

职责：一次在线预测上下文。

字段建议：

mmsi
region_id
current_window
matched_cluster_ids
match_scores
current_timestamp

### 11. BranchCandidate

职责：多分叉候选分支。

字段建议：

fork_id
candidate_cluster_id
prior_prob
predicted_path
centerline_deviation
final_score

### 12. PredictionResult

职责：最终输出。

字段建议：

mmsi
region_id
predicted_states
best_cluster_id
candidate_branches
chosen_branch
horizon
generated_at

------

## 六、文件级蓝图：每个文件应该放什么

下面开始进入你真正最需要的部分：文件、类、函数逐个定下来。

------

### A. src/rstpm/io/

#### 1. io/archive_reader.py

职责：从按日 ZIP 数据集里分块读取原始 CSV。

必须有的函数：

list_archives(dataset_root, date_start, date_end) → list[path]
职责：枚举日期范围内的 ZIP 文件。

resolve_inner_csv_name(zip_path) → str
职责：确定 ZIP 内部 CSV 名称。

iter_rows_from_zip(zip_path, usecols=None, chunksize=None) → iterator[dataframe]
职责：以分块方式流式读取单个 ZIP。

load_day_dataframe(zip_path, usecols=None, chunksize=None) → dataframe
职责：读取单日数据。

为什么这个文件必须第一批就存在：因为你的数据集是 731 个 ZIP、约 227GB，单日样本多达数百万行，读入方式本身就是架构问题。

#### 2. io/raw_loader.py

职责：把原始 CSV 列统一成内部标准字段。

必须函数：

select_required_columns(df) → dataframe
rename_raw_columns(df) → dataframe
coerce_raw_dtypes(df) → dataframe
load_and_standardize_day(zip_path, config) → dataframe

#### 3. io/region_extractor.py

职责：先把全量 AIS 裁成研究区切片。

必须函数：

filter_by_bbox(df, bbox) → dataframe
assign_region_id(df, region_defs) → dataframe
extract_region_day(zip_path, region_id, config) → dataframe
extract_region_range(region_id, date_range, config) → iterable[dataframe]

#### 4. io/artifact_store.py

职责：统一管理中间产物写入/回读。

必须函数：

save_dataframe_artifact(name, df, partition_keys=None) → path
load_dataframe_artifact(name, filters=None) → dataframe
save_json_artifact(name, obj) → path
load_json_artifact(name) → dict
save_model_artifact(model_bundle) → path
load_model_artifact(cluster_id, version=None) → ModelBundle

------

### B. src/rstpm/preprocess/

#### 1. preprocess/field_cleaning.py

职责：字段语义清洗。

必须函数：

normalize_datetime(df) → dataframe
normalize_null_markers(df) → dataframe
replace_invalid_heading(df, invalid_values) → dataframe
replace_invalid_cog(df, invalid_values) → dataframe
normalize_status_field(df) → dataframe

这里必须优先处理 `Heading=511` 和 `COG=360.0`，否则后面所有时序建模都会系统性偏掉。

#### 2. preprocess/quality_filters.py

职责：异常点过滤。

必须函数：

filter_invalid_lat_lon(df, bbox=None) → dataframe
filter_invalid_sog(df, max_sog) → dataframe
filter_invalid_cog_range(df) → dataframe
filter_duplicate_records(df) → dataframe
filter_time_reversal(df) → dataframe
filter_jump_points(df, speed_factor, projection_cfg) → dataframe
run_quality_filter_chain(df, config) → dataframe

#### 3. preprocess/stay_points.py

职责：停留/停泊检测与剔除。

必须函数：

detect_stay_segments(points, radius_m, min_duration_sec) → list[segment]
remove_stay_segments(df, stay_segments) → dataframe
mark_stay_points(df, stay_segments) → dataframe

论文明确把“若停留超过 30 min 则过滤该时段位置数据”写入了预处理流程，所以这个模块不能省。

#### 4. preprocess/preprocess_pipeline.py

职责：把字段清洗、异常过滤、停留段识别串起来。

必须函数：

preprocess_day_region(zip_path, region_id, config) → dataframe
preprocess_date_range(region_id, date_range, config) → iterable[dataframe]
run_preprocess_pipeline(region_id, config) → artifact_ref

------

### C. src/rstpm/trajectory/

#### 1. trajectory/segmentation.py

职责：从点序列切成航次。

必须函数：

group_by_mmsi(df) → grouped
split_points_by_gap(points, max_gap_sec) → list[list[point]]
split_points_by_status(points) → list[list[point]]
build_voyages_from_points(df, config) → list[VoyageTrajectory]
drop_short_voyages(voyages, min_points) → list[VoyageTrajectory]

#### 2. trajectory/resampling.py

职责：插值与重采样。

必须函数：

interpolate_linear_scalar(v0, v1, alpha) → float
interpolate_circular_angle(a0, a1, alpha) → float
resample_trajectory(traj, interval_sec) → VoyageTrajectory
resample_voyages(voyages, config) → list[VoyageTrajectory]

论文明确要求通过线性插值和重采样让相邻点时间间隔一致。

#### 3. trajectory/geometry.py

职责：几何与距离计算。

必须函数：

haversine_distance(p1, p2) → float
project_points(points, projection_cfg) → points
euclidean_distance_xy(p1, p2) → float
trajectory_length(points) → float
extract_start_end(traj) → tuple
reverse_trajectory(traj) → VoyageTrajectory

#### 4. trajectory/validators.py

职责：轨迹级校验。

必须函数：

validate_time_monotonic(traj) → bool
validate_uniform_spacing(traj, interval_sec) → bool
validate_min_information(traj) → bool

------

### D. src/rstpm/clustering/

#### 1. clustering/balltree_index.py

职责：Ball-Tree 索引包装。

必须函数：

build_balltree(points, leaf_size) → BallTreeLike
query_neighbors(tree, point, radius) → list[int]
batch_query_neighbors(tree, points, radius) → list[list[int]]

论文把 Ball-Tree 作为 DBSCAN 的查询加速器写得非常明确，而且实验表明它能显著降低聚类时间。

#### 2. clustering/dbscan_od.py

职责：基于轨迹起终点的粗聚类。

必须函数：

build_od_feature_table(voyages) → dataframe
scan_dbscan_parameter_grid(od_table, r_candidates, minp_candidates) → report
cluster_start_end_points(od_table, r, minp) → labels
assign_initial_od_clusters(voyages, labels) → list[ClusterProfile]

论文对 DBSCAN 参数的经验结论是 MinP=5、R=0.001，并强调应寻找“簇数和噪声点数的过渡区间”。

#### 3. clustering/dtw_improved.py

职责：改进 DTW。

必须函数：

point_distance(p1, p2) → float
compute_improved_dtw(seq_a, seq_b) → float
compute_dtw_path(seq_a, seq_b) → path
compute_pairwise_dtw(trajectories) → matrix

这里必须保留论文的交叉点匹配改进递推，而不能默默退回标准 DTW。

#### 4. clustering/cluster_refinement.py

职责：簇内细分。

必须函数：

refine_one_cluster_by_dtw(cluster, threshold_policy) → list[ClusterProfile]
refine_all_clusters(initial_clusters, config) → list[ClusterProfile]
estimate_cluster_dtw_threshold(cluster) → float

#### 5. clustering/feature_trajectory.py

职责：提取特征轨迹。

必须函数：

compute_total_cluster_distance(candidate_traj, cluster_members) → float
select_feature_trajectory(cluster_members) → FeatureTrajectory
build_feature_library(clusters) → list[FeatureTrajectory]

论文把特征轨迹定义成“簇内总距离最小的轨迹”。

#### 6. clustering/cluster_merge.py

职责：特征轨迹级别再合并。

必须函数：

compute_feature_similarity(feature_a, feature_b) → float
merge_reverse_direction_clusters(clusters) → list[ClusterProfile]
merge_similar_feature_clusters(clusters, threshold) → list[ClusterProfile]

#### 7. clustering/metrics.py

职责：聚类质量评估。

必须函数：

compute_intra_cluster_distance(cluster) → float
evaluate_cluster_compactness(clusters) → report
compare_cluster_methods(result_dict) → report

论文用簇内平均距离 S(C_i) 来评价聚类紧致性，并报告了 CDDTW 在多数簇上的紧致性优于 DTW、HDBSCAN、OPTICS。

#### 8. clustering/cddtw_pipeline.py

职责：整个聚类层的总入口。

必须函数：

fit_cddtw(voyages, config) → list[ClusterProfile]
save_cluster_library(clusters) → path
load_cluster_library(region_id, version=None) → list[ClusterProfile]

------

### E. src/rstpm/features/

#### 1. features/sinuosity.py

职责：河道弯曲系数与模型参数先验。

必须函数：

compute_sinuosity(centerline) → float
compute_cluster_sinuosity(cluster_profile, centerline) → float
suggest_model_params_by_sinuosity(c, lookup_table) → dict

论文公式是 C=L/L'，且实验显示随着弯曲系数增加，step size 趋向更小、隐藏层神经元数趋向更大。

#### 2. features/channel_graph.py

职责：多分叉河道拓扑。

必须函数：

load_channel_centerlines(path) → geometry_set
build_channel_graph(centerlines) → graph
find_fork_nodes(graph) → list[node]
enumerate_branch_candidates(graph, current_node) → list[branch]

#### 3. features/history_priors.py

职责：历史分支先验概率。

必须函数：

estimate_vessel_branch_prior(mmsi, fork_id, history_db) → dict
estimate_global_branch_prior(fork_id, history_db) → dict
blend_priors(vessel_prior, global_prior) → dict

论文多分叉案例中，某船 5 条历史轨迹有 4 条属于 cluster 1、1 条属于 cluster 6，因此形成 80% 与 20% 的分支先验。

------

### F. src/rstpm/datasets/

#### 1. datasets/scalers.py

职责：每簇归一化器。

必须函数：

fit_scaler_for_cluster(points, strategy) → ScalerBundle
transform_cluster_points(points, scaler) → points
inverse_transform_state(state, scaler) → state
save_scaler_bundle(bundle) → path
load_scaler_bundle(cluster_id) → ScalerBundle

#### 2. datasets/window_builder.py

职责：滑动窗口构造。

必须函数：

build_windows_from_trajectory(traj, step_size, feature_names) → list[WindowSample]
build_cluster_dataset(cluster_trajectories, step_size) → list[WindowSample]
split_dataset_by_trajectory(samples, split_cfg) → train_val_test

这个模块必须严格保证：窗口不能跨航次，切分不能把同一条轨迹同时放进训练和测试。

#### 3. datasets/indexes.py

职责：样本清单与数据集索引。

必须函数：

build_dataset_index(cluster_samples) → dataframe
save_dataset_index(index_df) → path
load_dataset_index(...) → dataframe

------

### G. src/rstpm/models/

#### 1. models/rstpm_lstm.py

职责：定义主模型。

必须类：

RSTPMLSTMConfig
RSTPMLSTMModel

必须函数：

build_rstpm_lstm(config) → model
forward_input_shape(config) → shape
export_model_summary(model) → text

论文 RSTPM 结构就是输入层、LSTM 层、Dropout 层、Dense 层、输出层。

#### 2. models/gru_baseline.py

职责：定义 GRU 对照模型。

必须类：

GRUBaselineConfig
GRUBaselineModel

#### 3. models/model_registry.py

职责：模型注册与解析。

必须函数：

register_model_bundle(bundle) → None
resolve_model_bundle(cluster_id, version=None) → ModelBundle
list_available_models(region_id=None) → dataframe

------

### H. src/rstpm/training/

#### 1. training/losses.py

必须函数：

mse_loss(pred, target)
multi_output_mse(pred, target)

#### 2. training/trainer.py

必须函数：

train_one_cluster_model(cluster_id, dataset_ref, model_cfg, train_cfg) → ModelBundle
train_all_clusters(cluster_index, config) → list[ModelBundle]
resume_cluster_training(cluster_id, checkpoint) → ModelBundle

#### 3. training/hyperparam_search.py

必须函数：

search_batch_size(cluster_dataset, candidates) → best
search_hidden_units(cluster_dataset, candidates) → best
search_step_size(cluster_trajectories, candidates) → best
search_cluster_params(cluster_id, cluster_data, config) → dict

论文针对 batch size、隐藏层神经元数、step size 分别做了实验，并给出 batch size=128 的选择，以及弯曲系数与参数的经验关系。

#### 4. training/param_initializer.py

必须函数：

init_params_from_sinuosity(c, lookup_table) → dict
get_default_batch_size() → int
get_default_step_candidates() → list[int]
get_default_hidden_candidates() → list[int]

#### 5. training/callbacks.py

必须函数：

build_early_stopping(patience)
build_checkpoint_callback(save_dir)
build_lr_scheduler(config)

------

### I. src/rstpm/inference/

#### 1. inference/online_buffer.py

职责：维护每条船最近窗口。

必须类：

OnlineBufferManager

必须函数：

update_buffer(record) → None
get_window(mmsi) → list[state]
reset_buffer(mmsi) → None
is_ready(mmsi) → bool

#### 2. inference/cluster_matcher.py

职责：实时判簇。

必须函数：

score_window_to_cluster(window, cluster_profile) → float
match_best_cluster(window, cluster_library) → cluster_id
match_topk_clusters(window, cluster_library, k) → list[(cluster_id, score)]

#### 3. inference/predictor.py

职责：单步和多步预测。

必须函数：

predict_one_step(window, model_bundle) → state
predict_multi_step(window, model_bundle, horizon) → list[state]
roll_window(window, pred_state) → window

论文明确是单步预测器，再通过滑窗递推得到更远时刻。

#### 4. inference/postprocess.py

职责：后处理和结构化输出。

必须函数：

inverse_transform_predictions(pred_states, scaler) → pred_states
attach_future_timestamps(pred_states, start_time, interval_sec) → pred_states
build_prediction_result(context, pred_states) → PredictionResult

#### 5. inference/service_core.py

职责：在线服务核心入口。

必须函数：

predict_for_live_record(record, service_context) → PredictionResult
predict_for_live_stream(stream_iter, service_context) → iterator[PredictionResult]

------

### J. src/rstpm/routing/

#### 1. routing/branch_candidates.py

职责：枚举候选分支。

必须函数：

get_fork_candidates(mmsi, current_position, channel_graph) → list[cluster_id]
map_candidates_to_models(candidate_clusters, registry) → list[ModelBundle]

#### 2. routing/branch_prediction.py

职责：对候选分支并行预测。

必须函数：

predict_candidate_branches(window, candidate_models, horizon) → list[BranchCandidate]

#### 3. routing/branch_scoring.py

职责：候选分支评分。

必须函数：

compute_centerline_deviation(predicted_path, centerline) → float
compute_branch_score(prior_prob, deviation, weights) → float
select_best_branch(candidates) → BranchCandidate

论文在多分叉实验中不是直接“拍脑袋选一路”，而是结合历史轨迹频率和候选预测轨迹偏离航道中心线的程度进行决策。

------

### K. src/rstpm/evaluation/

#### 1. evaluation/trajectory_metrics.py

必须函数：

position_error(pred, truth) → float
speed_error(pred, truth) → float
heading_error(pred, truth) → float
aggregate_errors(batch_results) → dict

#### 2. evaluation/clustering_metrics.py

必须函数：

intra_cluster_distance(cluster) → float
cluster_size_stats(clusters) → dict
cluster_compactness_report(clusters) → report

#### 3. evaluation/baseline_compare.py

必须函数：

compare_rstpm_with_gru(rstpm_results, gru_results) → report
compare_clusterwise_results(...) → report

论文实验就是从位置、速度、航向三个角度对比 RSTPM 和 GRU。

#### 4. evaluation/plots.py

必须函数：

plot_cluster_trajectories(...)
plot_prediction_vs_truth(...)
plot_error_curve(...)
plot_multibranch_candidates(...)

------

### L. src/rstpm/pipelines/

#### 1. pipelines/offline_pipeline.py

职责：完整离线主流程入口。

必须函数：

run_offline_pipeline(region_id, date_range, config) → report
run_preprocess_stage(...)
run_clustering_stage(...)
run_dataset_stage(...)
run_training_stage(...)
run_evaluation_stage(...)

#### 2. pipelines/online_pipeline.py

职责：在线主流程入口。

必须函数：

run_online_loop(service_context)
run_replay_simulation(test_stream, service_context)

#### 3. pipelines/retrain_pipeline.py

职责：增量重训闭环。

必须函数：

run_incremental_data_refresh(...)
run_reclustering(...)
run_retraining(...)
promote_model_version(...)

------

## 七、scripts 层也必须固定下来

这些脚本不是可有可无，而是你后续约束 AI 行为的“明面入口”。

建议固定为：

scripts/01_build_region_slice.py
scripts/02_run_preprocess.py
scripts/03_build_voyages.py
scripts/04_run_cddtw.py
scripts/05_build_datasets.py
scripts/06_train_rstpm.py
scripts/07_train_gru.py
scripts/08_eval_models.py
scripts/09_build_channel_graph.py
scripts/10_replay_online.py
scripts/11_start_service.py
scripts/12_incremental_retrain.py

后续 AI 不允许绕过这些入口，直接胡乱在 notebooks 里实现主流程。

------

## 八、artifacts 目录必须提前约定清楚

建议你现在就把 artifact 体系固定下来。

artifacts/region_slices/
artifacts/clean_points/
artifacts/voyages/
artifacts/resampled_trajectories/
artifacts/clusters/
artifacts/feature_trajectories/
artifacts/scalers/
artifacts/datasets/
artifacts/models/rstpm/
artifacts/models/gru/
artifacts/model_registry/
artifacts/evaluation/
artifacts/online_snapshots/
artifacts/retrain_runs/

每一层含义如下。

region_slices：从 731 天全量数据中切出的研究区轻量数据。
clean_points：字段清洗和异常过滤后的点级数据。
voyages：切成航次后的轨迹对象。
resampled_trajectories：重采样后的统一时间间隔轨迹。
clusters：CDDTW 聚类结果。
feature_trajectories：特征轨迹库。
scalers：每簇归一化器。
datasets：每簇训练/验证/测试样本。
models：每簇模型。
model_registry：簇到模型包的映射。
evaluation：实验报告与图表。
online_snapshots：在线缓冲和预测快照。
retrain_runs：每次增量重训的结果。

------

## 九、第一阶段开发时，先做哪些，不先做哪些

### 第一批必须立刻做的

1. configs 全部生成
2. domain/schemas.py
3. io/archive_reader.py
4. io/raw_loader.py
5. io/region_extractor.py
6. preprocess/field_cleaning.py
7. preprocess/quality_filters.py
8. preprocess/stay_points.py
9. trajectory/segmentation.py
10. trajectory/resampling.py
11. io/artifact_store.py
12. pipelines/offline_pipeline.py 的空入口

这 12 个先做，是因为你的数据实在太大，先把“读得动、切得动、清得动、存得住”解决，后面聚类和模型才有意义。

### 第二批再做的

1. clustering 全包
2. features/sinuosity.py
3. datasets/scalers.py
4. datasets/window_builder.py
5. models/rstpm_lstm.py
6. training 全包

### 第三批最后做的

1. inference 全包
2. routing 全包
3. online pipeline
4. retrain pipeline

------

## 十、现在就应该写进 README 的“AI 开发铁律”

你后续每次让 AI 写代码，都应该让它遵守以下铁律。

1. 不允许改动既定目录结构。
2. 不允许把参数硬编码在实现文件里。
3. 不允许绕开 `domain` 直接在模块间乱传裸 dict。
4. 不允许跨层调用。`inference` 不能直接去读 `raw_loader`。
5. 不允许一个脚本同时承担“清洗 + 聚类 + 训练 + 预测”四个职责。
6. 不允许用 notebook 充当主流程。
7. 不允许省略 artifact 落盘。
8. 不允许把 CDDTW 简化成“只做 DBSCAN”。
9. 不允许把在线多分叉判定简化成“只输出一条轨迹”。
10. 不允许在没有测试的情况下继续往下一层开发。

------

## 十一、这一步之后，最适合继续做什么

这一步做完后，下一步最合理的不是直接写所有算法，而是进入“第一批文件的空骨架生成”。

也就是说，下一轮最适合让 AI 去做的是：

1. 把仓库目录全部建出来；
2. 把 configs 全部写成可读可改的 YAML 模板；
3. 把 domain 里的 dataclass 或 pydantic 模型全写出来；
4. 把 io、preprocess、trajectory 这三层的文件和空函数全部生成；
5. 每个函数先只写 docstring、输入输出说明和 `raise NotImplementedError` 的占位实现；
6. 同时补一套最基础的 `tests/test_imports.py`、`tests/test_config_loading.py`、`tests/test_schema_validation.py`。

这样做的好处是：后续任何 AI 接手时，都只能沿着你已经定好的骨架填充实现，不会把项目写歪。

------

## 十二、这一步的最终结论

到这里为止，你的项目已经从“概念框架”推进到了“工程施工蓝图”层面。现在它不再只是“做一个 AIS 轨迹预测系统”，而是已经清楚规定了：

用什么目录组织
用什么对象表达
用什么文件承载什么职责
用什么函数作为后续实现接口
哪些参数放配置
哪些产物必须落盘
离线和在线怎么分
后续实现顺序怎么排
哪些坑绝对不能踩

而且这套蓝图和论文主线、和你的数据集现实是对齐的：论文要求 CDDTW、按簇训练、在线判簇、实时滑窗预测、多分叉候选路径处理；你的数据集又是 731 天、日级 ZIP、大体量 17 列 AIS，所以项目天然必须采用这种分阶段、分区、分层、强约束的工程方式。

下一步最合适的动作，是我继续把“第一批必须生成的文件”直接给你细化成“逐文件模板清单”，也就是每个文件里具体要有哪些类名、函数名、参数名、返回名、docstring 要点和测试点。

# 第三轮实现

很好，下面我就继续往下推进到真正能“拿去开工”的层级。

这一步不再只是“有哪些模块”，而是进一步把“第一批必须落地的文件”拆成逐文件模板清单。你后续给工程型 AI 的要求，应该先让它严格生成这一批文件的空骨架、对象定义、函数签名、配置模板和测试骨架，先把工程母体搭稳，再进入算法填充。这样做最符合论文的方法链，也最适合你这个两年、731 个日级 ZIP、约 227 GB 压缩体量的 AIS 数据集。论文主链明确是“预处理 → CDDTW 聚类 → 按簇 RSTPM 训练 → 在线实时预测”，其中预处理包含噪声过滤、停留段处理、航迹提取、插值重采样、归一化；聚类包含 Ball-Tree 优化 DBSCAN、改进 DTW、特征轨迹提取与合并；模型输入状态是
S(t)={LON,LAT,SOG,COG}，
并用滑动时间窗进行多步递推。

同时，你的数据集本身是按天切分的 `AIS_YYYY_MM_DD.zip`，CSV 有 17 列，且 `Heading=511`、`COG=360.0` 都是不可直接当有效角度使用的编码；这意味着项目一开始就必须是“分日读取、分区裁剪、流式预处理、分阶段落盘”的工程，而不能是单脚本实验。

我下面给你的，是“第一阶段开发施工蓝图”。

------

## 一、这一阶段的唯一目标

先产出“可导入、可配置、可测试、可扩展”的空骨架工程。

这一阶段不追求：

1. 算法正确率
2. 训练跑通
3. 聚类效果漂亮
4. 实时服务上线

这一阶段只追求：

1. 目录结构定死
2. 配置文件定死
3. 对象结构定死
4. 第一批文件都存在
5. 每个函数签名和上下游契约定死
6. 基础单元测试可跑
7. artifact 命名与落盘路径定死

换句话说，这一步是“施工图纸 + 地基”。

------

## 二、这一阶段必须生成的文件清单

第一批只生成下面这些文件。后续 AI 不允许跳过这一步直接去写聚类和模型。

根目录文件：

1. README.md
2. pyproject.toml
3. requirements.txt
4. .gitignore
5. .env.example

配置文件：

1. configs/base.yaml
2. configs/dataset.yaml
3. configs/regions.yaml
4. configs/preprocess.yaml
5. configs/clustering.yaml
6. configs/model.yaml
7. configs/inference.yaml
8. configs/eval.yaml

数据契约文件：

1. data_contracts/raw_schema.md
2. data_contracts/normalized_schema.md
3. data_contracts/artifact_spec.md
4. data_contracts/online_payload.md

源码文件：

1. src/rstpm/**init**.py
2. src/rstpm/domain/**init**.py
3. src/rstpm/domain/constants.py
4. src/rstpm/domain/enums.py
5. src/rstpm/domain/schemas.py
6. src/rstpm/io/**init**.py
7. src/rstpm/io/archive_reader.py
8. src/rstpm/io/raw_loader.py
9. src/rstpm/io/region_extractor.py
10. src/rstpm/io/artifact_store.py
11. src/rstpm/preprocess/**init**.py
12. src/rstpm/preprocess/field_cleaning.py
13. src/rstpm/preprocess/quality_filters.py
14. src/rstpm/preprocess/stay_points.py
15. src/rstpm/preprocess/preprocess_pipeline.py
16. src/rstpm/trajectory/**init**.py
17. src/rstpm/trajectory/segmentation.py
18. src/rstpm/trajectory/resampling.py
19. src/rstpm/trajectory/geometry.py
20. src/rstpm/trajectory/validators.py
21. src/rstpm/pipelines/**init**.py
22. src/rstpm/pipelines/offline_pipeline.py
23. src/rstpm/utils/**init**.py
24. src/rstpm/utils/logging_utils.py
25. src/rstpm/utils/time_utils.py
26. src/rstpm/utils/io_utils.py

脚本文件：

1. scripts/01_build_region_slice.py
2. scripts/02_run_preprocess.py
3. scripts/03_build_voyages.py

测试文件：

1. tests/test_imports.py
2. tests/test_config_loading.py
3. tests/test_schema_validation.py
4. tests/test_archive_reader.py
5. tests/test_region_extractor.py
6. tests/test_field_cleaning.py
7. tests/test_segmentation.py

这 53 个文件够了。第一阶段绝不再多。

------

## 三、每个文件到底应该写什么

下面按文件逐个定死。

------

### 1. README.md

职责不是写论文综述，而是写“工程入口说明”。

必须包含 8 个部分：

1. 项目名称
   建议固定为：RSTPM-AIS-Project
2. 项目目标
   一句话说明：基于论文 CDDTW + RSTPM 路线，构建可离线训练、可在线推理、支持多分叉河段的 AIS 船舶轨迹预测系统。
3. 数据集概览
   写明：
   数据是按日 ZIP；
   时间覆盖 2023-01-01 至 2024-12-31；
   CSV 17 列；
   总量巨大；
   必须先做区域裁剪与流式处理。
4. 方法主线
   简要写：
   预处理 → CDDTW → 按簇 LSTM/RSTPM → 在线判簇预测 → 多分叉候选路径判定。
5. 当前开发阶段
   明确说明：
   第一阶段仅生成项目骨架，不实现完整算法。
6. 目录说明
   解释 configs、src、scripts、artifacts、tests 分别做什么。
7. 开发约束
   写入：
   不可硬编码参数；
   不可跳过 artifact 落盘；
   不可跨层乱调；
   不可在 notebook 中承载主流程。
8. 下一阶段计划
   说明第二阶段才进入聚类和模型模块。

------

### 2. pyproject.toml

职责：定义工程包和基础工具配置。

这一阶段只需要：

1. 包名
2. Python 版本
3. 基础依赖声明
4. pytest 配置
5. black/ruff 或基础格式化配置

不要在这里加入太多训练依赖细节，保持最小可启动。

------

### 3. requirements.txt

第一阶段只放最必要依赖：

1. pandas
2. numpy
3. pydantic 或 dataclasses 相关支持
4. pyarrow
5. pyyaml
6. pytest
7. shapely
8. scikit-learn
9. tqdm

这里先放 `scikit-learn` 是因为后续一定会用 Ball-Tree / DBSCAN 包装。论文聚类链里 Ball-Tree 优化 DBSCAN 是核心组件。

------

### 4. .gitignore

必须覆盖：

1. **pycache**
2. .pytest_cache
3. .venv
4. logs
5. artifacts
6. notebooks output
7. 临时 ZIP 解压目录
8. 大型 parquet/csv 中间文件

------

### 5. .env.example

只定义环境变量名，不放真实路径。

至少包含：

PROJECT_ROOT
DATASET_ROOT
ARTIFACT_ROOT
LOG_LEVEL
NUM_WORKERS

------

## 四、配置文件逐个模板要求

------

### 6. configs/base.yaml

必须有这些键：

project_name
project_version
random_seed
timezone
log_level
artifact_root
temp_root
num_workers
chunk_size
default_crs
local_projection_epsg
cache_enabled

说明：
`chunk_size` 不能缺；
`artifact_root` 不能缺；
`local_projection_epsg` 不能缺，因为后续局部欧氏距离、中心线偏差、DTW 距离都应在投影空间完成更稳妥。论文中 DTW 点间距离语义是欧氏距离。

------

### 7. configs/dataset.yaml

必须有这些键：

dataset_root
archive_pattern
inner_csv_pattern
date_start
date_end
compression
encoding
columns_raw
columns_required
timestamp_column
mmsi_column
lat_column
lon_column
sog_column
cog_column
heading_column
status_column
vessel_type_column
length_column
width_column
draft_column
cargo_column
transceiver_class_column

这里 `columns_raw` 必须直接对应你的 17 列原始字段。

------

### 8. configs/regions.yaml

至少允许多个 region 条目，每个 region 必须有：

region_id
region_name
region_type
bbox_min_lon
bbox_min_lat
bbox_max_lon
bbox_max_lat
is_multifork
channel_centerline_path
fork_graph_path
notes

之所以一开始就必须支持多个 region，是因为论文本来就在两个不同类型河段上验证：武汉非分叉河段与浙江多分叉河段。

------

### 9. configs/preprocess.yaml

必须有：

invalid_heading_values
invalid_cog_values
max_reasonable_sog
max_jump_speed_factor
stay_radius_m
stay_min_duration_sec
voyage_max_gap_sec
min_trajectory_points
resample_interval_sec
normalize_strategy
deduplicate_policy
drop_stationary_segments
heading_unwrap_enabled

这里至少应把 `Heading=511` 和 `COG=360.0` 放进默认不可用值。

------

### 10. configs/clustering.yaml

必须有：

balltree_leaf_size
dbscan_r_candidates
dbscan_minp_candidates
default_dbscan_r
default_dbscan_minp
dtw_refine_threshold_policy
feature_merge_threshold_policy
reverse_direction_merge
cluster_min_size

这里默认值应预置：
default_dbscan_minp = 5
default_dbscan_r = 0.001

因为论文在浙江案例里就是这么定的。

------

### 11. configs/model.yaml

必须有：

input_features
target_features
batch_size_default
epochs_default
learning_rate_default
dropout_default
hidden_units_candidates
step_size_candidates
loss_type
optimizer
early_stopping_patience
sinuosity_lookup_table

这里 batch size 默认应该设为 128，因为论文在参数实验里选出的平衡值就是 128。

------

### 12. configs/inference.yaml

必须有：

buffer_max_points
cluster_match_topk
prediction_horizon_steps
branch_candidate_topk
branch_prior_weight
centerline_deviation_weight
unknown_cluster_threshold
online_preprocess_light_mode

------

### 13. configs/eval.yaml

必须有：

position_metric
speed_metric
heading_metric
baseline_models
max_eval_horizon_minutes
report_output_formats
cluster_metric

------

## 五、数据契约文件怎么写

------

### 14. data_contracts/raw_schema.md

职责：把原始 AIS 数据写成“规范说明”。

必须逐列解释：

MMSI
BaseDateTime
LAT
LON
SOG
COG
Heading
VesselName
IMO
CallSign
VesselType
Status
Length
Width
Draft
Cargo
TransceiverClass

并且特别写明：
`Heading=511` 表示不可用；
`COG=360.0` 表示不可用；
A/B 类收发器采样频率不同。

------

### 15. data_contracts/normalized_schema.md

职责：定义项目内部标准字段。

建议字段名统一成：

mmsi
timestamp
lat
lon
sog
cog
heading
status
vessel_type
length
width
draft
cargo
transceiver_class
region_id
quality_flags
source_file

并解释哪些来自原始字段，哪些是新增字段。

------

### 16. data_contracts/artifact_spec.md

职责：定义 artifact 目录里的每一类文件是什么。

必须覆盖：

region_slices
clean_points
voyages
resampled_trajectories
clusters
feature_trajectories
scalers
datasets
models
evaluation

每一类都要写清：

输入来源
输出格式
分区字段
版本策略
命名规则

------

### 17. data_contracts/online_payload.md

职责：定义在线服务的输入输出协议。

必须写：

实时输入 payload 字段
在线缓存字段
预测输出字段
多分叉候选分支字段
最终路径判定字段

------

## 六、领域对象文件：第一阶段必须完整写出来

------

### 18. src/rstpm/**init**.py

只做包版本号和顶层导出，不写业务逻辑。

------

### 19. src/rstpm/domain/**init**.py

导出所有核心 schema 和 enum。

------

### 20. src/rstpm/domain/constants.py

必须定义常量：

INVALID_HEADING_VALUES
INVALID_COG_VALUES
DEFAULT_BATCH_SIZE
DEFAULT_DBSCAN_MINP
DEFAULT_DBSCAN_R
DEFAULT_STAY_MIN_DURATION_SEC
DEFAULT_STATE_FEATURES

其中默认状态特征必须固定为：

LON
LAT
SOG
COG

因为论文的 RSTPM 输入状态就是这四个量。

------

### 21. src/rstpm/domain/enums.py

必须定义枚举：

RegionTypeEnum
TrajectorySplitReasonEnum
ModelTypeEnum
ArtifactTypeEnum
PredictionModeEnum
BranchDecisionModeEnum

------

### 22. src/rstpm/domain/schemas.py

这是第一阶段最重要的一个文件，必须完整写出来。

必须定义这些类：

RawAISRecord
NormalizedAISRecord
TrajectoryPoint
VoyageTrajectory
ClusterProfile
FeatureTrajectory
ScalerBundle
WindowSample
ModelBundle
PredictionContext
BranchCandidate
PredictionResult

每个类都必须至少具备：

字段定义
字段类型
默认值
必要的校验
最小的 `from_dict` / `to_dict` 能力

这一阶段不要给这些类加复杂方法，只做“结构定义”。

------

## 七、I/O 层第一阶段必须写到什么程度

------

### 23. src/rstpm/io/**init**.py

只导出子模块。

------

### 24. src/rstpm/io/archive_reader.py

第一阶段必须实现到“真的能读”。

必须有函数：

list_archives(dataset_root, date_start, date_end)
resolve_inner_csv_name(zip_path)
iter_rows_from_zip(zip_path, usecols=None, chunksize=None)
load_day_dataframe(zip_path, usecols=None, chunksize=None)

这一层不能是空壳，因为你后面所有测试都要依赖它。你的数据集结构就是每天一个 ZIP，里面一个同名 CSV。

注意：
这里只负责读，不负责语义清洗。

------

### 25. src/rstpm/io/raw_loader.py

第一阶段实现到“字段标准化”。

必须有函数：

select_required_columns(df)
rename_raw_columns(df)
coerce_raw_dtypes(df)
load_and_standardize_day(zip_path, config)

这里不要做异常过滤，只做：
字段选取
重命名
时间戳转 datetime
基础 dtype 转换

------

### 26. src/rstpm/io/region_extractor.py

第一阶段必须实现到“能够按 bbox 切片”。

必须有函数：

filter_by_bbox(df, bbox)
assign_region_id(df, region_defs)
extract_region_day(zip_path, region_id, config)
extract_region_range(region_id, date_range, config)

这里先只支持 bbox，不要一开始就上复杂 polygon。

------

### 27. src/rstpm/io/artifact_store.py

第一阶段实现到“支持 dataframe/json 落盘”。

必须有函数：

save_dataframe_artifact(name, df, partition_keys=None)
load_dataframe_artifact(name, filters=None)
save_json_artifact(name, obj)
load_json_artifact(name)

这一阶段先不处理模型文件。

------

## 八、预处理层第一阶段必须写到什么程度

论文明确规定了预处理顺序是：噪声过滤、停留点检测与删除、航迹提取、缺失处理、归一化。这个顺序你不能让后续 AI 打乱。

------

### 28. src/rstpm/preprocess/**init**.py

导出子模块。

------

### 29. src/rstpm/preprocess/field_cleaning.py

第一阶段必须真实现。

必须有函数：

normalize_datetime(df)
normalize_null_markers(df)
replace_invalid_heading(df, invalid_values)
replace_invalid_cog(df, invalid_values)
normalize_status_field(df)

第一阶段这里只做“字段级别”的清洗，不做轨迹级别判断。

------

### 30. src/rstpm/preprocess/quality_filters.py

第一阶段必须真实现。

必须有函数：

filter_invalid_lat_lon(df, bbox=None)
filter_invalid_sog(df, max_sog)
filter_invalid_cog_range(df)
filter_duplicate_records(df)
filter_time_reversal(df)
filter_jump_points(df, speed_factor, projection_cfg)
run_quality_filter_chain(df, config)

跳点过滤哪怕先用简化版，也必须留出独立函数，后续 AI 才能继续替换增强。

------

### 31. src/rstpm/preprocess/stay_points.py

第一阶段可以实现成简化版，但必须成型。

必须有函数：

detect_stay_segments(points, radius_m, min_duration_sec)
remove_stay_segments(df, stay_segments)
mark_stay_points(df, stay_segments)

最少要做到：
同一 MMSI 内，若连续一段时空范围很小且持续超过阈值，则标记为停留段。

论文直接用了“停留超过 30 分钟则过滤”的思路。

------

### 32. src/rstpm/preprocess/preprocess_pipeline.py

第一阶段必须打通。

必须有函数：

preprocess_day_region(zip_path, region_id, config)
preprocess_date_range(region_id, date_range, config)
run_preprocess_pipeline(region_id, config)

这一层的职责是串联前面三个文件。

------

## 九、轨迹层第一阶段必须写到什么程度

------

### 33. src/rstpm/trajectory/**init**.py

导出子模块。

------

### 34. src/rstpm/trajectory/segmentation.py

第一阶段必须真实现。

必须有函数：

group_by_mmsi(df)
split_points_by_gap(points, max_gap_sec)
build_voyages_from_points(df, config)
drop_short_voyages(voyages, min_points)

这里第一阶段先按 MMSI + 时间间隔切航次就够，不必一开始就把状态切分和区域进出切分全部做满。

------

### 35. src/rstpm/trajectory/resampling.py

第一阶段必须成型。

必须有函数：

interpolate_linear_scalar(v0, v1, alpha)
interpolate_circular_angle(a0, a1, alpha)
resample_trajectory(traj, interval_sec)
resample_voyages(voyages, config)

这里要注意角度插值不能简单线性穿越 0/360 边界，必须预留圆周角插值函数。

------

### 36. src/rstpm/trajectory/geometry.py

第一阶段必须实现基础几何。

必须有函数：

haversine_distance(p1, p2)
euclidean_distance_xy(p1, p2)
trajectory_length(points)
extract_start_end(traj)

------

### 37. src/rstpm/trajectory/validators.py

第一阶段先实现最简单的校验。

必须有函数：

validate_time_monotonic(traj)
validate_uniform_spacing(traj, interval_sec)
validate_min_information(traj)

------

## 十、流水线和工具层第一阶段怎么做

------

### 38. src/rstpm/pipelines/**init**.py

只导出入口。

------

### 39. src/rstpm/pipelines/offline_pipeline.py

这一阶段只写“编排骨架”，不写全部逻辑。

必须有函数：

run_region_slice_stage(...)
run_preprocess_stage(...)
run_voyage_stage(...)
run_offline_pipeline(...)

第一阶段这个 pipeline 只需要覆盖：

读取
区域裁剪
预处理
航次构建
落盘

先不要把聚类和训练接进来。

------

### 40. src/rstpm/utils/**init**.py

导出工具函数。

------

### 41. src/rstpm/utils/logging_utils.py

必须实现：

get_logger(name)
setup_logging(config)

------

### 42. src/rstpm/utils/time_utils.py

必须实现：

parse_date_range(...)
iter_dates(...)
floor_timestamp(...)
ceil_timestamp(...)

------

### 43. src/rstpm/utils/io_utils.py

必须实现：

ensure_dir(path)
safe_write_json(path, obj)
safe_read_json(path)
resolve_path_from_env_or_config(...)

------

## 十一、第一阶段脚本文件怎么写

------

### 44. scripts/01_build_region_slice.py

职责：
从原始日级 ZIP 中按 region 提取切片数据。

必须参数化：
region_id
date_start
date_end
config path

输出：
artifacts/region_slices/

------

### 45. scripts/02_run_preprocess.py

职责：
对研究区切片执行字段清洗、异常过滤、停留段删除。

输出：
artifacts/clean_points/

------

### 46. scripts/03_build_voyages.py

职责：
将 clean points 切成航次，并重采样。

输出：
artifacts/voyages/
artifacts/resampled_trajectories/

------

## 十二、测试文件第一阶段怎么写

第一阶段测试的目标不是测算法精度，而是测“工程骨架没有坏”。

------

### 47. tests/test_imports.py

必须检查：
所有第一阶段模块都能 import，不报错。

------

### 48. tests/test_config_loading.py

必须检查：
所有 yaml 都能被加载；
关键字段存在；
字段类型符合预期。

------

### 49. tests/test_schema_validation.py

必须检查：
RawAISRecord 等核心对象能构造；
字段校验能触发；
非法值会报合理错误。

------

### 50. tests/test_archive_reader.py

必须检查：
能枚举 ZIP；
能识别内部 CSV；
能读出表头；
分块读取可工作。

------

### 51. tests/test_region_extractor.py

必须检查：
bbox 裁剪逻辑正确；
裁剪后结果仍保留关键列。

------

### 52. tests/test_field_cleaning.py

必须检查：
`Heading=511` 被识别成无效；
`COG=360.0` 被识别成无效；
时间戳成功转成 datetime。

------

### 53. tests/test_segmentation.py

必须检查：
同一 MMSI 按 gap 能分成多条航次；
过短航次会被丢弃。

------

## 十三、第一阶段交付标准

后续你让 AI 真开始干时，第一轮必须达到下面这些验收条件，没达标就不能进入下一阶段。

### 结构验收

1. 上面列出的文件全部存在。
2. `pytest` 能启动。
3. 所有第一阶段模块均可 import。
4. configs 可被加载。
5. README 说清当前阶段边界。

### 数据验收

1. 能对给定日期范围枚举 ZIP。
2. 能从 ZIP 中读出 CSV。
3. 能只读取所需列。
4. 能按 region bbox 做切片。
5. 能识别无效 Heading / COG 编码。

### 流程验收

1. 能跑通：
   原始 ZIP → region_slices → clean_points → voyages → resampled_trajectories
2. 每一步都有 artifact 落盘。
3. 每一步都不覆盖原始数据。
4. 所有路径都来自配置，而非硬编码。

### 代码验收

1. 每个函数有 docstring。
2. 每个函数有 type hint。
3. 不允许一个文件承担多个层级职责。
4. 不允许 notebook 作为主流程。
5. 不允许算法未实现时返回伪结果；该占位就占位。

------

## 十四、这一阶段后，第二阶段再干什么

第一阶段结束后，第二阶段才开始做：

1. CDDTW 全层
2. Ball-Tree + DBSCAN 参数扫描
3. 改进 DTW
4. 特征轨迹提取
5. 特征轨迹合并
6. cluster profiles 产物
7. 每簇归一化器
8. 滑动窗口样本集

这一步必须忠实跟着论文的聚类逻辑走：
起终点粗聚类 → 簇内改进 DTW 细分 → 特征轨迹提取 → 特征轨迹级别相似性合并。

第三阶段才进入：

1. RSTPM LSTM
2. GRU baseline
3. 按弯曲系数初始化参数
4. 批量训练
5. 评估与对照

第四阶段才进入：

1. 在线缓冲
2. 实时判簇
3. 多步滚动预测
4. 多分叉候选路径
5. 历史先验 + 中心线偏差联合判定

论文多分叉部分明确说明，临近分叉时必须同时预测多个可达分支，并结合历史通过概率和相对航道中心线偏差做最终决策。

------

## 十五、现在最适合给工程 AI 的任务指令

你下一轮最合适发给工程 AI 的，不是“实现完整项目”，而是下面这类指令：

请严格按照既定目录和第一阶段文件清单，生成项目空骨架。要求：

1. 创建所有文件；
2. 完成 configs 模板；
3. 完成 domain 中全部 schema/enums/constants；
4. 完成 io、preprocess、trajectory 第一阶段文件的函数签名与最小可运行实现；
5. 完成 scripts/01~03；
6. 完成 tests/47~53；
7. 所有未进入实现阶段的复杂函数使用明确占位，不要伪造逻辑；
8. 不允许改变目录结构和命名；
9. 不允许实现聚类和模型训练逻辑；
10. 最终保证 pytest 基础测试可过。

这才是最稳的开发推进方式。

------

## 十六、这一轮的最终结论

到这一步，你已经不只是有“项目框架”，而是已经有了“第一阶段逐文件施工蓝图”。

现在真正应该做的，不是继续在概念层打转，而是让 AI 严格按这份清单生成第一阶段空骨架工程。只要这一步搭稳，后面的 CDDTW、按簇训练、在线判簇、多分叉分支评分、增量重训，都会变成在既定轨道内填血肉，而不是重造项目。论文主线和你的数据现实都决定了，先把这层骨架搭稳，才是最不容易出纰漏的路径。

下一步最合适的，就是我继续把这 53 个文件再压缩成“逐文件字段与函数签名总表”，也就是每个文件里具体有哪些类、每个类有哪些字段、每个函数有哪些参数名、返回名和 docstring 要点，进一步细化到可以直接复制给工程 AI。