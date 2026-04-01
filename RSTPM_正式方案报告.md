# 基于 MarineCadastre AIS 数据的实时船舶轨迹预测模型（RSTPM）全链路工程实施方案

**文档版本**：v2.0  
**参考论文**：*Construction of a Real-Time Ship Trajectory Prediction Model Based on Ship Automatic Identification System Data*（Xi et al., ISPRS Int. J. Geo-Inf. 2023, 12, 502）  
**研究场景**：Long Beach / 洛杉矶港口（LA/LB Port Complex）主要商船航路  
**目标船型**：货船（VesselType 编码 70–79）与油船（VesselType 编码 80–89）  

---

## 一、项目总则：必须严格遵守的十二条硬约束

以下十二条约束不是建议性原则，而是本工程全生命周期中所有 AI 实现主体必须服从的刚性边界条件。任何偏离这些约束的实现方案，无论技术上多么方便，都应被明确拒绝并回退到约束范围之内。

**约束一：双阶段架构不可混淆。** 整个项目必须严格区分"离线训练阶段"与"在线推理阶段"，二者的数据流、代码路径、产物格式和启动入口必须物理隔离。离线阶段负责历史数据处理、聚类建模、模型训练与评估；在线阶段负责实时 AIS 数据接收、簇匹配、多步预测与结果输出。绝对不允许在在线服务代码中混入训练逻辑，也不允许在训练流程中依赖在线缓冲区的状态。

**约束二：原始数据层只读。** 所有原始 ZIP 归档文件和其内嵌 CSV 均为只读资产，任何处理模块都不得对原始文件执行写入、移动、重命名或删除操作。全部中间产物和最终产物必须写入 `artifacts/` 目录，严格与原始数据物理分离。

**约束三：必须先做区域裁剪，再启动论文主流程。** 本项目的原始数据是全美近海范围的按日全量 AIS 归档，每日记录量达数百万至近千万行，论文研究的是特定地理区域内的船舶运动模式。因此在进入预处理、聚类和训练之前，必须首先完成"研究区域裁剪"（region slice）这一降维步骤，将全量数据减少至目标港口区域内目标船型的有效记录。不先做这一步，后续所有算法流程在工程可行性上均不成立。

**约束四：不可用编码必须在最早阶段统一清洗。** `Heading=511` 在 AIS 协议中表示真航向不可用，`COG=360.0` 表示对地航向不可用，这两个值不是有效的角度读数。若不在数据进入处理管道的最早阶段将其替换为 `NaN` 并标记有效性标志，后续将以系统性噪声污染 DTW 距离计算和 LSTM 模型输入，导致模型行为不可预测。除此之外，`SOG=102.3` 节是 AIS 协议中"航速不可用"的保留编码，同样必须在字段清洗阶段转换为 `NaN`，不得作为合法速度值参与任何计算。

**约束五：预处理顺序不可打乱。** 数据处理步骤的执行顺序是论文技术路线图的组成部分，不可随意调换。强制顺序为：异常值与噪声过滤 → 停泊/停留段识别与删除 → 航次切分 → 线性插值与固定间隔重采样 → 归一化准备。若顺序颠倒（例如先插值再删停留段），将导致停泊期间的静止点被插值填补，从而混入正常航行轨迹，破坏聚类和训练数据的语义完整性。

**约束六：聚类必须保留 CDDTW 的完整分层结构。** 不允许将聚类步骤简化为"只做一次 DBSCAN"或"只做一次 DTW 全对全聚类"。必须严格实现论文提出的 CDDTW 四阶分层结构：以 Ball-Tree 优化的 DBSCAN 对起终点进行粗聚类（OD Clustering）；在粗簇内以改进 DTW 算法进行相似度细分（Refinement）；从每个细分簇中提取特征轨迹（Feature Trajectory Extraction）；在特征轨迹层面再进行跨簇相似性合并（Feature-Level Merge）。论文在浙江数据集上的对照实验已证明，完整的 CDDTW 在七个代表性聚类的簇内距离上均优于或持平 DTW、HDBSCAN 和 OPTICS，其合并反向轨迹的能力是单纯 DBSCAN 无法复现的。

**约束七：每个轨迹簇训练一套独立模型。** 不允许为所有轨迹簇训练一个统一的全局 LSTM 模型。论文的核心贡献之一正是"按簇建模"的思路：不同航路的运动模式存在本质差异（弯曲系数不同、速度分布不同、分叉选择不同），混合训练必然使模型丧失对各航路精细特征的拟合能力。每个最终簇必须拥有独立的 `StandardScaler`（或等效归一化器）、独立的 LSTM 模型权重文件和独立的元数据记录。

**约束八：在线推理必须先判簇，再调用对应模型。** 在线预测流程的第一步是将当前船舶的实时轨迹窗口与离线建立的聚类特征库进行匹配，确定其所属簇（top-k 候选），然后调用该簇专属的归一化器和模型进行预测。绝对不允许在在线阶段跳过判簇步骤，直接用某个固定模型输出预测结果，或对所有模型的输出取平均。

**约束九：多分叉航路必须支持多候选分支并行预测。** 在研究区内存在航路分叉的位置，系统在船舶尚未抵达分叉点时，必须同时对所有可达分支发起并行轨迹预测，并结合历史先验概率与相对航道中心线偏差进行综合评分，最终给出分支判定结论。论文在多分叉实验中明确展示了这一机制：当候选模型 6 的预测在 2 分钟时偏离航道中心线超过 10 米，而候选模型 1 的预测误差小于 10 米时，系统据此判定船舶将进入模型 1 所代表的分支。

**约束十：系统必须支持离线重聚类、重训练和在线模型热更新的完整闭环。** 论文明确指出模型应持续接收更新的船位数据并用于持续优化。因此工程设计必须从一开始就预留"增量处理→重聚类→重训练→版本切换"的完整接口，即使初始版本中重训练逻辑为占位实现（`NotImplementedError`），其接口设计和产物路径体系也必须从框架阶段起就建立完善，不得事后补救。

**约束十一：所有关键参数必须通过配置文件管理。** 任何阈值（异常速度上限、停留时间阈值、DTW 相似度阈值等）、路径、研究区边界、模型超参数（batch size、hidden size、step size、dropout 率）均不得硬编码在源代码中。所有可调参数必须集中在 `configs/` 目录下对应的 YAML 文件中定义，代码只负责读取，不负责定义数值。

**约束十二：所有中间产物必须可追溯、可重建、可版本化。** 从原始 ZIP 到最终模型权重，每一个中间产物都必须有明确的存储路径、格式说明和元数据清单（`manifest.json`）。后续任何轮次的 AI 实现必须能够根据清单准确定位：某一步骤的输入文件是什么、输出文件在哪里、文件格式是什么、该文件由哪个脚本的哪次运行产生。这是多轮开发和协作调试的基本前提。

---

## 二、数据集说明：MarineCadastre AIS 数据集（2023–2024）

### 2.1 数据集来源与权威性背景

本项目使用的数据集来源于美国国家海洋和大气管理局（NOAA）下设的 MarineCadastre 平台，该平台汇聚了由美国海岸警卫队（USCG）接收的全美近海船舶自动识别系统（Automatic Identification System, AIS）广播数据，覆盖大西洋沿岸、太平洋沿岸、墨西哥湾、五大湖及阿拉斯加近岸等水域，是北美地区公开的覆盖范围最广、时间连续性最高的历史 AIS 数据集之一。该平台发布的数据已经过接收站整合、时间校正和基本格式标准化处理，以日为粒度打包分发，是学术研究和海事分析领域广泛使用的权威开放数据源。

### 2.2 数据集时间覆盖与规模

本项目所用数据集时间覆盖自 **2023 年 1 月 1 日**至 **2024 年 12 月 31 日**，共计两个完整自然年，731 个日历天，每日一个 ZIP 压缩归档文件，命名规则为 `AIS_YYYY_MM_DD.zip`，内嵌同名 CSV 文件。

从实测文件目录来看，全量 ZIP 归档总体积约为 **243.8 GB**（约合 227 GB 二进制），单日文件大小在约 177 MB 至 421 MB 之间波动。最小日文件为 `AIS_2023_10_29.zip`（约 177 MB），最大日文件为 `AIS_2024_08_25.zip`（约 421 MB）。根据 AIS CSV 文本数据典型的压缩比（约 5:1 至 7:1）推算，全量解压后原始 CSV 总体积在 **1.1 TB 至 1.6 TB** 之间。

从已知样本行数来看，单日记录量范围约为 457 万行至 900 万行：2023 年 1 月 1 日为 815.7 万行，2024 年 7 月 1 日为 899.9 万行，2024 年 12 月 31 日为 758.9 万行。单日记录量峰谷比超过 1:2，季节性规律显著，北美夏季（7–8 月）的航运活动强度明显高于冬季，这一规律对训练集与测试集的时序划分策略具有直接影响。

数据集的获取并非一次性完成，根据文件修改时间可识别出至少四个批次：2023 年全年数据的绝大部分于 2024 年 2 月 23 日完成下载；少数 2023 年春季文件于 2024 年 11 月 7 日重新获取（可能为修订版本）；2024 年第三季度（7 月至 9 月底）于 2024 年 11 月 28 日下载；2024 年第四季度（10 月至 12 月）于 2025 年 2 月 26 日下载。这一分批获取的事实意味着不同日期的文件可能源自 MarineCadastre 在不同时间点发布的数据版本，存在接收站覆盖策略、去重逻辑或数据修订方面的细微差异，在数据健康度扫描阶段应予以记录和关注。

### 2.3 CSV 字段结构

每个 ZIP 内嵌的 CSV 文件包含统一的 17 列字段，表头格式如下：

```
MMSI, BaseDateTime, LAT, LON, SOG, COG, Heading, VesselName, IMO,
CallSign, VesselType, Status, Length, Width, Draft, Cargo, TransceiverClass
```

各字段的语义定义如下。`MMSI`（Maritime Mobile Service Identity）是船舶在 AIS 系统中的唯一数字标识符，全球唯一，本项目以该字段区分不同船舶及其历史轨迹序列。`BaseDateTime` 是 AIS 消息的广播时间戳，格式为 ISO 8601 日期时间字符串，时区通常为 UTC，是时序处理的核心索引字段。`LAT` 和 `LON` 分别为 WGS84 大地坐标系下的纬度和经度，单位为十进制度，是轨迹空间定位的基础。`SOG`（Speed Over Ground）为对地航速，单位为节（knots），反映船舶相对于地面的实际运动速度。`COG`（Course Over Ground）为对地航向，单位为度（0–359.9），反映船舶实际运动方向。`Heading` 为船首真航向（True Heading），单位为度（0–359），反映船头朝向而非实际运动方向，当设备不可用时取值 511，须特殊处理。`VesselName`、`IMO`、`CallSign` 为船舶静态识别信息，在本项目中不作为模型输入特征，仅用于辅助核查。`VesselType` 是船舶类型编码，本项目仅保留货船（70–79）和油船（80–89）两类。`Status` 为航行状态编码，典型取值包括 0（机动航行中）、1（锚泊）、3（机动能力受限）、5（系泊靠岸）等，在港口场景中具有丰富的语义，用于辅助停留段识别。`Length`、`Width`、`Draft` 分别为船长（米）、船宽（米）、吃水（米），为静态尺度信息，不参与 LSTM 建模，但可用于分析航路差异。`Cargo` 为货物类型编码。`TransceiverClass` 为 AIS 设备类型（A 类或 B 类），对记录频率有影响，A 类设备每 2–10 秒发送一次，B 类每 30 秒一次，本项目目标船型理论上均为 A 类设备。

### 2.4 本项目的研究区域与船型筛选策略

本项目的地理研究范围聚焦于 Long Beach 港口与洛杉矶港口组成的 LA/LB 港口综合体（San Pedro Bay 及其附近近海水域），这是全美最繁忙的集装箱港口之一，同时也是重要的油品进出口枢纽，货船与油轮航运密度高，航路模式相对固定且具有典型的多航道特征，非常适合验证 RSTPM 的轨迹预测方法论。

研究区的近似地理边界为：经度范围 118.1°W 至 117.9°W（即 -118.1 至 -117.9），纬度范围 33.55°N 至 33.85°N。该边界围合的近海水域面积约覆盖从外港锚地（主要分布在圣卡塔利纳岛东侧）到主航道入口（Angel's Gate Lighthouse 附近）再到深水泊位（码头内侧）的完整进出港航路弧段。研究区边界参数将集中写入 `configs/regions.yaml`，后续可在不修改代码的情况下调整。

船型筛选范围为：货船（`VesselType` 编码 70–79，涵盖一般货船 70、散装干货船 71、集装箱船 79 等）和油船（`VesselType` 编码 80–89，涵盖油船 80、液化天然气船 84、液化石油气船 85 等）。这两类船型均属于国际公约强制装备 A 类 AIS 设备的船舶，数据报告频率较高，轨迹密度适合支持高精度建模。渔船、游艇、拖船、海工船等非主流商船类型暂不纳入本期研究范围。

### 2.5 本数据集与论文原始数据集的差异及方法论适配

论文使用的两个研究区均为中国内河水系：一是武汉段长江中游的树枝状河系非分叉河段（约 8,538,423 条原始记录），二是浙江省北部网状河系部分多分叉河段（约 1,850,761 条原始记录）。本项目数据集在以下维度上与论文存在系统性差异，这些差异直接影响方法论的适配策略，须逐项说明。

**差异一：水域环境从内河转为近海港口。** 论文研究的长江武汉段和浙江运河系统属于封闭或半封闭内河，河道走向受地形约束强，船舶自由度低，AIS 覆盖连续性好，记录频率稳定。本项目研究的 LA/LB 港口近海水域属于开放性近海环境，AIS 信号受岸上建筑遮挡、海上多路径干扰等因素影响，信号间隙更为常见；同时，船舶从外港锚地到靠泊码头的进港过程中，可能穿越多个海上交通分隔带（Traffic Separation Scheme, TSS），航路选择的自由度高于内河。针对这一差异，预处理阶段的异常跳点过滤阈值（特别是最大合理对地速度上限）须针对海上大型商船特性进行专项标定，而非直接沿用论文的内河参数；停留段识别的时间阈值同样需要适配港口等泊场景（大型货轮在外港锚地可能停驻数天）。

**差异二：研究区提取方式不同。** 论文直接以长江武汉段和浙江运河段的原始 AIS 数据库为起点，不需要从全量数据中进行地理裁剪。本项目数据集是全美近海范围的按日全量归档，LA/LB 港口区域在其中占比极小（估算约 0.1%–0.3%），必须首先完成区域裁剪（region slice）才能降至可处理的数据量级。这是本项目与论文方法论在工程层面的最大结构性差异，并不改变核心算法逻辑，但决定了必须在主流程之前设立一个专用的地理过滤步骤。

**差异三：船型同质性更高，有助于提升聚类质量。** 论文数据集包含长江内河各类船型（客轮、货船、渔船、拖船等混合），而本项目通过 VesselType 编码筛选，将研究范围限定为货船（70–79）和油船（80–89）两类大型商船，船型构成更为同质。这一策略在聚类层面有积极影响：由于两类船型的物理特性（长度、吃水、最大航速）相近，其轨迹模式的内在相似性较高，DBSCAN 的起终点粗聚类和 DTW 细分都更容易产生语义清晰的紧凑簇，簇内距离预计将优于混合船型场景。但也需要注意：货船（含集装箱船）与油船在进出港时序、靠泊泊位分布和速度剖面上存在系统性差异，部分航路簇可能自然形成以船型为主要区分维度的聚类，这是正常的聚类结果，不应被视为问题。

**差异四：航路类型从树枝状/网状内河转为港口进出港航路。** 论文在非分叉河段研究了河道弯曲系数（sinuosity）对模型参数的影响，在多分叉网状河系研究了分叉选择的并行预测问题。LA/LB 港口的航路结构与之有所不同：主航道（Main Channel）相对笔直，弯曲系数接近 1，对应论文表 5 中弯曲系数约 1.017 的情形（推荐 hidden 88、step 14）；但外港至内港的过渡区域存在导向性浮标系统形成的"软分叉"结构（船舶须在不同泊位区之间做航向选择），功能上等同于论文的多分叉河段。因此，论文的弯曲系数参数先验表（Table 5）可直接作为本项目 `configs/model.yaml` 中 `sinuosity_priors` 的初始经验值，待实际数据拟合后再进行调整。多分叉分支评分机制（历史先验概率 + 航道中心线偏差）与论文方法论完全一致，在港口场景中同样适用。

**差异五：AIS 数据编码规范略有不同。** MarineCadastre 数据集的字段命名（`BaseDateTime`、`SOG`、`COG` 等）与论文的中文内河数据在格式上存在差异，但语义完全对应，已通过 `io/raw_loader.py` 中的字段重命名映射（`raw_column_map`）统一转换为项目内部规范字段名，后续所有处理模块均操作规范化后的字段，不受原始命名差异影响。MarineCadastre 数据集还存在 `SOG=102.3` 这一"速度不可用"保留编码，以及 `Draft` 字段可能出现的分米/米单位混用问题，这两点在论文的中国内河 AIS 数据中并无对应描述，须作为本数据集的专项清洗规则单独处理，并写入 `preprocess/field_cleaning.py` 中的独立函数（`normalize_invalid_sog` 和 `normalize_draft_unit`）。

**差异六：数据时间跨度更长，有利于训练集与测试集的严格时序划分。** 论文并未在方法章节详细描述训练集与测试集的时间划分策略，本项目拥有两个完整自然年的连续数据，具备更严格的时序评估条件：以 2023 年全年作为训练集，2024 年全年作为验证与测试集，可以完全消除时序泄露，并验证模型在跨年度场景中的泛化能力，这是对论文方法的重要工程扩展。

---

## 三、工程架构设计

### 3.1 双阶段架构的边界定义与数据流

本工程的整体架构遵循"离线训练—在线推理"严格双阶段划分原则，两个阶段的边界由 `artifacts/model_registry/registry.json` 这一版本化产物清单文件维系。

**离线阶段**接受只读日 ZIP 归档作为唯一输入，经过区域裁剪（Region Slice）、点级预处理（Clean Points）、航次构建（Voyage Trajectories）、插值重采样（Resampled Trajectories）、CDDTW 聚类（Cluster Library）、样本构造与归一化（Datasets + Scalers）、模型训练（Model Bundles）和评估（Evaluation Reports）等八个主要阶段，产出落盘于 `artifacts/` 目录下各分区路径的持久化中间产物和最终产物。离线阶段的完整流程通过 `scripts/` 下编号 00–12 的脚本序列显式管理，每个脚本对应一个离散的处理阶段，具有明确的输入路径、输出路径和 `manifest.json` 记录。

**在线阶段**加载已完成的 `registry.json`、各簇 `scaler`（归一化器）和 `checkpoint`（模型权重），建立实时 AIS 数据流的接收缓冲区；对到来的每条 AIS 记录按 MMSI 维护时序窗口；当窗口积累至设定长度后，执行簇匹配（top-k DTW 判断）、归一化变换、单步 LSTM 推理、滚动多步预测和逆归一化，最终输出预测轨迹；在存在分叉节点的航路区域，同时对所有候选分支发起并行预测并执行综合评分。

离线与在线之间唯一合法的数据传递媒介是 `artifacts/` 目录下的持久化文件，不允许通过进程间通信、共享内存或全局变量跨越阶段边界传递任何状态。

### 3.2 项目目录骨架

项目根目录应严格按以下结构组织，不允许在既定目录之外另建平行结构：

```
rstpm_project/
├── README.md
├── pyproject.toml
├── requirements.txt               # 或 environment.yml
├── .cursorrules                   # AI 实现规则约束文件
│
├── configs/                       # 唯一权威参数中心
│   ├── base.yaml
│   ├── dataset.yaml
│   ├── regions.yaml
│   ├── preprocess.yaml
│   ├── clustering.yaml
│   ├── model.yaml
│   ├── training.yaml
│   ├── inference.yaml
│   ├── eval.yaml
│   └── pipeline/
│       ├── offline_full.yaml
│       └── online_service.yaml
│
├── data_contracts/                # 数据形状说明文档（非可执行）
│   ├── raw_schema.md
│   ├── normalized_schema.md
│   ├── artifact_spec.md
│   └── online_payload.md
│
├── src/
│   └── rstpm/
│       ├── __init__.py
│       ├── domain/               # 枚举、常量、核心数据对象
│       ├── io/                   # 读写、裁剪、归档
│       ├── preprocess/           # 字段清洗、质量过滤、停留检测
│       ├── trajectory/           # 航次切分、重采样、几何计算
│       ├── clustering/           # CDDTW 全链
│       ├── features/             # 弯曲系数、航道图、历史先验
│       ├── datasets/             # 滑窗、归一化、数据集划分
│       ├── models/               # LSTM、GRU 模型定义
│       ├── training/             # 训练循环、超参搜索、回调
│       ├── inference/            # 在线缓冲、判簇、滚动预测
│       ├── routing/              # 多分叉候选分支与评分
│       ├── evaluation/           # 指标计算、基线对照
│       ├── pipelines/            # 离线/在线/重训编排
│       └── utils/                # 时间、地理、IO、日志工具
│
├── scripts/                       # CLI 执行入口（编号顺序）
│   ├── 00_archive_health_check.py
│   ├── 01_build_region_slice.py
│   ├── 02_preprocess_clean_points.py
│   ├── 03_build_voyages.py
│   ├── 04_run_cddtw_clustering.py
│   ├── 05_build_cluster_datasets.py
│   ├── 06_train_rstpm_models.py
│   ├── 07_train_gru_baseline.py
│   ├── 08_evaluate_models.py
│   ├── 09_build_channel_graph.py
│   ├── 10_simulate_online_prediction.py
│   ├── 11_run_online_service.py
│   └── 12_incremental_retrain.py
│
├── artifacts/                     # 中间产物与最终产物（不提交大文件）
│   ├── meta/
│   │   ├── archive_manifest.json
│   │   └── archive_health_report.csv
│   ├── region_slices/
│   ├── clean_points/
│   ├── voyages/
│   ├── resampled_trajectories/
│   ├── clusters/
│   ├── feature_trajectories/
│   ├── cluster_eval/
│   ├── scalers/
│   ├── datasets/
│   ├── models/
│   │   ├── rstpm/
│   │   └── gru/
│   ├── model_registry/
│   ├── evaluation/
│   ├── channel_graph/
│   └── reports/
│
├── tests/                         # 单元测试与契约测试
├── notebooks/                     # 探索性分析（不含业务逻辑）
├── docs/                          # 不可变规范文档
│   ├── RSTPM_IMMUTABLE_SPEC.md
│   └── PROJECT_NON_NEGOTIABLES.md
└── logs/                          # 运行日志
```

### 3.3 中间产物分区约定

所有中间产物按 `artifacts/{stage}/{region_id}/{YYYY-MM-DD}/` 的层级路径组织，其中 `region_id` 为研究区标识符（本项目主区域标识为 `la_lb_port`），`YYYY-MM-DD` 为处理对应的数据日期。每个分区目录内必须包含 `manifest.json` 文件，记录该分区的产物清单、行数统计、处理时间戳和输入文件哈希摘要。

---

## 四、配置层详细设计

### 4.1 `configs/base.yaml`

职责：全局公共配置，所有其他配置文件中的默认行为在此处约定。

```yaml
project_name: "rstpm_la_lb"
random_seed: 42
timezone: "UTC"
log_level: "INFO"
artifact_root: "artifacts"
temp_root: ".tmp"
num_workers: 4              # 并行处理进程数
chunk_rows: 500000          # ZIP 内 CSV 分块读取行数（可按内存调整）
default_date_format: "%Y-%m-%dT%H:%M:%S"
default_crs: "EPSG:4326"   # WGS84
local_projection_epsg: 32611  # UTM Zone 11N，适用于洛杉矶区域
```

`chunk_rows` 参数是全项目最重要的工程约束参数之一。单日最大 ZIP 文件解压后约 2.8 GB，在 500,000 行分块下每块内存消耗约 80–120 MB（11 列必要字段），整日处理约需 10–18 个分块，满足标准机器（16–32 GB 内存）的运行约束。在 8 GB 内存环境下应调低至 200,000 行。

### 4.2 `configs/dataset.yaml`

职责：定义数据集根目录、归档命名规则、字段映射和分块策略。

```yaml
dataset_root: "/path/to/ais_archives"   # 原始 ZIP 存储根路径（只读）
archive_pattern: "AIS_{YYYY}_{MM}_{DD}.zip"
inner_csv_pattern: "AIS_{YYYY}_{MM}_{DD}.csv"
date_start: "2023-01-01"
date_end: "2024-12-31"
compression: "zip"

# 必读列（usecols），减少 IO 与内存消耗
required_columns:
  - MMSI
  - BaseDateTime
  - LAT
  - LON
  - SOG
  - COG
  - Heading
  - VesselType
  - Status
  - Length
  - Draft

# 可选回溯列（仅在需要时单独加载）
optional_columns:
  - VesselName
  - IMO
  - CallSign
  - Width
  - Cargo
  - TransceiverClass

# 原始列名到内部标准名的映射
raw_column_map:
  MMSI: mmsi
  BaseDateTime: timestamp
  LAT: lat
  LON: lon
  SOG: sog
  COG: cog
  Heading: heading
  VesselType: vessel_type
  Status: status
  Length: length
  Draft: draft
```

`required_columns` 与 `optional_columns` 的区分是工程效率的关键决策。常规处理流程（区域裁剪→预处理→聚类→训练）只需 11 列，其余 6 列仅在特定分析任务中使用，按需回溯读取而非预载。

### 4.3 `configs/regions.yaml`

职责：定义研究区几何边界、类型属性和关联资源路径，支持多研究区扩展。

```yaml
default_region_id: "la_lb_port"

regions:
  la_lb_port:
    region_id: "la_lb_port"
    region_name: "Los Angeles / Long Beach Port Complex"
    region_type: "coastal_port"          # 区分 river / coastal_port
    is_multifork: true                    # 存在多航道分叉点
    bbox:
      lon_min: -118.35
      lon_max: -117.90
      lat_min: 33.55
      lat_max: 33.85
    channel_centerline_path: "artifacts/channel_graph/la_lb_centerlines.geojson"
    fork_graph_path: "artifacts/channel_graph/la_lb_fork_graph.json"
    description: >
      主要覆盖圣佩德罗湾（San Pedro Bay）近海，包含从外港锚地到
      LA 港和 LB 港深水泊位的完整进出港航路弧段。
    vessel_type_filter:
      enabled: true
      include_codes: [70,71,72,73,74,75,76,77,78,79,  # 货船
                      80,81,82,83,84,85,86,87,88,89]  # 油船
```

### 4.4 `configs/preprocess.yaml`

职责：预处理全流程的阈值参数，所有数值均可实验性调整，不得硬编码在源码中。

```yaml
# 不可用编码清洗
invalid_heading_values: [511]         # AIS 协议保留值，表示真航向不可用
invalid_cog_values: [360.0]           # AIS 协议保留值，表示对地航向不可用
invalid_sog_values: [102.3]           # AIS 协议保留值，表示对地航速不可用

# 经纬度合法范围
lat_min: 33.50
lat_max: 33.90
lon_min: -118.40
lon_max: -117.85

# SOG 合法范围（节）
sog_min: 0.0
sog_max: 25.0   # 大型货船最高约 24 节，油轮约 18 节，略留余量

# 跳点过滤（连续三点速度一致性）
jump_filter:
  method: "three_point_velocity_check"   # 非单点阈值截断
  max_implied_speed_knots: 35.0           # 由相邻点位移/时间推算的隐含速度上限

# 重复点去除策略
dedup_policy: "keep_first_per_mmsi_timestamp"

# 停留段识别
stay_detection:
  radius_m: 200                    # 停留空间半径（米）
  min_duration_sec: 1800           # 停留持续时间下限（30 分钟，与论文一致）
  sog_threshold_knots: 0.3         # 辅助判断：SOG 低于此值视为实际静止

# Status 编码的静止语义（辅助停留识别，不作为唯一条件）
stationary_status_codes: [1, 5, 6]  # 锚泊、系泊、搁浅

# 航次切分
voyage_segmentation:
  max_gap_sec: 2400          # 相邻两点时间间隔超过 40 分钟则切分新航次
                              # （港口场景比内河设更大阈值，以容纳信号短暂遮挡）
  min_points_after_resample: 20    # 重采样后有效点数下限
  split_on_region_exit: true       # 船舶离开研究区边界时强制切分

# 插值与重采样
resampling:
  interval_sec: 60            # 统一重采样间隔（1 分钟）
  method: "linear"            # 经纬度和 SOG 线性插值
  heading_interpolation: "circular"   # 航向使用圆周插值（避免 359°→1° 跳变）
  cog_interpolation: "circular"

# Draft 单位归一化
draft_normalization:
  enabled: true
  decimeter_threshold: 30.0    # 若同一 MMSI 超过 30% 记录的 Draft>30，推断为分米单位
```

`max_gap_sec` 设置为 2400 秒（40 分钟）而非论文内河场景的几分钟，是对港口 AIS 信号环境的专项适配：大型岸上建筑可能造成 10–30 分钟信号遮蔽，此时船舶通常处于静止靠泊状态，不应因短暂信号空白而切分出无意义的短轨迹片段。

### 4.5 `configs/clustering.yaml`

职责：CDDTW 聚类全流程参数，包含 OD DBSCAN、改进 DTW、细分策略和合并策略。

```yaml
# Ball-Tree 优化 DBSCAN
od_dbscan:
  eps: 0.001                    # 起终点四维欧氏邻域半径（经纬度度量单位）
  min_samples: 5                # MinPts，与论文浙江案例经验值一致
  metric: "euclidean"
  ball_tree_leaf_size: 40
  # 参数扫描（填入列表启用，空列表=关闭）
  scan_eps_candidates: []       # 例如 [0.0005, 0.001, 0.002, 0.003]
  scan_min_samples_candidates: [] # 例如 [3, 4, 5, 6]

# 改进 DTW 细分
dtw_refinement:
  max_points_per_trajectory: 200   # 轨迹截取上限（超出则均匀采样，加速计算）
  max_trajectories_per_coarse_cluster: 500   # 粗簇内轨迹数上限（超出则随机子采样）
  distance_weights:
    lon: 1.0
    lat: 1.0
    sog: 0.01                   # 速度和航向的量纲权重，抑制其对 DTW 距离的过度影响
    cog: 0.01
  refinement_threshold_quantile: 0.5   # 细分阈值取距离矩阵的第 50 分位数

# 特征轨迹提取
feature_trajectory:
  selection_method: "medoid"    # 选簇内总 DTW 距离最小的轨迹作为代表

# 特征轨迹级合并
feature_merge:
  enabled: true
  merge_threshold_quantile: 0.3
  merge_reverse_direction: true  # 启用反向轨迹合并（处理同一航线的对向行驶）
  reverse_weight: 1.0            # 与反向序列比较时距离的权重

# 数据集划分（决定滑窗样本的 train/val/test 切分）
dataset:
  train_fraction: 0.70
  val_fraction: 0.15
  test_fraction: 0.15
  random_seed: 42
  split_by: "voyage_id"         # 按航次 ID 切分，禁止按随机点切分（防止时序泄漏）
  window_stride: 1              # 滑窗步长（每次向前移动 1 步）
```

### 4.6 `configs/model.yaml`

职责：LSTM 模型结构和训练超参数的默认值与弯曲系数先验表。

```yaml
model_type: "rstpm_lstm"
input_dim: 4                    # (LON, LAT, SOG, COG) 与论文 S(t) 定义完全一致
output_dim: 4

# 默认超参数（在弯曲系数不可用时使用）
default_hidden_size: 128        # 论文实验结论：128 为隐藏层神经元最优权衡值
default_window_length: 12       # 论文实验结论：step=12 时 MSE 最小，准确率 99.9%
default_batch_size: 128         # 论文实验结论：batch_size=128 在训练集和验证集均取得较好平衡
default_dropout: 0.2

# 弯曲系数与超参数的经验先验表（来自论文 Table 5）
# 对于近海港口直线主航道（弯曲系数约 1.0–1.1），参照论文区域 1 参数
sinuosity_priors:
  - sinuosity_max: 1.10
    hidden_size: 88
    window_length: 14
  - sinuosity_max: 1.30
    hidden_size: 108
    window_length: 12
  - sinuosity_max: 1.40
    hidden_size: 128
    window_length: 12
  - sinuosity_max: 1.80
    hidden_size: 168
    window_length: 10
  - sinuosity_max: 999.0
    hidden_size: 188
    window_length: 8
```

弯曲系数先验表直接来自论文表 5 的实验结论，核心规律是：弯曲系数越大，模型需要更短的时间步长（以捕捉方向快速变化）和更多的隐藏神经元（以记忆更复杂的曲线模式）。LA/LB 港口主航道的弯曲系数约为 1.0–1.1，参照论文区域 1 的最优参数（hidden 88, step 14）作为起始点。

### 4.7 `configs/training.yaml`

职责：训练循环的完整参数。

```yaml
epochs: 500
learning_rate: 0.001
optimizer: "adam"
loss: "mse"                     # 与论文一致，使用均方误差函数
early_stopping:
  patience: 30
  monitor: "val_loss"
  restore_best_weights: true
device: "auto"                  # auto: 优先使用 GPU，回退 CPU
checkpoint:
  save_best_only: true
  save_format: "pytorch"        # 或 "keras"，根据实现框架选择
hyperparam_search:
  batch_size_candidates: []     # 填入列表启用网格搜索，例如 [64, 128, 256]
  hidden_size_candidates: []    # 例如 [88, 108, 128, 168, 188]
  window_length_candidates: []  # 例如 [8, 10, 12, 14]
```

### 4.8 `configs/inference.yaml`

职责：在线推理的全部参数。

```yaml
online:
  buffer_max_points: 300        # 每条船在线缓冲区最大历史点数
  top_k_clusters: 3             # 判簇时保留的 top-k 候选簇数量
  default_horizon: 30           # 默认多步预测步数（对应 30 分钟，重采样间隔 1 分钟）
  buffer_expiry_sec: 3600       # 超过 1 小时无更新的 MMSI 缓冲区自动清理

multifork:
  branch_candidate_topk: 3      # 并行预测的最大候选分支数
  score_weights:
    w_prior: 0.6                # 历史先验概率的权重
    w_geom: 0.4                 # 到航道中心线偏差的权重（与论文 Fig.21 逻辑对应）
  decision_threshold_m: 10.0    # 候选分支到中心线偏差超过此值时降低评分
  channel_graph_path: "artifacts/channel_graph/la_lb_fork_graph.json"
  unknown_cluster_threshold: 0.5  # 判簇 DTW 距离超过此阈值时标记为"未知区域"
```

### 4.9 `configs/eval.yaml`

职责：评估指标与对照实验配置。

```yaml
metrics:
  position: "haversine_km"      # 位置误差使用 Haversine 距离（公里）
  speed: "mae_knots"            # 速度误差使用平均绝对误差（节）
  heading: "circular_mae_deg"   # 航向误差使用圆周平均绝对误差（度）
baseline_models: ["gru"]        # 与论文对齐，必须包含 GRU 对照
eval_horizons: [5, 10, 15, 20, 25, 30]   # 评估不同预测步数的误差（分钟）
report_format: ["json", "csv"]
# 数据集时序划分方案（在 eval 配置中固化，不得随意改变）
train_test_split_strategy: "annual"    # 2023年=训练集, 2024年=验证+测试集
train_year: 2023
val_year_months: ["2024-01", "2024-02", "2024-03", "2024-04",
                  "2024-05", "2024-06", "2024-07", "2024-08", "2024-09"]
test_year_months: ["2024-10", "2024-11", "2024-12"]
```

---

## 五、数据契约层详细设计

### 5.1 `data_contracts/raw_schema.md`

该文档以精确的字段定义描述原始 CSV 的结构约束，作为 `io/raw_loader.py` 的权威参考。核心约束包括：原始文件为只读资产，任何处理模块均不得向其写入；`MMSI` 字段类型为整数或字符串（部分记录可能出现非数值 MMSI，须在加载时强制转换或过滤）；`BaseDateTime` 字符串须能被 `pandas.to_datetime` 以 `UTC` 时区解析；`Heading=511` 和 `COG=360.0` 为协议保留值，不得视为有效角度；`SOG=102.3` 为协议保留值，不得视为有效速度。

### 5.2 `data_contracts/normalized_schema.md`

该文档描述项目内部所有处理模块共用的规范化字段标准。关键规定包括：时间戳字段统一为 UTC naive `datetime64[ns]`，列名统一为 `timestamp`；`Heading=511` 对应的规范化字段值为 `NaN`，并附加 `heading_valid: bool` 标志字段；`COG=360.0` 同理；`SOG=102.3` 规范化为 `NaN`，附加 `sog_valid: bool`；坐标字段保留 `lat`、`lon`（WGS84，十进制度）和 `x`、`y`（UTM 投影，米，用于几何计算）；规范状态向量定义为 `(lon, lat, sog, cog)`，与论文公式 S(t)={LON, LAT, SOG, COG} 完全对应；所有下游模块只能操作规范化后的字段名，不得引用原始大写字段名。

### 5.3 `data_contracts/artifact_spec.md`

该文档规定各阶段中间产物的路径规则、文件格式和 `manifest.json` 结构。主要约定如下：

`region_slices` 存储于 `artifacts/region_slices/{region_id}/{YYYY-MM-DD}/slice.parquet`，格式为 Parquet，包含 bbox 裁剪和船型过滤后的规范化记录。

`clean_points` 存储于 `artifacts/clean_points/{region_id}/{YYYY-MM-DD}/points.parquet`，为字段清洗、质量过滤和停留段删除后的点级数据。

`voyages` 存储于 `artifacts/voyages/{region_id}/{YYYY-MM-DD}/voyages.parquet`，每行代表一条完整航次的元数据，轨迹点以列表列存储或以 voyage_id 关联单独的 parquet 点文件。

`resampled_trajectories` 存储于 `artifacts/resampled_trajectories/{region_id}/all_voyages.parquet`（跨日合并后），为插值重采样后的最终轨迹集，可直接用于 CDDTW 聚类。

`clusters` 存储于 `artifacts/clusters/{region_id}/assignments.parquet`，字段包括 voyage_id、mmsi、coarse_cluster_id、fine_cluster_id、cluster_id（最终聚类标签）。

`feature_trajectories` 存储于 `artifacts/feature_trajectories/{region_id}/library.parquet`，每行代表一个最终簇的特征轨迹元数据，包括代表航次 ID、弯曲系数、平均速度等。

`scalers` 存储于 `artifacts/scalers/{region_id}/cluster_{id}.json`，每个最终簇一个 JSON 格式的归一化参数文件。

`datasets` 存储于 `artifacts/datasets/{region_id}/cluster_{id}/`，包含 `train.npz`、`val.npz`、`test.npz`，存储滑窗输入输出张量对。

`models` 存储于 `artifacts/models/rstpm/{region_id}/cluster_{id}/best.pt`（RSTPM）和 `artifacts/models/gru/{region_id}/cluster_{id}/best.pt`（GRU 基线）。

`model_registry/registry.json` 存储于 `artifacts/model_registry/registry.json`，是在线阶段加载所有模型和归一化器的索引文件，格式为 `{cluster_id: {region_id, model_path, scaler_path, feature_traj_path, window_length, hidden_size, version, trained_on}}`。

### 5.4 `data_contracts/online_payload.md`

该文档定义在线阶段的输入 JSON 载荷和输出 JSON 结构，确保在线服务接口的向后兼容性。输入载荷至少包含：`mmsi`、`timestamp`、`lat`、`lon`、`sog`、`cog`、`heading`、`status`。输出载荷包含：`mmsi`、`region_id`、`best_cluster_id`、`predicted_states`（含时间戳、经纬度、SOG、COG 的多步预测序列）、`candidate_branches`（多分叉场景时的候选分支列表及评分）、`chosen_branch`（评分最高的分支 cluster_id）、`generated_at`（预测生成时间）。

---

## 六、领域对象层详细设计（`src/rstpm/domain/`）

### 6.1 `domain/constants.py`

该文件定义全项目共用的常量，所有常量以全大写命名，不得在其他模块中以字面量形式复写。

```python
# AIS 协议不可用编码（必须在字段清洗阶段最先处理）
INVALID_HEADING = 511
INVALID_COG = 360.0
INVALID_SOG = 102.3

# 论文规范状态向量列名（顺序必须与 LSTM input_dim=4 对应）
CANONICAL_STATE_COLUMNS = ["lon", "lat", "sog", "cog"]

# DBSCAN 默认参数（来自论文浙江案例实验结论）
DEFAULT_DBSCAN_EPS = 0.001
DEFAULT_DBSCAN_MINP = 5

# 训练默认参数（来自论文非分叉河段实验结论）
DEFAULT_BATCH_SIZE = 128
DEFAULT_HIDDEN_SIZE = 128
DEFAULT_WINDOW_LENGTH = 12

# 停留检测默认参数（与论文一致）
DEFAULT_STAY_DURATION_SEC = 1800    # 30 分钟

# 港口场景航次切分默认参数
DEFAULT_VOYAGE_GAP_SEC = 2400       # 40 分钟

# 重采样间隔
DEFAULT_RESAMPLE_INTERVAL_SEC = 60

# 船型过滤范围
CARGO_VESSEL_TYPE_RANGE = (70, 79)
TANKER_VESSEL_TYPE_RANGE = (80, 89)
```

### 6.2 `domain/enums.py`

```python
from enum import IntEnum, StrEnum

class AISNavigationStatus(IntEnum):
    """AIS 航行状态编码语义，仅列出本项目关注的取值"""
    UNDER_WAY_ENGINE = 0
    AT_ANCHOR = 1
    RESTRICTED_MANOEUVRABILITY = 3
    MOORED = 5
    AGROUND = 6
    NOT_DEFINED = 15

class TransceiverClass(StrEnum):
    CLASS_A = "A"
    CLASS_B = "B"

class RegionType(StrEnum):
    COASTAL_PORT = "coastal_port"
    INLAND_RIVER = "inland_river"

class ClusterRefinementMethod(StrEnum):
    QUANTILE_THRESHOLD = "quantile_threshold"
    FIXED_THRESHOLD = "fixed_threshold"

class SplitReason(StrEnum):
    TIME_GAP = "time_gap"
    STATUS_TRANSITION = "status_transition"
    REGION_EXIT = "region_exit"
    STAY_REMOVAL = "stay_removal"

class ModelStatus(StrEnum):
    PENDING = "pending"
    TRAINING = "training"
    TRAINED = "trained"
    FAILED = "failed"
    PROMOTED = "promoted"
```

### 6.3 `domain/schemas.py`

该文件定义项目内部流通的核心数据结构，优先使用 `dataclass` 或 `pydantic.BaseModel`，确保字段类型的静态可检查性。以下列出十二个核心对象的字段定义。

**RawAISRecord**：对应原始 CSV 一行，字段 17 个，字段名与 `data_contracts/raw_schema.md` 中原始列名一一对应（小写规范化后），包含 mmsi、timestamp_str（原始时间字符串）、lat、lon、sog、cog、heading、vessel_name、imo、call_sign、vessel_type、status、length、width、draft、cargo、transceiver_class，以及 source_file（原始文件路径，用于追溯）。

**NormalizedAISRecord**：清洗和标准化后的内部 AIS 点对象。字段包括 mmsi（int）、timestamp（datetime，UTC naive）、lat（float）、lon（float）、sog（float，可为 NaN）、cog（float，可为 NaN）、heading（float，可为 NaN）、vessel_type（int）、status（int）、length（float）、draft（float）、region_id（str）、heading_valid（bool）、cog_valid（bool）、sog_valid（bool）、source_file（str）。`heading_valid`、`cog_valid`、`sog_valid` 三个有效性标志字段是区分"值为 NaN 因为原始就是不可用编码"与"值为 NaN 因为原始记录缺失"的关键，后续 DTW 和模型输入处理中必须依赖这些标志而非单纯判断 NaN。

**TrajectoryPoint**：可直接参与轨迹计算的点对象。字段包括 mmsi（int）、traj_id（str，唯一航次标识）、point_idx（int，航次内点序号）、timestamp（datetime）、lat（float）、lon（float）、x（float，UTM 投影 x 坐标，米）、y（float，UTM 投影 y 坐标，米）、sog（float）、cog（float）、heading（float）、status（int）。同时保留经纬度和 UTM 投影坐标的原因是：LSTM 模型输入使用 (lon, lat, sog, cog) 经纬度语义，而 DTW 点间距离计算和中心线偏差计算使用 (x, y) 平面欧氏语义，两类计算必须基于一致的坐标基准。

**VoyageTrajectory**：一条完整航次的容器对象。字段包括 traj_id（str，格式建议为 `{mmsi}_{date}_{seq:04d}`）、mmsi（int）、region_id（str）、points（list[TrajectoryPoint]）、start_time（datetime）、end_time（datetime）、start_point（tuple[float,float]，经纬度）、end_point（tuple[float,float]，经纬度）、num_points（int）、duration_sec（float）、is_resampled（bool）、split_reason（SplitReason）、source_dates（list[str]，该航次跨越的原始文件日期列表）。`source_dates` 字段记录该航次使用了哪些日期文件的数据，是跨日边界拼接追溯的重要元数据。

**ClusterProfile**：最终聚类簇的完整描述对象。字段包括 cluster_id（str，唯一最终簇标识，格式建议 `{region_id}_c{idx:04d}`）、region_id（str）、member_traj_ids（list[str]）、member_count（int）、feature_traj_id（str）、coarse_cluster_label（int，OD DBSCAN 粗聚类标签）、fine_cluster_label（int，DTW 细分标签）、direction_mode（str，"inbound" 或 "outbound"，根据起终点判断）、sinuosity（float，弯曲系数 C=L/L'，来自论文公式 6）、mean_speed_knots（float，簇内轨迹平均速度）、intra_cluster_dtw_distance（float，簇紧致度度量，来自论文公式 2）、scaler_path（str）、model_path_rstpm（str）、model_path_gru（str）、version（int）。

**FeatureTrajectory**：簇代表轨迹对象。字段包括 cluster_id（str）、traj_id（str）、points（list[TrajectoryPoint]）、length_m（float，轨迹弧长，米）、mean_speed_knots（float）、sinuosity（float）、heading_range_deg（tuple[float,float]，航向变化范围，用于判断分叉倾向）。

**ScalerBundle**：簇专属归一化器参数。字段包括 cluster_id（str）、feature_cols（list[str]，固定为 ["lon","lat","sog","cog"]）、scaler_type（str，"standard" 或 "minmax"）、mean_or_min（list[float]，各维度均值或最小值）、std_or_range（list[float]，各维度标准差或范围）。归一化参数必须只在该簇的训练数据上拟合，不允许使用全局归一化参数。

**WindowSample**：一个训练样本。字段包括 cluster_id（str）、traj_id（str）、window_id（str，格式 `{traj_id}_w{idx:06d}`）、input_states（ndarray，形状 [window_length, 4]，已归一化）、target_state（ndarray，形状 [4]，已归一化，对应下一时刻状态）、split（str，"train"/"val"/"test"）。窗口构造时严格在单条轨迹内部滑动，不允许跨越 traj_id 边界。

**ModelBundle**：一个簇的完整模型包。字段包括 cluster_id（str）、region_id（str）、model_type（str，"rstpm_lstm" 或 "gru"）、checkpoint_path（str）、scaler_path（str）、feature_traj_path（str）、config_snapshot（dict，训练时配置快照）、metrics（dict，最终 MSE、位置误差等）、version（int）、trained_on（str，训练集时间范围描述）。

**PredictionContext**：在线预测的上下文状态。字段包括 mmsi（int）、region_id（str）、current_window（ndarray，形状 [window_length, 4]，最近 T 个规范化状态）、matched_cluster_ids（list[str]，top-k 判簇结果）、topk_dtw_distances（list[float]）、current_timestamp（datetime）、at_fork（bool，当前位置是否临近分叉点）。

**BranchCandidate**：多分叉候选分支对象。字段包括 fork_id（str）、candidate_cluster_id（str）、historical_prior（float，该船在该分叉选择此分支的历史频率）、predicted_path（list[TrajectoryPoint]）、centerline_deviation_m（float，预测路径到对应分支航道中心线的平均 Haversine 距离，米）、final_score（float，由历史先验和几何偏差加权合成）。

**PredictionResult**：最终输出对象。字段包括 mmsi（int）、region_id（str）、predicted_states（list[dict]，含时间戳和四维状态的多步预测序列）、best_cluster_id（str）、candidate_branches（list[BranchCandidate]，仅在 at_fork=True 时非空）、chosen_branch（str 或 None）、horizon_steps（int）、horizon_minutes（float）、generated_at（datetime）、model_version（int）。

---

## 七、数据 IO 层详细设计（`src/rstpm/io/`）

### 7.1 `io/archive_reader.py`

该文件是数据读取的最底层入口，负责处理 ZIP 归档文件的流式分块读取，是保证大体量数据在内存安全处理的关键模块。

函数 `list_daily_archives(root_dir: str, start_date: str, end_date: str) -> list[tuple[date, Path]]`：枚举指定日期范围内所有存在的 ZIP 文件，按日期升序排列，返回 (date, path) 元组列表。缺失日期在日志中记录警告，不抛出异常。

函数 `read_zip_csv_chunks(zip_path: Path, usecols: list[str], chunksize: int, dtype_map: dict) -> Iterator[pd.DataFrame]`：打开 ZIP 文件，以流式方式分块读取内嵌 CSV，每块返回一个 `pd.DataFrame`，只包含 `usecols` 指定的列，数值列按 `dtype_map` 强制类型，字符串列统一为 `object`。该函数是整个项目中唯一合法的原始数据读取接口，必须保证读取过程中 ZIP 文件不被修改、不被二次打开（防止并发冲突）。

函数 `build_archive_manifest(root_dir: str, output_path: str) -> pd.DataFrame`：遍历全部 ZIP 文件，记录每个文件的路径、OS 修改时间、压缩大小，输出为 `artifacts/meta/archive_manifest.json`，支持后续版本比较和增量检测。

### 7.2 `io/raw_loader.py`

函数 `load_region_day(zip_path: Path, region_bbox: dict, vessel_type_codes: list[int], config: dict) -> pd.DataFrame`：结合 `archive_reader.read_zip_csv_chunks`，对每个分块立即执行 bbox 过滤（`lat_min ≤ lat ≤ lat_max AND lon_min ≤ lon ≤ lon_max`）和船型过滤（`vessel_type in vessel_type_codes`），将过滤后的小结果追加进内存缓冲区，缓冲区积满后写入 Parquet 并清空，最终返回当日研究区内目标船型的完整 DataFrame。这种"读一块、过滤一块、积累一块"的流水线模式保证内存中任意时刻只存在一个原始块加一个极小的结果缓冲区。

函数 `rename_and_cast_columns(df: pd.DataFrame, column_map: dict) -> pd.DataFrame`：按 `configs/dataset.yaml` 中的 `raw_column_map` 对列名进行统一重命名，同时执行核心列的类型转换（MMSI 转 int64，lat/lon 转 float64，sog/cog/heading 转 float32，timestamp 字符串转 datetime64 UTC naive）。

函数 `get_required_usecols(config: dict) -> list[str]`：从配置中读取 `required_columns` 列表，在传入 `pd.read_csv(usecols=...)` 之前验证列名是否与数据集实际表头一致，若不一致则抛出 `SchemaValidationError` 而非静默加载错误列。

### 7.3 `io/region_extractor.py`

函数 `extract_region_slice_for_day(date: str, region_id: str, config: dict) -> Path`：完整执行单日的区域裁剪流程：加载 ZIP 分块→bbox 和船型过滤→字段重命名和类型转换→落盘至 `artifacts/region_slices/{region_id}/{date}/slice.parquet`→更新 `manifest.json`。返回落盘文件路径。

函数 `extract_region_slice_for_range(region_id: str, start_date: str, end_date: str, config: dict, overwrite: bool = False) -> list[Path]`：批量遍历日期范围，对每日调用 `extract_region_slice_for_day`，支持断点续跑（若目标 Parquet 已存在且 `overwrite=False` 则跳过），返回所有已处理文件的路径列表。

### 7.4 `io/artifact_store.py`

该文件提供所有中间产物的统一读写接口，隔离具体文件格式（Parquet/JSON/NPZ）与上层算法模块。

函数族 `save_clean_points / load_clean_points`、`save_voyages / load_voyages`、`save_resampled / load_resampled`、`save_clusters / load_clusters`、`save_feature_library / load_feature_library`、`save_scaler / load_scaler`、`save_model_bundle / load_model_bundle`：每个函数对负责对应阶段产物的落盘与读取，内部封装路径拼接、格式序列化/反序列化和 `manifest.json` 更新逻辑，上层调用方无需关心具体存储细节。

函数 `load_model_registry(registry_path: str) -> dict`：加载 `model_registry/registry.json`，返回 `{cluster_id: ModelBundle}` 字典，供在线阶段初始化时使用。

---

## 八、预处理层详细设计（`src/rstpm/preprocess/`）

### 8.1 `preprocess/field_cleaning.py`

该文件实现字段级清洗，是预处理管道的第一个模块，所有其他预处理模块必须在这一步之后才能执行，不允许调换顺序。

函数 `normalize_timestamp(df: pd.DataFrame, col: str = "timestamp") -> pd.DataFrame`：将时间戳字符串列解析为 `datetime64[ns]`，统一为 UTC naive（无时区信息的 UTC 时间戳），处理常见格式变体（包括末尾带 "Z" 的 ISO 8601 格式）。解析失败的行记录警告并将对应时间戳置为 NaT，不抛出异常。

函数 `normalize_invalid_heading(df: pd.DataFrame) -> pd.DataFrame`：将 `heading == INVALID_HEADING (511)` 的记录的 heading 值置为 `NaN`，同时将对应行的 `heading_valid` 列设为 `False`，其余行设为 `True`。这是区分"角度无效"与"值缺失"的关键语义区分，不允许省略 `heading_valid` 字段。

函数 `normalize_invalid_cog(df: pd.DataFrame) -> pd.DataFrame`：将 `cog == INVALID_COG (360.0)` 的记录处理为 `NaN` + `cog_valid=False`，逻辑与 `normalize_invalid_heading` 完全对应。必须明确区分 `cog=0.0`（合法的正北方向）和 `cog=360.0`（不可用编码），不可将二者混淆。

函数 `normalize_invalid_sog(df: pd.DataFrame) -> pd.DataFrame`：将 `sog == INVALID_SOG (102.3)` 的记录处理为 `NaN` + `sog_valid=False`。这是 MarineCadastre 数据集特有的处理，论文原始数据集不存在此编码，须作为本数据集专项规则明确实现。

函数 `normalize_draft_unit(df: pd.DataFrame) -> pd.DataFrame`：按 MMSI 分组，检查每组的 draft 分布。若同一 MMSI 的多次 draft 记录中超过 30% 的值大于 30（推断为以分米为单位），则将该 MMSI 的所有 draft 值除以 10，转换为米单位。此逻辑必须按 MMSI 分组执行，不允许对全量数据统一处理（因为不同船舶的记录可能采用不同单位）。

函数 `coerce_numeric_columns(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame`：对指定数值列执行 `pd.to_numeric(errors='coerce')`，将无法解析为数值的字符串置为 NaN，记录转换失败的比例至日志。

### 8.2 `preprocess/quality_filters.py`

该文件实现点级质量过滤，在字段清洗之后执行，负责剔除物理上不合理的 AIS 记录。

函数 `filter_bbox(df, lon_min, lon_max, lat_min, lat_max) -> pd.DataFrame`：保留坐标在研究区 bbox 范围内的记录，坐标超范围的记录直接剔除。

函数 `filter_sog_range(df, sog_min, sog_max) -> pd.DataFrame`：仅对 `sog_valid=True` 的记录执行范围过滤，将 `sog > sog_max` 或 `sog < sog_min` 的记录标记为疑似异常，依配置决定是删除还是标记。

函数 `filter_duplicate_reports(df) -> pd.DataFrame`：对同一 MMSI 在相同时间戳（精确到秒）出现多次的记录去重，保留第一条，删除后续重复记录。

函数 `filter_time_reversal(df) -> pd.DataFrame`：对每个 MMSI 的记录按时间戳排序后，删除时间戳不单调递增的记录（即删除时间早于或等于同 MMSI 前一条记录时间戳的记录）。

函数 `filter_jump_points(df, max_implied_speed_knots) -> pd.DataFrame`：采用"连续三点速度一致性"检验而非单点 SOG 阈值截断：对每个 MMSI，计算相邻两点的 Haversine 距离和时间差，得到隐含对地速度；若隐含速度超过 `max_implied_speed_knots`（默认 35 节），且前后两个隐含速度均低于阈值，则认定中间点为跳点并删除。单点 SOG 值异常不足以单独触发删除。

### 8.3 `preprocess/stay_points.py`

该文件实现停留段（锚泊、等泊、靠泊）的识别与删除。论文明确指出停留超过 30 分钟的位置数据应被过滤，因为停泊状态不包含任何航行轨迹预测所需的运动信息。

函数 `detect_stay_segments(points: pd.DataFrame, radius_m: float, min_duration_sec: int, sog_threshold_knots: float) -> list[tuple[int, int]]`：对单个 MMSI 的时序点序列，使用以下复合条件识别停留段：其一，连续时段内所有点的空间散布范围（最大点间距离）不超过 `radius_m`；其二，该时段持续时间不低于 `min_duration_sec`；其三，辅助条件为该时段内平均 SOG 低于 `sog_threshold_knots`（0.3 节）。三个条件需组合判断，单一 SOG 过低或单一 Status=1 均不足以触发停留段判定。返回停留段的起止行索引列表。

函数 `remove_stay_segments(df: pd.DataFrame, stay_indices: list[tuple[int, int]]) -> pd.DataFrame`：删除 `detect_stay_segments` 识别出的停留段记录，保留其余活动记录。

函数 `run_stay_removal(df: pd.DataFrame, config: dict) -> pd.DataFrame`：对整个 DataFrame 按 MMSI 分组，依次调用 `detect_stay_segments` 和 `remove_stay_segments`，汇总统计删除比例至日志。

### 8.4 `preprocess/status_handling.py`

函数 `normalize_status_codes(df: pd.DataFrame) -> pd.DataFrame`：将 status 列转换为整数，将记录中 status 为 NaN 或超出合法范围（0–15）的值置为 15（未定义）。

函数 `is_stationary_by_status(status: int) -> bool`：判断 Status 编码是否语义上为静止状态，返回 True 的值包括 1（锚泊）、5（系泊）、6（搁浅）。该函数作为 `stay_detection` 的辅助条件，单独使用不能作为删除依据。

函数 `flag_restricted_manoeuvrability(df: pd.DataFrame) -> pd.DataFrame`：将 Status=3（机动能力受限）的记录打上 `restricted_manoeuvre=True` 标志，这类记录包含拖轮协助靠泊、港口内调头等特殊行为，在第四阶段异常行为分析中可作为单独类别使用，当前阶段不删除。

### 8.5 `preprocess/preprocess_pipeline.py`

函数 `run_preprocess_for_day(date: str, region_id: str, config: dict) -> Path`：串联完整的点级预处理管道，执行顺序如下（该顺序不可调换）：

第一步，加载当日区域切片 Parquet（`artifacts/region_slices/{region_id}/{date}/slice.parquet`）；  
第二步，调用 `field_cleaning.normalize_timestamp`；  
第三步，调用 `field_cleaning.coerce_numeric_columns`；  
第四步，调用 `field_cleaning.normalize_invalid_heading`、`normalize_invalid_cog`、`normalize_invalid_sog`；  
第五步，调用 `field_cleaning.normalize_draft_unit`（按 MMSI 分组）；  
第六步，调用 `quality_filters.filter_bbox`（二次精确过滤，因为 bbox 裁剪在 ZIP 分块读取时已做粗过滤，此处做精确验证）；  
第七步，调用 `quality_filters.filter_sog_range`；  
第八步，调用 `quality_filters.filter_duplicate_reports`；  
第九步，调用 `quality_filters.filter_time_reversal`；  
第十步，调用 `quality_filters.filter_jump_points`；  
第十一步，调用 `status_handling.normalize_status_codes` 和 `flag_restricted_manoeuvrability`；  
第十二步，调用 `stay_points.run_stay_removal`；  
第十三步，落盘至 `artifacts/clean_points/{region_id}/{date}/points.parquet` 并更新 `manifest.json`。

---

## 九、轨迹层详细设计（`src/rstpm/trajectory/`）

### 9.1 `trajectory/segmentation.py`

函数 `group_by_mmsi(df: pd.DataFrame) -> dict[int, pd.DataFrame]`：将 clean_points DataFrame 按 MMSI 分组，返回字典，每个值为单船历史记录的时间有序 DataFrame。

函数 `split_by_time_gap(points: pd.DataFrame, max_gap_sec: int) -> list[pd.DataFrame]`：对单个 MMSI 的时序记录，检测相邻两点的时间差，若超过 `max_gap_sec`（默认 2400 秒）则切分为新航次片段。返回切分后的 DataFrame 列表，每个元素代表一个时间连续的轨迹片段。注意：该函数必须在停留段删除之后调用，停留段删除后遗留的时间断层是正常的，不应与信号中断造成的时间间隙混淆。

函数 `split_by_region_exit(points: pd.DataFrame, bbox: dict) -> list[pd.DataFrame]`：对轨迹片段检测是否有点超出研究区 bbox，若有则在该点位置进一步切分，确保每个航次片段的所有点均在研究区内。

函数 `build_voyage_trajectories(df: pd.DataFrame, config: dict) -> list[VoyageTrajectory]`：完整的航次构建流程：MMSI 分组→时间排序→时间间隔切分→区域出界切分→短轨迹过滤（点数少于 `min_points_after_resample` 的片段丢弃）→为每个有效片段生成唯一 `traj_id`→构建 `VoyageTrajectory` 对象。

**关于跨日边界处理**：由于原始数据按日切分，同一艘船的同一次航行可能横跨两个相邻日期文件。因此 `build_voyage_trajectories` 必须接受多日合并后的完整 DataFrame 作为输入（而非单日数据），在此基础上对每个 MMSI 执行全局时间排序和间隔切分，才能正确识别跨日航次。建议在 `scripts/03_build_voyages.py` 中以研究区为单位、将所有日期的 clean_points 合并后统一传入，而非逐日处理。

### 9.2 `trajectory/resampling.py`

函数 `interpolate_linear_series(timestamps, values, target_timestamps) -> np.ndarray`：对标量序列（lat、lon、sog）执行线性插值，在 `target_timestamps` 处产生插值值。

函数 `interpolate_circular_series(timestamps, values, target_timestamps, period=360.0) -> np.ndarray`：对周期性角度序列（cog、heading）执行圆周插值，避免直接对 359° 和 1° 取平均得到 180° 这类不合理的结果。实现方式为：先将角度转换为 (cos, sin) 对，在该二维空间执行线性插值，再将结果转换回角度。

函数 `resample_trajectory(traj: VoyageTrajectory, interval_sec: int) -> VoyageTrajectory`：对单条轨迹执行统一间隔重采样。生成从 `start_time` 到 `end_time` 按 `interval_sec` 间隔均匀排列的目标时间戳序列，对 lat/lon/sog 调用线性插值，对 cog/heading 调用圆周插值，生成密度均匀的重采样轨迹，设置 `is_resampled=True`。

函数 `resample_all_trajectories(voyages: list[VoyageTrajectory], interval_sec: int) -> list[VoyageTrajectory]`：批量重采样，对所有有效航次执行，并在完成后再次执行最小点数验证（重采样后可能有轨迹因持续时间过短而低于 `min_points` 阈值）。

### 9.3 `trajectory/geometry.py`

函数 `haversine_distance_m(lat1, lon1, lat2, lon2) -> float`：计算两点间的 Haversine 大圆距离，单位米。

函数 `trajectory_arc_length_m(traj: VoyageTrajectory) -> float`：计算轨迹弧长，即所有相邻点 Haversine 距离之和，对应论文公式 6 中的 L。

函数 `compute_sinuosity(traj: VoyageTrajectory) -> float`：计算弯曲系数 C = L / L'，其中 L 为轨迹弧长（`trajectory_arc_length_m`），L' 为起终点 Haversine 距离。当 L' 接近 0（起终点几乎重合）时，弯曲系数无意义，此时返回约定值（如 999.0）并记录警告。

函数 `project_to_utm(lat: float, lon: float, epsg: int) -> tuple[float, float]`：将 WGS84 经纬度转换为指定 EPSG 的 UTM 投影坐标 (x, y)，单位米。全项目统一使用 `EPSG:32611`（UTM Zone 11N）适配洛杉矶坐标范围。

函数 `point_to_polyline_distance_m(point, polyline) -> float`：计算点到折线的最短距离，用于多分叉分支评分中的中心线偏差计算。折线由若干 (lat, lon) 坐标点序列组成，采用在 UTM 投影坐标下计算点到每段线段的最短距离的方式实现。

### 9.4 `trajectory/validators.py`

函数 `drop_short_trajectories(voyages, min_points) -> list[VoyageTrajectory]`：过滤掉重采样后点数少于 `min_points`（默认 20）的短轨迹，记录过滤数量至日志。

函数 `validate_monotonic_time(traj: VoyageTrajectory) -> bool`：验证轨迹内部时间戳严格单调递增，若不满足则记录错误日志，该轨迹不参与后续处理。

函数`validate_resample_spacing(traj: VoyageTrajectory, interval_sec: int, tolerance_pct: float = 0.05) -> bool`：验证重采样后相邻点时间间隔是否在设定间隔的 ±5% 容差内。

---

## 十、聚类层详细设计（`src/rstpm/clustering/`）

### 10.1 CDDTW 算法理论基础

CDDTW（Combination of DBSCAN and DTW）是论文提出的核心创新算法，分为四个层次，每个层次解决的问题不同。

**第一层（OD DBSCAN 粗聚类）**解决的问题是：具有相似起终点位置的轨迹被归入同一粗簇。内河场景中，相同的起终点通常对应相同的航路意图。港口场景中，起点（外港进港点）和终点（具体泊位或锚地）的相似性同样可以区分不同的进港模式（如进 LA 港的集装箱码头 vs 进 LB 港的油轮专用码头）。算法使用 Ball-Tree 优化的 DBSCAN，在四维特征（起点经度、起点纬度、终点经度、终点纬度）上聚类，噪声点（无法进入任何簇的孤立轨迹）被标记为 cluster_label=-1，不参与后续建模。Ball-Tree 相较于朴素 DBSCAN 的 5000 点计算时间从 81.8 秒降至 1.533 秒（约 53 倍加速），这对于本项目可能的数万条有效轨迹来说是必要的工程优化。

**第二层（改进 DTW 簇内细分）**解决的问题是：相同起终点但路径走向显著不同的轨迹被正确区分。例如进入 LA 港的轨迹中，走 Pier 400 航道的路径与走 Inner Harbor 航道的路径，起终点可能相近但中段走向完全不同。标准 DTW 存在"一个点匹配多个点"的问题（即匹配路径退化），论文提出了一种改进：禁止单点多次匹配，使匹配路径尽量沿对角线延伸，对应递推公式 DTW(m,n) = dis(m,n) + min{DTW(m-1,n-1), DTW(m-2,n-1), DTW(m-1,n-2)}。这一递推与标准 DTW 的区别在于将第三个候选前驱从 DTW(m,n-1) 改为 DTW(m-2,n-1) 和 DTW(m-1,n-2)，强制路径偏向对角线移动，有效解决了内河（及港口）中曲折路段的多点匹配退化问题。

**第三层（特征轨迹提取）**为每个细分后的最终簇选出一条"代表轨迹"，定义为簇内与所有其他成员轨迹的改进 DTW 总距离最小的轨迹（即 medoid）。该特征轨迹将在在线推理阶段用于与实时轨迹窗口进行 DTW 匹配（判簇步骤），是聚类产物中最重要的持久化对象。

**第四层（特征轨迹级别再合并）**解决反向航行问题：在非单向航路上（如 LA/LB 的主航道双向通行），同一航路的进港轨迹和出港轨迹可能因起终点完全相反而在第一层 DBSCAN 中被分入不同粗簇，进而产生两个内容相似但方向相反的簇。第四层通过计算特征轨迹与各簇特征轨迹（及其逆序版本）之间的改进 DTW 距离，对相似度超过阈值的特征轨迹对进行合并，形成更紧凑的最终簇集合。

### 10.2 `clustering/balltree_index.py`

函数 `build_balltree(points: np.ndarray, leaf_size: int) -> BallTree`：封装 `sklearn.neighbors.BallTree` 的构建过程，输入为 N×D 的特征矩阵，`leaf_size` 来自配置，返回构建好的 BallTree 对象。

函数 `query_radius(tree: BallTree, query_point: np.ndarray, radius: float) -> np.ndarray`：查询单点的邻域，返回邻域内点的索引数组。

函数 `batch_query_neighbors(tree: BallTree, points: np.ndarray, radius: float) -> list[np.ndarray]`：批量查询所有点的邻域，返回邻域索引列表，用于 DBSCAN 的邻域点枚举。

### 10.3 `clustering/dbscan_od.py`

函数 `build_od_feature_table(voyages: list[VoyageTrajectory]) -> pd.DataFrame`：提取每条航次的起终点四维特征向量 `(start_lon, start_lat, end_lon, end_lat)`，返回 N×4 的 DataFrame。

函数 `scan_dbscan_params(od_features: np.ndarray, eps_candidates: list, minp_candidates: list) -> pd.DataFrame`：对 eps × minp 参数网格执行扫描，记录每个参数组合下的簇数量和噪声点数量，输出评估表至 `artifacts/cluster_eval/od_scan.parquet`，供人工选参。

函数 `cluster_od_points(od_features: np.ndarray, eps: float, min_samples: int, leaf_size: int) -> np.ndarray`：执行 Ball-Tree 优化的 DBSCAN 聚类，返回每个轨迹的粗聚类标签数组（-1 表示噪声）。

函数 `assign_coarse_cluster_labels(voyages, labels) -> list[VoyageTrajectory]`：将 DBSCAN 标签写回各 VoyageTrajectory 的元数据字段。

### 10.4 `clustering/dtw_improved.py`

函数 `euclidean_distance_weighted(p1: np.ndarray, p2: np.ndarray, weights: np.ndarray) -> float`：计算两个状态向量（各含 lon, lat, sog, cog 分量）之间的加权欧氏距离。权重向量 `weights` 默认为 `[1.0, 1.0, 0.01, 0.01]`，抑制速度和航向对距离计算的过度影响（单位量纲差异）。

函数 `compute_improved_dtw(seq_a: np.ndarray, seq_b: np.ndarray, weights: np.ndarray) -> float`：实现论文描述的改进 DTW 递推：

```
DTW(m, n) = dis(m, n) + min(
    DTW(m-1, n-1),
    DTW(m-2, n-1),
    DTW(m-1, n-2)
)
```

边界条件：`DTW(0, 0) = 0`，`DTW(M, 0) = ∞ for M > 0`，`DTW(0, N) = ∞ for N > 0`。该递推式是论文方法论的核心形式化描述，不允许以任何"等效"替代实现替换，必须忠实实现。

函数 `compute_pairwise_dtw_matrix(trajectories: list[np.ndarray], weights: np.ndarray) -> np.ndarray`：计算 N 条轨迹之间的全对全改进 DTW 距离矩阵，返回 N×N 对称矩阵。对于轨迹数超过 `max_trajectories_per_coarse_cluster` 的大型粗簇，随机子采样后计算，并记录子采样警告。

函数 `compute_improved_dtw_with_reverse(seq_a, seq_b, weights) -> float`：计算 seq_a 与 seq_b 正向及 seq_b 逆向两种情况下的改进 DTW 距离，取较小者，用于第四层特征轨迹合并时处理反向航路。

### 10.5 `clustering/cluster_refinement.py`

函数 `refine_cluster_by_dtw(cluster_voyages: list[VoyageTrajectory], dtw_matrix: np.ndarray, threshold_quantile: float) -> np.ndarray`：在单个粗簇内基于全对全 DTW 距离矩阵进行细分。将距离矩阵按 `threshold_quantile` 分位数得到阈值，构造邻接图（距离低于阈值的两条轨迹之间连边），通过连通分量算法（Union-Find 或 BFS）确定细分标签。这一策略优于直接对距离矩阵再做一次 DBSCAN，因为粗簇内的轨迹数量通常较少（几十到几百条），连通分量方法在此规模下计算简单且物理意义清晰。

函数 `refine_all_clusters(coarse_clusters: dict, config: dict) -> dict`：对所有粗簇逐一调用 `refine_cluster_by_dtw`，汇总所有细分结果，生成全局 `fine_cluster_id` 标签。

### 10.6 `clustering/feature_trajectory.py`

函数 `compute_total_dtw_to_cluster(candidate_traj_idx: int, cluster_indices: list, dtw_matrix: np.ndarray) -> float`：计算候选轨迹到簇内其他所有轨迹的改进 DTW 距离之和，对应论文公式 2 中的 S(Ci) 分子部分。

函数 `select_feature_trajectory(cluster_voyages: list, dtw_matrix: np.ndarray) -> str`：选取总 DTW 距离最小的轨迹作为特征轨迹（medoid），返回其 `traj_id`。

函数`build_feature_trajectory_library(final_clusters: dict, all_voyages: dict) -> list[FeatureTrajectory]`：为每个最终簇构建 `FeatureTrajectory` 对象，计算并填充 `sinuosity`、`mean_speed_knots`、`length_m` 等属性，落盘至 `artifacts/feature_trajectories/`。

### 10.7 `clustering/cluster_merge.py`

函数 `compute_feature_similarity_matrix(feature_trajs: list[FeatureTrajectory], weights, allow_reverse: bool) -> np.ndarray`：计算特征轨迹两两之间的改进 DTW 距离（若 `allow_reverse=True` 则取正反向最小值），返回 M×M 相似度矩阵，M 为当前特征轨迹数量。

函数 `merge_similar_feature_clusters(feature_trajs, similarity_matrix, merge_threshold_quantile) -> dict[str, str]`：基于相似度矩阵，通过 Union-Find 算法合并距离低于阈值的特征轨迹对，返回 `{old_cluster_id: new_cluster_id}` 合并映射表。

函数 `finalize_cluster_profiles(old_clusters, merge_map) -> list[ClusterProfile]`：按合并映射表重建最终簇的成员列表、特征轨迹、元数据，生成最终的 `ClusterProfile` 对象列表，落盘至 `artifacts/clusters/assignments.parquet`。

### 10.8 `clustering/metrics.py`

函数 `compute_intra_cluster_distance(cluster_profile: ClusterProfile, dtw_matrix: np.ndarray) -> float`：计算论文公式 2 中的 S(Ci)，即特征轨迹到簇内其他所有轨迹的改进 DTW 距离平均值，作为簇紧致度的量化指标。

函数 `compare_clustering_methods(voyages, config) -> pd.DataFrame`：在同一批轨迹上依次运行 CDDTW、单独 DTW、HDBSCAN、OPTICS 四种方法，计算各方法的簇数量、噪声比例和典型簇的 S(Ci) 值，生成对照表，与论文表 4 的对比格式一致。

### 10.9 `clustering/cddtw_pipeline.py`

函数 `run_cddtw_from_resampled_df(resampled_voyages: list[VoyageTrajectory], config: dict) -> tuple[list[ClusterProfile], list[FeatureTrajectory]]`：完整的 CDDTW 四阶流水线入口，严格按顺序调用：

1. `dbscan_od.build_od_feature_table` → `dbscan_od.cluster_od_points`（粗聚类）
2. 对每个粗簇：`dtw_improved.compute_pairwise_dtw_matrix` → `cluster_refinement.refine_cluster_by_dtw`（DTW 细分）
3. `feature_trajectory.select_feature_trajectory` → `build_feature_trajectory_library`（特征轨迹提取）
4. `cluster_merge.compute_feature_similarity_matrix` → `merge_similar_feature_clusters` → `finalize_cluster_profiles`（特征轨迹合并）

输出最终的 `ClusterProfile` 列表和 `FeatureTrajectory` 列表，落盘产物。

---

## 十一、特征层详细设计（`src/rstpm/features/`）

### 11.1 `features/sinuosity.py`

函数 `compute_cluster_sinuosity(cluster_profile: ClusterProfile, feature_traj: FeatureTrajectory) -> float`：基于特征轨迹计算弯曲系数 C = L / L'（论文公式 6），L 为特征轨迹弧长，L' 为特征轨迹起终点直线距离。弯曲系数写入 `cluster_profile.sinuosity`。

函数 `suggest_hyperparams_from_sinuosity(sinuosity: float, prior_table: list[dict]) -> dict`：根据弯曲系数查找 `configs/model.yaml` 中的 `sinuosity_priors` 先验表，插值得到推荐的 `window_length` 和 `hidden_size`，作为该簇模型训练的超参初始值建议。

### 11.2 `features/channel_graph.py`

函数 `load_channel_centerlines(path: str) -> dict`：从 GeoJSON 文件加载 LA/LB 港口各航道（主航道、Pier 400 航道、Inner Harbor、Oil Tanker Terminal 等）的中心线折线数据，以 `{channel_id: list[(lat, lon)]}` 格式返回。

函数 `build_fork_graph(centerlines: dict, fork_detection_radius_m: float) -> dict`：检测各航道中心线之间的交汇点（当两条中心线相互距离小于 `fork_detection_radius_m` 时认定为分叉），构建有向图：节点为分叉点，边为各分叉后的分支航道段。

函数 `enumerate_downstream_branches(fork_graph: dict, current_cluster_id: str, config: dict) -> list[str]`：对当前船舶所属簇，检索该簇对应航道在前方是否存在分叉节点，若存在则枚举所有下游可达分支的 cluster_id 列表。

### 11.3 `features/history_priors.py`

函数 `compute_vessel_branch_prior(mmsi: int, fork_id: str, cluster_assignments: pd.DataFrame) -> dict[str, float]`：统计特定船舶（MMSI）在历史轨迹中选择分叉各分支的频率，返回 `{cluster_id: probability}` 字典。若该船在该分叉历史记录少于设定阈值，则回退到全局先验。

函数 `compute_global_branch_prior(fork_id: str, cluster_assignments: pd.DataFrame) -> dict[str, float]`：统计所有船舶在特定分叉处选择各分支的历史频率，作为全局先验分布。

函数 `blend_priors(vessel_prior: dict, global_prior: dict, vessel_weight: float = 0.7) -> dict[str, float]`：将船舶个体先验和全局先验加权混合（默认个体权重 0.7，全局权重 0.3），生成最终的分支先验概率分布。

---

## 十二、数据集与模型层详细设计（`src/rstpm/datasets/` 与 `src/rstpm/models/`）

### 12.1 `datasets/scalers.py`

函数 `fit_cluster_scaler(points: np.ndarray, feature_cols: list[str], scaler_type: str) -> ScalerBundle`：在单个簇的训练轨迹点矩阵上拟合归一化器（`StandardScaler` 或 `MinMaxScaler`），返回 `ScalerBundle` 对象。该函数必须只在训练集数据上调用，测试集和验证集数据只能通过 `transform`（而非 `fit_transform`）处理，严禁在测试数据上执行 fit 操作。

函数 `transform_points(points: np.ndarray, scaler: ScalerBundle) -> np.ndarray`：将输入点矩阵按已拟合的 scaler 参数进行归一化变换，返回归一化后的矩阵。

函数`inverse_transform_state(normalized: np.ndarray, scaler: ScalerBundle) -> np.ndarray`：将归一化后的状态向量逆变换为原始物理单位（经纬度、节、度），用于在线预测结果的最终输出。

### 12.2 `datasets/window_builder.py`

函数 `build_windows_from_trajectory(traj_points: np.ndarray, window_length: int, stride: int = 1) -> tuple[np.ndarray, np.ndarray]`：对单条轨迹的归一化点矩阵（N×4）生成滑动窗口样本，返回 `(X, y)` 对，其中 X 形状为 `[(N-window_length), window_length, 4]`，y 形状为 `[(N-window_length), 4]`，对应每个窗口之后一时刻的目标状态。窗口只在单条轨迹内部滑动，严禁跨越 traj_id 边界构造窗口（否则窗口最后几步预测的目标状态会属于另一条航次，语义错误）。

函数 `split_voyage_ids(voyage_ids: list[str], train_fraction, val_fraction, random_seed) -> dict[str, list[str]]`：对 `voyage_id` 列表做随机打乱后按比例划分，返回 `{"train": [...], "val": [...], "test": [...]}` 字典。划分粒度为整条航次，不允许将同一航次的点分散到训练集和测试集两侧。

函数 `build_cluster_dataset(cluster_id: str, cluster_voyages: list[VoyageTrajectory], scaler: ScalerBundle, window_length: int, config: dict) -> dict`：完整的簇级数据集构建流程：航次 ID 划分→各分集的轨迹点归一化→滑窗→打包为 `{"train": (X_tr, y_tr), "val": (X_val, y_val), "test": (X_te, y_te)}` 字典，落盘至 `artifacts/datasets/{region_id}/cluster_{id}/`。

### 12.3 `models/rstpm_lstm.py`

```python
# 模型结构定义（PyTorch 实现为例）
class RSTPMLSTMConfig:
    input_dim: int = 4       # (lon, lat, sog, cog) 与论文 S(t) 一致
    hidden_size: int = 128   # 默认值，由弯曲系数先验或超参搜索确定
    num_layers: int = 1      # 论文图 7 显示单层 LSTM
    dropout: float = 0.2
    output_dim: int = 4      # 预测下一时刻 (lon, lat, sog, cog)

class RSTPMLSTMModel(nn.Module):
    # Input → LSTM → Dropout → Dense(Linear) → Output
    # 完全对应论文图 7 的四层结构
    ...
```

模型结构严格遵循论文图 7：输入层 → LSTM 层 → Dropout 层 → 全连接层（Dense）→ 输出层，输入维度和输出维度均为 4，对应规范状态向量 S(t) = {LON, LAT, SOG, COG}。

### 12.4 `models/gru_baseline.py`

GRU 基线模型与 RSTPM-LSTM 具有完全相同的输入输出维度（4→4），相同的隐藏层大小和 Dropout 设置，唯一区别是将 LSTM Cell 替换为 GRU Cell。这确保对照实验的变量是网络架构（LSTM vs GRU）而非其他超参数，与论文对照实验设计一致。

### 12.5 `models/model_registry.py`

函数 `build_registry_from_bundles(bundles: list[ModelBundle]) -> dict`：将所有已训练的 ModelBundle 对象组织为注册表字典，并序列化至 `artifacts/model_registry/registry.json`。

函数 `load_model_bundle_from_registry(registry: dict, cluster_id: str, model_type: str) -> ModelBundle`：根据 cluster_id 和 model_type 从注册表加载指定模型包，包括读取 scaler 参数和加载模型权重文件。该函数是在线推理阶段加载模型的唯一合法入口。

---

## 十三、训练层详细设计（`src/rstpm/training/`）

### 13.1 `training/trainer.py`

函数 `train_one_cluster_model(cluster_id: str, dataset: dict, model_config: RSTPMLSTMConfig, train_config: dict) -> ModelBundle`：执行单个簇的完整 RSTPM 训练流程：初始化模型→设置优化器（Adam）→设置损失函数（MSE，与论文一致）→训练循环（epoch 数来自配置）→每 epoch 计算验证集损失→Early Stopping（验证集损失连续 `patience` 个 epoch 不下降则停止）→保存最优 checkpoint→计算测试集评估指标→返回 ModelBundle。Early Stopping 和最优权重恢复是防止过拟合的关键机制，不允许省略。

函数 `train_all_cluster_models(cluster_profiles: list[ClusterProfile], datasets: dict, config: dict) -> list[ModelBundle]`：按簇逐个调用 `train_one_cluster_model`，同时支持 GRU 基线的对照训练，并在每个簇训练完成后立即将 ModelBundle 写入注册表。

### 13.2 `training/param_initializer.py`

函数 `suggest_training_hyperparams(cluster_profile: ClusterProfile, config: dict) -> dict`：根据簇的弯曲系数，查询 `configs/model.yaml` 中的 `sinuosity_priors` 先验表（表 5 的工程化），返回推荐的 `window_length` 和 `hidden_size` 作为训练超参初始值。若弯曲系数不可用（如极小 L' 导致 sinuosity=999.0），则使用配置中的 `default_window_length` 和 `default_hidden_size`。

### 13.3 `training/hyperparam_search.py`

函数 `grid_search_cluster_hyperparams(cluster_id: str, dataset: dict, config: dict) -> dict`：对单个簇执行超参网格搜索，遍历 `configs/training.yaml` 中 `batch_size_candidates × hidden_size_candidates × window_length_candidates` 的组合，每个组合运行完整训练和验证集评估，返回验证集损失最低的最优参数组合。论文在非分叉河段研究区依次实验了 batch size（图 11）、hidden size（图 12）、step size（图 13）的影响，本模块实现这三类参数的网格搜索，可按需为任意簇触发。

---

## 十四、在线推理层详细设计（`src/rstpm/inference/`）

### 14.1 `inference/online_buffer.py`

函数 `update_buffer(mmsi: int, record: NormalizedAISRecord, buffer_store: dict, max_points: int) -> None`：向 MMSI 对应的时序缓冲队列末尾追加新 AIS 记录，若队列长度超过 `max_points` 则从队头删除最旧记录，维持固定长度的滑动窗口。

函数 `get_current_window(mmsi: int, buffer_store: dict, window_length: int) -> np.ndarray | None`：提取 MMSI 对应缓冲区的最近 `window_length` 个记录的四维状态向量 `(lon, lat, sog, cog)`，返回形状 `[window_length, 4]` 的原始未归一化矩阵，若缓冲区记录数不足 `window_length` 则返回 None。

函数 `expire_stale_buffers(buffer_store: dict, expiry_sec: int, current_time: datetime) -> int`：清理超过 `expiry_sec`（默认 3600 秒）未收到新记录的 MMSI 缓冲区，返回清理数量。

### 14.2 `inference/cluster_matcher.py`

函数 `score_window_against_cluster(window_raw: np.ndarray, cluster_feature_traj: np.ndarray, scaler: ScalerBundle, weights: np.ndarray) -> float`：对特定簇，将当前窗口和该簇的特征轨迹均用该簇的 scaler 归一化，若两者长度不等则对特征轨迹进行线性索引重采样对齐，计算归一化后两序列的改进 DTW 距离，返回距离值（距离越小代表匹配越好）。

函数 `match_window_top_k(window_raw: np.ndarray, registry: dict, config: dict) -> list[tuple[str, float]]`：对当前窗口与注册表中所有最终簇的特征轨迹逐一计算匹配距离，按距离升序排序，返回前 top-k 的 `(cluster_id, dtw_distance)` 列表。top-k 数量从 `configs/inference.yaml` 中 `online.top_k_clusters` 读取，默认为 3。

### 14.3 `inference/predictor.py`

函数 `predict_one_step(window_normalized: np.ndarray, model: nn.Module) -> np.ndarray`：对单个归一化窗口调用模型前向推理，输出下一时刻的归一化状态向量（形状 [4]）。该函数在推理时必须关闭梯度计算（`torch.no_grad()`），不允许在在线阶段触发反向传播。

函数 `predict_recursive_normalized(window_normalized: np.ndarray, model: nn.Module, horizon: int) -> np.ndarray`：实现论文公式 5 的递推预测机制：循环 `horizon` 次，每次调用 `predict_one_step` 得到下一步预测，将窗口向左滚动（丢弃最旧一步，将预测结果追加至窗口末尾），用于下一步的输入。返回形状 `[horizon, 4]` 的归一化多步预测矩阵。这一"单步模型 + 滑窗递推"的策略与论文的设计完全对应，预测精度会随步数增加而降低，这是由递推累积误差决定的，是正确行为。

函数 `predict_for_vessel(mmsi: int, buffer_store: dict, registry: dict, config: dict) -> PredictionResult | None`：完整的单船在线预测流程：提取缓冲区窗口→判簇（top-k）→用最优簇的 scaler 归一化→递推多步预测→逆归一化→构建 PredictionResult。若缓冲区不足或未匹配到合法簇，返回 None。

### 14.4 `inference/postprocess.py`

函数 `inverse_transform_prediction(predicted_normalized: np.ndarray, scaler: ScalerBundle) -> np.ndarray`：对多步预测矩阵逐步逆变换，恢复为原始物理单位（经度：度，纬度：度，SOG：节，COG：度）。

函数 `attach_prediction_timestamps(predicted_states: np.ndarray, start_time: datetime, interval_sec: int) -> list[dict]`：为每步预测结果附加时间戳（从 `start_time` 起按 `interval_sec` 递增），构建 `{"timestamp": ..., "lon": ..., "lat": ..., "sog": ..., "cog": ...}` 格式的列表。

---

## 十五、多分叉路由层详细设计（`src/rstpm/routing/`）

### 15.1 `routing/branch_candidates.py`

函数 `detect_approaching_fork(context: PredictionContext, fork_graph: dict, detection_radius_m: float) -> str | None`：基于当前船舶位置（缓冲区最新点）和 `fork_graph`，检测是否有分叉节点在 `detection_radius_m` 范围内（默认 2 海里），若有则返回最近的 `fork_id`，否则返回 None。

函数 `get_candidate_clusters_for_fork(fork_id: str, fork_graph: dict, cluster_profiles: list) -> list[str]`：根据分叉节点的下游分支结构，查找各分支对应的聚类簇 ID 列表，作为并行预测的候选集合。

### 15.2 `routing/branch_prediction.py`

函数 `predict_all_candidate_branches(context: PredictionContext, candidate_cluster_ids: list[str], registry: dict, horizon: int) -> list[BranchCandidate]`：对每个候选分支的簇模型，独立执行完整的递推多步预测，返回 `BranchCandidate` 对象列表，每个候选包含预测路径点序列，用于后续评分。

### 15.3 `routing/branch_scoring.py`

函数 `compute_centerline_deviation(predicted_path: list[TrajectoryPoint], centerline: list[tuple[float,float]]) -> float`：计算预测路径中每个点到对应分支航道中心线折线的 Haversine 最短距离，取所有点的平均值，单位米。若前 `horizon` 步的平均偏差超过 `decision_threshold_m`（默认 10 米，与论文一致），说明预测路径与该分支中心线不吻合。

函数 `compute_branch_score(prior_prob: float, centerline_deviation_m: float, weights: dict) -> float`：综合历史先验概率和中心线偏差计算最终评分。评分公式：`score = w_prior × prior_prob + w_geom × (1 / (1 + deviation_m / threshold_m))`，权重 `w_prior` 和 `w_geom` 来自 `configs/inference.yaml`，默认 0.6 和 0.4。评分越高表明该分支的可能性越大。

函数 `select_final_branch(branch_candidates: list[BranchCandidate]) -> BranchCandidate`：选取 `final_score` 最高的候选分支作为最终预测路径，记录决策过程（各候选分支评分）至日志。若最高分候选分支的 centerline_deviation_m 超过 `decision_threshold_m` 两倍，额外打出警告标记（"预测结果不确定性高"）。

---

## 十六、评估层详细设计（`src/rstpm/evaluation/`）

### 16.1 `evaluation/trajectory_metrics.py`

函数 `position_error_km(predicted: np.ndarray, actual: np.ndarray) -> float`：计算逐步预测位置误差（Haversine 距离，公里），返回平均误差和最大误差。

函数 `speed_error_knots(predicted: np.ndarray, actual: np.ndarray) -> float`：计算 SOG 预测误差（绝对误差，节）。

函数 `heading_error_deg(predicted: np.ndarray, actual: np.ndarray) -> float`：计算 COG 预测误差（圆周平均绝对误差，度），注意需要处理 359° 与 1° 之差为 2° 而非 358° 的圆周距离问题。

函数 `compute_full_metrics(predicted, actual, horizon_steps) -> dict`：汇总位置、速度、航向的均值和最大值误差，生成与论文表 7、表 8 格式兼容的评估字典。

### 16.2 `evaluation/clustering_metrics.py`

函数 `evaluate_cluster_compactness(cluster_profiles: list, dtw_matrices: dict) -> pd.DataFrame`：计算所有最终簇的 S(Ci) 值（论文公式 2），生成各簇的紧致度报告，与 DTW、HDBSCAN、OPTICS 的结果形成对照表（论文表 4 的复现基础）。

### 16.3 `evaluation/baseline_compare.py`

函数 `compare_rstpm_vs_gru(cluster_id: str, test_dataset: dict, rstpm_bundle: ModelBundle, gru_bundle: ModelBundle) -> pd.DataFrame`：对同一测试集，分别用 RSTPM 和 GRU 进行预测，计算并对比位置、速度、航向的均值和最大误差，输出格式与论文表 7、表 8 一致。

函数 `generate_evaluation_report(all_cluster_comparisons: list, config: dict) -> None`：汇总所有簇的对照结果，生成整体评估报告（JSON 和 CSV 格式），存入 `artifacts/evaluation/`。

---

## 十七、流水线编排层（`src/rstpm/pipelines/`）

### 17.1 `pipelines/offline_pipeline.py`

函数 `run_offline_full_pipeline(region_id: str, date_start: str, date_end: str, config: dict) -> None`：按顺序调用从区域裁剪到模型评估的完整离线流程编排，每个步骤以独立函数调用实现，产物落盘后才进入下一步，不允许将相邻步骤的产物驻留在内存中直接传递（除非内存允许且明确配置）。

函数 `run_cluster_rebuild_pipeline(region_id: str, config: dict) -> None`：仅重跑聚类及其后续步骤（数据集构建、训练、评估），在新增历史数据后无需重跑区域裁剪和预处理时使用。

### 17.2 `pipelines/online_pipeline.py`

函数 `run_online_prediction_loop(registry_path: str, ais_stream, config: dict) -> None`：启动在线预测主循环，持续从 `ais_stream` 消费 AIS 记录，更新缓冲区，按 MMSI 触发预测，输出 `PredictionResult`。

函数 `run_online_batch_simulation(registry_path: str, test_voyages: list[VoyageTrajectory], config: dict) -> list[PredictionResult]`：对离线测试轨迹集做在线模拟回放（逐点输入缓冲区），验证在线推理逻辑的正确性，结果与 `evaluation/baseline_compare.py` 的离线评估进行交叉验证。

### 17.3 `pipelines/retrain_pipeline.py`

函数 `plan_incremental_retrain(new_date_range: tuple, existing_registry: dict, config: dict) -> dict`：分析新增数据的日期范围，确定需要重处理的分区（新增日期的区域裁剪和预处理），以及需要重聚类和重训练的簇（与新数据显著相关的簇），返回重训练计划。

函数 `run_incremental_retrain(retrain_plan: dict, config: dict) -> None`：按重训练计划执行增量重处理、重聚类和重训练，完成后将新 ModelBundle 以新版本号注册至 `registry.json`。**当前版本中此函数为显式 `NotImplementedError` 占位，接口设计和产物路径体系已完整预留，实现体将在第四阶段（在线推理与增量重训）完成后填充。**

---

## 十八、脚本层详细设计（`scripts/`）

### `scripts/00_archive_health_check.py`

**前置脚本，必须在所有其他脚本执行前完成。** 该脚本遍历全部 731 个 ZIP 文件，记录：文件路径、OS 修改时间、压缩大小（字节）、内嵌 CSV 文件名、CSV 行数（通过行数统计而非全量加载，避免内存压力）、时间戳覆盖起止（首行和末行的 BaseDateTime 字段）。输出 `artifacts/meta/archive_health_report.csv`，每行对应一个 ZIP 文件，包含健康状态分级：`healthy`（大小和行数正常）、`suspect_small`（大小低于同月中位数的 70% 但时间覆盖正常）、`partial_day`（时间覆盖范围不足 20 小时）、`unreadable`（ZIP 损坏或 CSV 解析失败）。所有后续批处理脚本在启动时先读取 `archive_health_report.csv`，自动跳过 `unreadable` 状态文件，并以 WARNING 级别日志标记 `partial_day` 和 `suspect_small` 文件的处理结果。支持 `--skip_existing` 参数（已扫描的日期跳过）以支持断点续扫。

**已知需要重点关注的异常文件**：`AIS_2023_01_28.zip`（约 191 MB，同月均值约 300 MB）、`AIS_2023_03_18.zip`（约 196 MB）、`AIS_2024_11_17.zip`（约 188 MB），三者大小偏低幅度均超过 30%，不能以节假日效应解释，必须通过时间覆盖扫描确认是否属于 `partial_day`。此外，`AIS_2024_12_25.zip`、`AIS_2024_12_24.zip`、`AIS_2024_12_27.zip` 偏小可合理解释为圣诞假期效应，健康状态预计为 `healthy`。

### `scripts/01_build_region_slice.py`

参数：`--region_id`、`--date_start`、`--date_end`、`--overwrite`。执行 `io/region_extractor.extract_region_slice_for_range`，完成 LA/LB 研究区的 ZIP 分块读取→bbox + 船型过滤→字段重命名→落盘 Parquet。该脚本是整个 Pipeline 中数据降维最显著的步骤，预计将全量每日数百万行记录降至研究区内目标船型的数千至数万行，体积降幅约 99%，执行后续所有步骤的计算压力大幅减轻。

### `scripts/02_preprocess_clean_points.py`

参数：`--region_id`、`--date_start`、`--date_end`、`--overwrite`。对每日区域切片执行完整点级预处理管道（见第八章），产物为 `artifacts/clean_points/{region_id}/{date}/points.parquet`。

### `scripts/03_build_voyages.py`

参数：`--region_id`、`--date_start`、`--date_end`。**该脚本以研究区为单位处理全日期范围的数据**，将所有日期的 clean_points 合并后按 MMSI 全局排序，执行跨日边界的航次切分、最小点数过滤和插值重采样，产物为 `artifacts/resampled_trajectories/{region_id}/all_voyages.parquet`。跨日处理是避免同一次航行被错误切分为两条半程轨迹的必要设计。

### `scripts/04_run_cddtw_clustering.py`

参数：`--region_id`、`--date_start`、`--date_end`（指定参与聚类的训练集日期范围）。从 `all_voyages.parquet` 中按日期范围筛选训练集轨迹，执行完整 CDDTW 四阶聚类流水线（见第十章），产物包括：`artifacts/clusters/{region_id}/assignments.parquet`、`artifacts/feature_trajectories/{region_id}/library.parquet`、`artifacts/cluster_eval/{region_id}/report.json`。

### `scripts/05_build_cluster_datasets.py`

参数：`--region_id`、`--cluster_ids`（可选，默认处理所有簇）。为每个最终簇拟合归一化器、构造滑动窗口样本并按 voyage_id 划分训练/验证/测试集，产物为 `artifacts/scalers/{region_id}/cluster_{id}.json` 和 `artifacts/datasets/{region_id}/cluster_{id}/`。

### `scripts/06_train_rstpm_models.py`

参数：`--region_id`、`--cluster_ids`（可选）、`--use_sinuosity_prior`（是否启用弯曲系数先验初始化超参）。逐簇训练 RSTPM-LSTM 模型，产物为 `artifacts/models/rstpm/{region_id}/cluster_{id}/best.pt` 和更新后的 `registry.json`。

### `scripts/07_train_gru_baseline.py`

与 `06` 结构完全相同，训练 GRU 基线模型，产物路径为 `artifacts/models/gru/{region_id}/cluster_{id}/best.pt`。

### `scripts/08_evaluate_models.py`

参数：`--region_id`、`--cluster_ids`、`--model_types`（rstpm, gru 或 both）。加载测试集数据，对 RSTPM 和 GRU 进行回放评估，计算位置/速度/航向误差，输出对照报告至 `artifacts/evaluation/{region_id}/`。

### `scripts/09_build_channel_graph.py`

加载或手动标注 LA/LB 港口各航道中心线（GeoJSON 格式），构建分叉图（fork graph），存入 `artifacts/channel_graph/`，供多分叉路由模块使用。

### `scripts/10_simulate_online_prediction.py`

从测试集中选取若干完整航次轨迹，模拟逐点输入在线缓冲区的在线预测过程，输出预测轨迹与真实轨迹的对比可视化，验证在线推理逻辑的端到端正确性。

### `scripts/11_run_online_service.py`

启动在线预测服务，从 AIS 数据流（模拟流或真实接入）持续消费记录，输出实时预测结果。

### `scripts/12_incremental_retrain.py`

接受新增数据的日期范围，生成并（可选）执行增量重训计划。当前版本中 `--execute` 参数会触发 `NotImplementedError`，仅 `--plan_only` 有效。

---

## 十九、数据集健康扫描与质量管控补充要求

### 19.1 文件元数据持久化

在执行 `scripts/00_archive_health_check.py` 时，除生成 `archive_health_report.csv` 外，还需同步生成 `artifacts/meta/archive_manifest.json`，记录每个 ZIP 文件的路径、OS 修改时间戳和文件字节大小。该清单文件有三个工程用途：第一，当 MarineCadastre 未来发布数据修订版本时，可通过对比文件大小快速识别需要重新处理的日期；第二，在离线增量重训时，可跳过已处理且文件未变更的日期（通过大小对比而非哈希，降低 I/O 开销）；第三，在多人协作环境下，可通过清单文件验证数据集完整性，确保所有参与方使用同一版本的源数据。

### 19.2 分块读取的内存安全设计

`io/archive_reader.read_zip_csv_chunks` 的实现必须满足以下内存安全要求：任意时刻内存中只存在一个原始 CSV 块（`chunksize` 行）和一个极小的已过滤结果缓冲区，处理完一块后立即释放对应 DataFrame 的引用；禁止在函数内部积累多个块的未过滤原始数据；`chunksize` 参数必须从 `configs/base.yaml` 中读取，禁止在函数签名中以默认参数形式硬编码。在 NVMe SSD 存储环境下，可配置 2–4 个并行进程同时处理不同日期，但必须限制总并行度不超过磁盘 I/O 带宽瓶颈（HDD 环境强制串行处理）。

### 19.3 区域裁剪后的数据规模预期

根据 LA/LB 研究区 bbox 面积与全量数据覆盖面积的比例估算，以及货船+油船两类船型的占比，研究区内目标船型的 AIS 记录在全量数据中约占 **0.1%–0.3%**。因此单日区域切片后的有效记录量预计在 **5,000–30,000 行**之间，全 731 天的研究区有效记录总量约为 **365 万至 2,190 万行**。这一量级在完成区域裁剪后完全可以在后续步骤中以单次内存加载的方式处理，大幅简化了聚类和训练阶段的工程复杂度。

---

## 二十、训练集与测试集时序划分的硬性约束

### 20.1 年度划分方案

本项目强制采用年度时序划分方案：**2023 年全年（365 天）为训练集**，**2024 年前三季度（1 月至 9 月，约 274 天）为验证集**，**2024 年第四季度（10 月至 12 月，约 92 天）为测试集**。该方案保证了训练集和测试集的完全时序不重叠，消除时序泄露风险，同时能验证模型在跨年度场景下的泛化能力。

`configs/eval.yaml` 中的 `train_test_split_strategy: "annual"` 字段固化此方案，所有下游脚本和函数在读取数据日期范围时必须尊重该配置，不得以任何随机采样方式打散年度边界。

### 20.2 禁止的划分方式

**绝对禁止**以下三种划分方式：（1）对所有轨迹点随机采样后划分训练集和测试集——这会导致同一航次的前半段在训练集、后半段在测试集，产生严重的时序泄露；（2）仅按 MMSI 随机分层——这会导致同一船舶的历史轨迹散布在两个集合中，违反时序因果关系；（3）仅按单日为粒度随机选取训练日和测试日——这会破坏季节性分布，使训练集和测试集中的季节分布不一致，掩盖模型的真实泛化误差。

### 20.3 聚类数据与训练数据的来源一致性

**所有聚类工作（CDDTW 四阶流程）必须只在训练集日期范围内（2023 年全年）的有效轨迹上执行**。验证集和测试集中的航次只参与模型评估，不参与任何聚类结构的形成。在在线推理模拟（`scripts/10`）中，测试集轨迹通过判簇逻辑（`cluster_matcher`）匹配到已有的训练集聚类结构，完全模拟真实部署场景下未知新轨迹的预测流程。

---

## 二十一、已知潜在陷阱与防坑策略

以下列出本项目在实现过程中最容易出现的错误类型，以及对应的防坑策略，所有 AI 实现主体必须在开始具体实现前阅读并遵守。

**陷阱一：将不可用编码当作有效角度处理。** `Heading=511`、`COG=360.0` 以及 `SOG=102.3` 若未在最早阶段清洗，将以系统性噪声污染 DTW 计算（511 度和 360 度的欧氏距离计算会产生不合理的高距离值）和 LSTM 输入（511 度的归一化结果会是远超正常范围的极端值）。防坑策略：`preprocess/field_cleaning.py` 中的三个规范化函数必须在整个处理管道的第一步调用，任何其他模块不得假设这些编码已经被清洗。

**陷阱二：在窗口构造时跨越航次边界。** 若不严格限制滑动窗口只在单条 VoyageTrajectory 内部滑动，则窗口的最后几个输入步骤可能来自一条航次，而目标输出来自另一条航次的第一个点，这两个点在物理上可能相距数公里（一次靠泊结束到下次离港开始之间的空间跳变），从而产生严重的样本污染。防坑策略：`window_builder.build_windows_from_trajectory` 只接受单条轨迹的点数组，不接受多条轨迹拼接的全量数据。

**陷阱三：用全局归一化器代替每簇归一化器。** 若所有簇共用一个全局 StandardScaler，则该 scaler 的均值和方差参数会被全体轨迹的统计分布所主导，导致某些运动模式独特的小簇（如速度极低的靠泊引航段）在归一化后特征被大量常规高速航行轨迹"稀释"，使模型难以学习该簇的精细模式。防坑策略：`datasets/scalers.py` 中的 `fit_cluster_scaler` 只在单个簇的训练数据上拟合，每个簇产出独立的 `cluster_{id}.json` scaler 文件。

**陷阱四：在线阶段跳过判簇直接用默认模型。** 若在线预测流程因判簇计算耗时而被简化为"总是用编号最小的簇的模型"或"用所有模型预测后取平均"，则会丧失按航路模式定制化预测的核心能力，预测精度必然大幅下降。防坑策略：`inference/cluster_matcher.py` 的 `match_window_top_k` 函数是在线预测的必经路径，不允许在任何代码路径中绕过。

**陷阱五：将 CDDTW 简化为单次 DBSCAN。** 若聚类步骤被实现为仅对轨迹起终点执行一次 DBSCAN，跳过 DTW 细分和特征轨迹提取，则在相同起终点但路径显著不同的场景（如 LA 港和 LB 港的进港轨迹在起点区域重叠但目的泊位不同）会产生错误的聚类，导致后续模型混淆两种航路的模式。防坑策略：`clustering/cddtw_pipeline.py` 的 `run_cddtw_from_resampled_df` 是聚类的唯一合法入口，不允许任何脚本绕过这一完整流水线直接调用子步骤的部分结果。

**陷阱六：训练集时序泄露。** 若因为忽略年度划分约束而以随机方式选择训练日期，则 2024 年的航路模式信息（例如新增的航线或修改的泊位编排）会渗入训练集，使模型在 2024 年测试集上的表现虚高，无法代表真实部署场景下的泛化能力。防坑策略：`configs/eval.yaml` 中的 `train_year: 2023` 字段是硬约束，所有脚本在执行数据集构建前必须从此配置读取日期边界，不允许以函数参数默认值或命令行参数覆盖这一边界。

**陷阱七：忽略跨日边界的航次拼接。** 若 `scripts/03_build_voyages.py` 逐日处理 clean_points（而非将多日数据合并后统一处理），则进港时间恰好跨越午夜的航次将被错误切分为两条残缺轨迹，后续聚类时两条残缺轨迹都不具备完整的起终点信息，无法正确匹配到任何簇。防坑策略：`scripts/03` 必须以"将全部日期的 clean_points 合并"为第一步操作，在合并后的完整数据集上执行全局时间排序和间隔切分。

---

## 二十二、实施阶段划分与里程碑

**第一阶段（框架与数据工程）**：完成仓库骨架（目录、配置、数据契约）、全部 domain 对象定义、IO 层实现（archive_reader、raw_loader、region_extractor、artifact_store）和 scripts/00–01 的完整实现。里程碑：对指定日期范围成功执行区域裁剪，产出研究区 Parquet 切片，`archive_health_report.csv` 可生成。

**第二阶段（预处理与航次构建）**：完成 preprocess 全层（field_cleaning、quality_filters、stay_points、preprocess_pipeline）、trajectory 全层（segmentation、resampling、geometry、validators）和 scripts/02–03。里程碑：从研究区切片产出经过完整预处理和重采样的 `all_voyages.parquet`，可统计航次数量、轨迹长度分布和过滤比例。

**第三阶段（CDDTW 聚类与数据集）**：完成 clustering 全层（CDDTW 四阶完整实现）、features 层、datasets 层和 scripts/04–05。里程碑：生成可解释的聚类结果（簇数量、各簇成员数、特征轨迹弯曲系数），`cluster_eval/report.json` 中 S(Ci) 值优于或持平单独 DBSCAN 对照。

**第四阶段（模型训练与评估）**：完成 models 层、training 层、evaluation 层和 scripts/06–08。里程碑：RSTPM 测试集位置误差（部分簇）达到与论文量级相符的结果（内河 20 m 级别；LA/LB 港口近海场景预期误差略高，目标为 100 m 量级内），RSTPM 对 GRU 在大部分簇上取得平均位置误差的优势。

**第五阶段（在线推理与多分叉）**：完成 inference 全层、routing 层和 scripts/09–11。里程碑：在线模拟回放（scripts/10）的端到端预测结果与离线评估（scripts/08）结果一致，多分叉评分机制能正确区分 LA 港和 LB 港的进港分支。

**第六阶段（增量重训闭环）**：实现 `pipelines/retrain_pipeline.py` 的完整增量重训逻辑（替换 `NotImplementedError` 占位），完成 scripts/12。里程碑：在新增 30 天历史数据后，可触发增量处理→重聚类（仅影响相关簇）→重训练→注册表版本升级的完整闭环，新版本模型可在线热切换。

---

*方案报告结束。本报告作为后续所有工程 AI 实现的唯一权威参考文档，代码实现与本报告的任何实质性偏差须显式记录并经评审确认后方可实施。*
