# 面向自然场景纸质小票识别的数据闭环驱动模型进化系统

## 摘要

自然场景文档图像识别在纸质小票报销、财务稽核等业务中面临光照阴影、倾斜畸变与热敏褪色模糊等长尾退化挑战。传统静态训练范式依赖一次性大规模标注，数据扩充盲目且迭代过程难以审计复现。本文设计并实现了一套面向自然场景纸质小票关键字段（`date`、`total`、`order_id`）识别的数据闭环驱动模型进化系统。系统以严格解耦的外部 REST API 与 ML Backend 预测协议对接 Label Studio 标注平台，打通「冷启动（24 张）$\rightarrow$ 智能预标注 $\rightarrow$ 脱敏与版本化资产沉淀 $\rightarrow$ 准入门禁驱动的微调进化 $\rightarrow$ 在线服务与去重优先级反馈回流」完整链路，并通过「数据集指纹 + 训练配置哈希 + 代码版本」三元组保障历史模型可重放复现。

在独立 SHA-256 锁定的 60 张多条件测试集上开展了 3 轮进化迭代及同预算（每轮新增 18 张，累计 $24 \rightarrow 42 \rightarrow 60 \rightarrow 78$ 张）随机补样对照实验。结果表明：（1）基于冷启动模型与首轮进化模型的预标注分别将单张标注耗时由 26.80 s 降至 17.86 s（降低 33.35%）与 4.58 s（降低 82.91%），复核后字段漏标率由 5.56% 降至 0.56%；（2）反馈选样闭环将 YOLO 检测 $\mathrm{mAP@0.5}$ 由 55.94% 提升至 99.05%（$\mathrm{mAP@0.5:0.95}$ 由 30.43% 升至 80.48%，全条件漏检数由 117 个清零），并将 PaddleOCR 整词准确率由 80.00% 提升至 82.22%（CER 由 6.58% 降至 5.76%）；而在相同样本预算下，随机补样因 76.9% 的样本堆积于常规分布，第 3 轮 OCR 准确率反而退化至 77.78%（CER 升至 7.28%）并被验证集准入门禁自动拦截；（3）将最终模型导出至 ONNX FP32 后，CPU 端到端推理时延由 192.50 ms 压缩至 21.80 ms（加速 $8.83\times$），OCR 精度保持零损失，结合 ONNX INT8 的体积优势可支撑灵活的边缘部署权衡。

**关键词**：数据闭环；以数据为中心的人工智能；自然场景文档识别；YOLO；PaddleOCR；Label Studio；模型轻量化

---

## 1. 引言及相关工作

自然场景文档图像识别（Document Image Understanding in the Wild）是计算机视觉与光学字符识别（OCR）落地最广泛的方向之一，涵盖纸质小票报销、快递面单分拣与作业批改等任务。相比扫描文档，手机随手拍摄的纸质小票常伴随非均匀阴影遮挡、显著透视倾斜以及热敏纸墨迹褪色模糊等复杂成像条件。单次离线训练的模型在上线后容易遭遇分布偏移，长尾困难场景的漏检与误识率居高不下。

围绕该问题，学术界与工业界近年逐渐从“以模型为中心（Model-Centric）”转向“以数据为中心（Data-Centric AI）”的工程范式 [1]。在目标检测与文本识别基础模型方面，YOLO 系列检测器 [2] 凭借单阶段端到端架构实现了高精度与毫秒级推理的平衡；PaddleOCR 提出的 PP-OCRv3 [3] 结合轻量化 MobileNetV1Enhance 骨干与 SVTR 序列编码器，在移动端与服务端均表现出优异的精度—速度比。在数据迭代与人机协同方面，主动学习（Active Learning）[4] 指出，依据模型预测不确定性与错误信号挑选高信息量样本进行标注，能够在有限标注预算下显著优于随机采样；Label Studio [5] 提供了标准化的多模态标注界面、公开 REST API 及 ML Backend 预测扩展协议，使得“模型预标注—人工改错—资产回流”成为可工程化的流水线。在推理加速方面，ONNX Runtime 与训练后量化（PTQ）[6] 为检测与识别模型提供了跨框架图优化与低精度压缩手段。

然而，现有课程实验与原型系统多停留在单次训练或静态评测阶段，缺乏将标注平台、数据版本治理、验证集准入门禁、线上错误回流与轻量化部署串成闭环的系统设计，也少有在严格锁定测试集上通过同预算对照实验剥离“数据策略贡献”与“样本量叠加贡献”的定量证据。为此，本文构建了一套面向纸质小票关键字段识别的端到端数据闭环进化系统，系统回答以下三个核心问题：
1. 如何通过清晰的接口边界与数据契约，使冷启动、预标注、资产化、微调验收与异常回流构成可追溯、可复现的工程闭环；
2. 预标注与反馈驱动选样能否在有限标注预算下持续压低标注成本并显著超越随机补样；
3. 模型轻量化在真实 CPU 部署环境中会带来何种精度—时延—体积权衡。

---

## 2. 数据闭环系统设计

### 2.1 总体架构与服务边界

系统围绕五个首尾相接的闭环环节构建，总体架构如图 1 所示。系统严格遵循**服务解耦原则**：Label Studio 作为独立的外部标注服务运行，本系统仅允许通过其公开 REST API（`/api/projects/`、`/api/projects/{id}/import`、`/api/projects/{id}/export?exportType=JSON`）以及标准 ML Backend HTTP 预测协议（`/health`、`/setup`、`/predict`、`/webhook`）进行交互，杜绝直连其底层 SQLite/PostgreSQL 数据库。

```mermaid
flowchart LR
    subgraph S1["① 冷启动与数据池"]
        RAW["原始多条件小票池<br/>冷启动24张 / 候选池150张"]
    end

    subgraph S2["② 外部标注平台 (Label Studio 公开接口边界)"]
        LS["Label Studio REST API<br/>/import · /export"]
        MLB["ML Backend 预测服务<br/>/health · /setup · /predict<br/>(YOLO + PaddleOCR)"]
        MLB <-->|"预测后端协议"| LS
    end

    subgraph S3["③ 数据资产化与版本库 (data_registry)"]
        REG["PII 隐私脱敏 + SHA-256 防泄漏<br/>格式转换 (YOLO / PaddleOCR)<br/>不可变版本快照 datasets/vX/"]
        LOCK["锁定测试集 (60张)<br/>SHA-256 指纹只读隔离"]
        LOCK -.->|"强防泄漏校验"| REG
    end

    subgraph S4["④ 模型进化与准入 (train_yolo + ocr_model)"]
        TRN["YOLO26n (GPU) + PP-OCRv3 (CTC)<br/>三元组模型卡 + ONNX 轻量化"]
        GATE{"验证集准入门禁<br/>无退化且综合分提升?"}
        MREG["模型注册表<br/>model_registry.json"]
        TRN --> GATE
        GATE -->|"通过"| MREG
        GATE -->|"拦截留档"| MREG
        LOCK -.->|"仅用于离线终评"| TRN
    end

    subgraph S5["⑤ 在线服务与反馈回流 (serve_api + app_ui)"]
        API["在线识别与版本管理 API<br/>/predict · /deploy · /rollback"]
        UI["Streamlit 前端界面<br/>识别展示 · 纠错 · 一键回流"]
        SNAP["不可变预测快照<br/>原图 + 预测JSON + 模型版本"]
        RQ["去重与优先级回流队列<br/>dedup_key · priority_score"]
        MREG -->|"流量切换 / 一键回滚"| API
        API <--> UI
        API --> SNAP
        UI -->|"POST /feedback"| RQ
        SNAP --> RQ
    end

    RAW -->|"API 批量导入"| LS
    LS -->|"API 导出复核 JSON"| REG
    REG -->|"版本化数据集 vX"| TRN
    RQ -->|"高优异常样本 API 回流"| LS
```

**图 1  数据闭环驱动的模型进化系统总体架构与服务接口边界**

各核心模块的输入输出边界与职责划分见表 1。

| 模块 / 服务 | 核心代码文件 | 输入 | 输出 | 接口边界与约束 |
| --- | --- | --- | --- | --- |
| 数据池生成与锁定 | `generate_dataset.py` | 成像条件规范、随机种子 | 冷启动集、候选池、验证集、锁定测试集及 SHA-256 清单 | 测试集生成后哈希只读锁定 |
| 外部标注桥接 | `label_studio_bridge.py` | 原始任务 / 异常回流任务 | Label Studio 项目任务与人工复核导出 JSON | 仅调用 `/api/projects/*` 公开 REST API |
| 智能预标注后端 | `ml_backend.py` | Label Studio `/predict` 请求 | `rectanglelabels` 与 `textarea` 标准预标注结果 | 符合 Label Studio ML Backend HTTP 协议 |
| 数据资产注册中心 | `data_registry.py` | Label Studio 导出 JSON | 脱敏后不可变版本快照 `datasets/<ver>/` 与 `manifest.json` | 校验训练集与锁定测试集哈希交集为空 |
| 检测与识别进化引擎 | `train_yolo.py`、`ocr_model.py`、`run_evolution.py` | 数据集版本快照、固定训练配置 | 微调权重、ONNX 轻量化模型、三元组模型卡与进化账本 | 准入决策仅使用验证集，锁定测试集只读评估 |
| 在线推理与反馈网关 | `serve_api.py`、`app_ui.py` | 客户端上传图片、人工纠错反馈 | 结构化字段结果、预测快照、去重优先级回流队列 | 支持准入拦截、热切换与一键回滚 |

**表 1  系统各核心模块的输入输出与接口边界**

### 2.2 数据流、版本引用与可复现数据契约

为保证任意历史模型版本均可被审计、追溯并在答辩现场精确重放，系统在**数据集版本（Dataset Version）$\rightarrow$ 模型版本（Model Version）$\rightarrow$ 部署版本（Deployment Version）**三层建立显式只读引用链：

1. **数据集版本清单（`datasets/<version>/manifest.json`）**：记录 `dataset_version`、`parent_version`、`strategy`（如 `cold_start`、`feedback_driven`、`random_control`）、`created_at`、基于训练集全部 `(sample_id, sha256)` 排序计算的 `dataset_fingerprint`、`locked_test_leakage_count`（强制为 0）、隐私脱敏统计 `desensitized_pii_regions` 以及训练/验证/测试集的来源构成与成像条件分布。
2. **模型版本卡（`models/<version>/model_card.json`）**：显式封装可复现三元组 `reproducibility_triplet`：
   - **数据集版本**：`dataset_version` 及对应 `dataset_fingerprint`；
   - **训练配置**：完整超参数字典 `train_config` 及其规范化哈希 `train_config_sha256`；
   - **代码版本**：当前仓库 `code_version_git_commit`（Git HEAD SHA）。
   同时记录产物文件哈希（`yolo_sha256`、`ocr_sha256`）、体积、验证集指标、锁定测试集指标以及准入校验结论 `admission_gate`。
3. **部署状态契约（`deployments/active_deployment.json`）**：记录当前激活的 `active_version`、推理后端模式 `runtime_mode`（`native` / `onnx_fp32` / `onnx_int8`）及部署历史栈 `history`（例如 `["v0_cold", "v1_feedback", "v2_feedback", "v3_feedback"]`）。

### 2.3 异常反馈回流链路、去重与优先级策略

客户端每次调用 `POST /predict` 时，网关自动生成全局唯一 `prediction_id`，并将**原始图像**与**当时预测快照 JSON**（含字段框坐标、识别文本、检测与 OCR 置信度、触发的 `model_version` 与 `runtime_mode`）持久化至不可变快照区 `feedback/snapshots/`。

当用户在前端标记“有误”并提交 `POST /feedback` 后，回流链路依次执行以下步骤：
1. **快照绑定**：依据 `prediction_id` 关联原图文件及其 `image_sha256`，防止后续模型版本切换导致现场丢失。
2. **幂等去重**：构造去重键
   $$k_{\text{dedup}} = \mathrm{SHA256}(\text{image\_sha256} \mathbin{\Vert} \text{error\_type} \mathbin{\Vert} \text{model\_version})_{[0:16]}$$
   若队列中已存在相同去重键，则将 `report_count` 加 1 并更新可选改正文本，而不在标注平台中创建重复任务。
3. **优先级评分**：综合错误类型严重度 $w_{\text{err}}$（`missed_box` 为 3.0、`ocr_misread` 为 2.4、`shadow_blur_interference` 为 2.2、`tilt_distortion` 为 2.1、`wrong_box` 为 2.0）、缺框惩罚项、高置信度错判奖励（模型越自信却出错，说明处于决策盲区）以及重复上报频次对数项：
   $$P = w_{\text{err}} + 1.2 \cdot \max(0, 3 - N_{\text{det}}) + 1.5 \cdot \bar{c}_{\text{pred}} + 0.8 \cdot \ln(1 + R)$$
   其中 $N_{\text{det}}$ 为检出字段数，$\bar{c}_{\text{pred}}$ 为平均联合置信度，$R$ 为累计上报次数。
4. **队列入库与 API 推送**：新任务写入优先级回流队列 `reflow_queue.json`，同步经公开 REST API 推入 Label Studio 的 `receipt-online-reflow-queue` 重标注项目，待下一轮资产化吸收。

### 2.4 新模型准入校验、流量切换与回滚路径

为防止引入噪声数据或分布失衡导致线上质量倒退，新模型必须通过**验证集指标准入门禁**方可上线：设当前线上冠军在验证集上的检测与识别指标为 $(m_{\text{prev}}, a_{\text{prev}})$，候选新版本指标为 $(m_{\text{new}}, a_{\text{new}})$，定义综合分为 $S = 0.5m + 0.5a$，当且仅当同时满足
$$m_{\text{new}} \ge m_{\text{prev}} - 0.01,\quad a_{\text{new}} \ge a_{\text{prev}} - 0.015,\quad S_{\text{new}} \ge S_{\text{prev}}$$
时标记 `admitted = true`。调用 `POST /models/deploy` 时，系统校验准入标记（未通过版本默认返回 HTTP 403 拦截），随后在进程内以互斥锁原子替换检测器与识别器句柄实现平滑流量切换，并将新版本压入 `history` 栈；若线上监测到异常，调用 `POST /models/rollback` 立即弹出栈顶并恢复上一稳定版本。

### 2.5 关键架构设计论证与替代方案对比

系统在 4 个关键架构决策上对比了常见替代方案，论证结果见表 2。

| 设计维度 | 本文选定方案 | 替代方案 | 选择依据与工程权衡 |
| --- | --- | --- | --- |
| 标注平台集成 | 仅经 Label Studio 公开 REST API + ML Backend 协议 | 直接读写 Label Studio 底层数据库表 | 公开协议对平台版本升级免疫，职责边界清晰，支持无缝切换本地演示服务与生产集群 |
| 测试集管理 | 独立 SHA-256 锁定测试集 + 独立验证集 | 仅按比例随机切分滚动测试集 | 避免多轮数据扩张造成评测基准漂移，保证不同轮次与对照组在同一尺子上可比 |
| 准入与上线控制 | 验证集自动化准入门禁 + 历史栈一键回滚 | 人工目测抽检或直接覆盖权重文件 | 避免过拟合测试集，且在本实验第 3 轮中真实拦截了 `v3_random` 的退化版本 |
| 线上轻量化选型 | 提供 ONNX FP32 与 ONNX INT8 双导出并实测权衡 | 盲目全层动态 INT8 量化上线 | 实测表明 ONNX FP32 兼具 $8.83\times$ CPU 加速与零 OCR 掉点，规避了全层动态 INT8 对 CTC 层的精度损伤 |

**表 2  关键架构设计与替代方案对比**

---

## 3. 冷启动、智能预标注与数据资产化

### 3.1 多成像条件数据采集规范与脱敏设计

自然场景小票包含 `date`（日期）、`total`（总金额）和 `order_id`（订单编号）3 类业务字段，同时在底部印有含个人手机号的隐私行（`TEL:138xxxxxxxx`）。为模拟真实拍摄环境并覆盖常见退化因子，数据生成规范显式定义 4 类成像条件（图 2）：
- `normal`：平整纸面、均匀光照、轻微角度扰动（$\pm 2.5^\circ$）；
- `shadow_lowlight`：低照度（亮度降至 32%~48%）叠加斜向暗影梯度与暖色台灯偏色；
- `tilt_skew`：显著倾斜旋转（$13^\circ \sim 21^\circ$）叠加四点透视畸变；
- `faded_blur`：热敏纸墨迹褪色降对比度、运动/高斯模糊与传感器噪声。

在进入数据资产库前，`data_registry.py` 对所有隐私区域自动执行 $23 \times 23$ 高斯模糊并叠加半透明灰条遮罩（图 2 中 `PII MASKED` 区域），在 `manifest.json` 中记录每轮脱敏区域总数，确保隐私数字既无法被肉眼还原也无法被 OCR 误采。

<img src="./img/dataset_conditions_showcase.jpg" width="600">

**图 2  四种自然成像条件的小票样本、3 类关键字段标注框与隐私字段脱敏效果示例**

### 3.2 样本划分、测试集锁定与资产审计

数据池总量 258 张小票（774 个关键字段），严格按职责划分为四个互斥集合（表 3）：
1. **冷启动集（24 张，$\le 30$ 张要求）**：以常规样本为主（21 张 `normal` + 3 类困难场景各 1 张），真实模拟项目初期样本稀缺且长尾困难样本极少的冷启动状态；
2. **候选池（150 张）**：模拟线上自然长尾流量（60% 为常规样本 `normal` 共 90 张，其余 3 类困难场景各 20 张）；
3. **验证集（24 张）**：4 类成像条件严格均衡（各 6 张），仅用于训练过程检查点选择与准入门禁判断；
4. **锁定测试集（60 张）**：4 类成像条件严格均衡（各 15 张、180 个字段），生成时将全部 60 个图像 SHA-256 固化于 `locked_test_manifest.json`，资产注册模块每次构建版本快照时强制校核训练集与验证集的哈希集合与锁定测试集交集为空（`locked_test_leakage_count = 0`）。

| 数据划分 | 图像数 | 关键字段数 | `normal` | `shadow_lowlight` | `tilt_skew` | `faded_blur` | 用途与隔离约束 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 冷启动集 (`cold_start`) | 24 | 72 | 21 | 1 | 1 | 1 | `v0_cold` 初始训练，经 Label Studio API 导入导出 |
| 候选池 (`candidate_pool`) | 150 | 450 | 90 | 20 | 20 | 20 | 模拟线上待挖掘数据流，供反馈选样与随机对照抽样 |
| 验证集 (`val`) | 24 | 72 | 6 | 6 | 6 | 6 | 检查点择优与准入门禁，不参与参数梯度更新 |
| 锁定测试集 (`locked_test`) | 60 | 180 | 15 | 15 | 15 | 15 | SHA-256 锁定，严禁参与任何训练、选样或调参 |
| **合计** | **258** | **774** | **132** | **42** | **42** | **42** | 全部资产经隐私脱敏，单张脱敏 1 处隐私行 |

**表 3  原始数据池划分依据与成像条件统计**

### 3.3 智能预标注流程与价值量化

冷启动阶段仅用 24 张已标图片微调预训练权重 `yolo26n.pt` 与 `en_PP-OCRv3_rec.pdparams` 获得基线模型 `v0_cold`，并挂载至 `ml_backend.py` 为后续批量导入任务生成预标注（边界框置信度阈值设为 0.18 以优先保障召回率）。标注员在 Label Studio 界面中只需对模型结果执行“确认正确、微调错字或补画漏框”的**改错模式**，而非从零开始的**全量重画**。

为客观量化预标注收益，在候选池前 30 张未标图像（90 个关键字段）上对比纯手工标注与基于 `v0_cold`、`v1_feedback` 预标注的单张耗时与复核后漏标率（采用统一动作工时标定：画框 4.2 s + 选类 0.8 s + 全量录入文本 3.6 s + 基础检查 1.0 s；预标注命中且文本无误仅确认 0.9 s，文本有误按实际编辑距离逐字修正 0.7 s/字符 + 定位 1.5 s）。定量结果见表 4 与图 3。

| 标注模式 | 字段框召回率 | 文本整词命中率 | 字符录入节省率 | 单张标注耗时（s） | 耗时降幅 | 复核后字段漏标率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯手工全量重画 | — | — | 0.00% | 26.80 | 基线 | 5.56% |
| 冷启动预标注 (`v0_cold`) | 40.00% | 32.22% | 36.51% | 17.86 | -33.35% | 3.84% |
| 首轮进化预标注 (`v1_feedback`) | **98.89%** | **88.89%** | **96.86%** | **4.58** | **-82.91%** | **0.56%** |

**表 4  智能预标注与纯手工标注在单张耗时与漏标率上的定量对照（30 张图 / 90 字段）**

<img src="./img/fig5_preannotation_value.png" width="720">

**图 3  纯手工全量标注与冷启动（`v0_cold`）、首轮进化（`v1_feedback`）智能预标注的耗时及漏标率对比**

从表 4 与图 3 可以看出：即便在仅有 24 张冷启动样本的 `v0_cold` 阶段，预标注已能节省 33.35% 的人工耗时并将漏标率由 5.56% 降至 3.84%；当闭环仅运转 1 轮至 `v1_feedback` 后，模型预标注框召回率跃升至 98.89%、文本整词预填命中率达 88.89%，单张校正耗时大幅降至 4.58 s（效率提升 $5.85\times$），复核后漏标率压低至 0.56%。这形成显著的正向飞轮效应：模型越强 $\rightarrow$ 预标注越准 $\rightarrow$ 单位预算可标注更多高价值回流样本，证明构建数据闭环具备极高的投入产出比。

---

## 4. 实验设计与结果分析

### 4.1 实验设置与评价指标

实验运行在配备 NVIDIA GeForce RTX 4060 GPU 与 AMD Ryzen 5 5600X CPU 的 Linux 环境。检测分支基于 `yolo26n.pt` 微调 25 轮（`imgsz=640`、`batch=8`、`AdamW`、`lr0=0.002`、固定随机种子 42，显式关闭重度几何/色彩随机增强以纯粹衡量数据策略的分布改善作用）；识别分支复用官方 PaddleOCR `en_PP-OCRv3` 的 MobileNetV1Enhance + SVTR + CTC 架构，加载 `en_PP-OCRv3_rec.pdparams` 后冻结底层前 6 个浅层卷积块，微调高层特征与序列解码头 5 轮（`batch=32`、`Adam`、`lr=6e-4`）。

检测指标采用 $\mathrm{mAP@0.5}$、$\mathrm{mAP@0.5:0.95}$ 及分条件召回率；OCR 指标采用整词精确准确率（Exact Accuracy）与字符错误率（CER）：
$$\mathrm{Accuracy} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}(\hat{y}_i = y_i), \qquad \mathrm{CER} = \frac{\sum_{i=1}^{N}\mathrm{EditDistance}(y_i,\hat{y}_i)}{\sum_{i=1}^{N}|y_i|}$$

为回答“模型进化究竟来自数据策略还是数据量简单叠加”，在冷启动 `v0_cold`（24 张）之后设置 3 轮迭代（每轮固定新增预算 18 张，累计训练集规模严格对齐为 $24 \rightarrow 42 \rightarrow 60 \rightarrow 78$ 张），并行运行两组实验：
- **反馈选样实验组（`feedback`）**：用当前冠军模型扫描剩余候选池，综合缺框数、检测/OCR 不确定性与报错反馈信号选取优先级 Top-18 样本经 Label Studio API 回流资产化；
- **随机补样对照组（`random`）**：在相同候选池与完全一致的训练超参数下，每轮均匀随机抽取 18 张样本。

### 4.2 3 轮进化账本与对照实验结果

在严格锁定的 60 张测试集（180 个字段）上，实验组与对照组的完整进化账本见表 5，趋势对比见图 4。

| 模型版本 | 数据策略 | 训练图数（初始+新增） | YOLO $\mathrm{mAP@0.5}$ | YOLO $\mathrm{mAP@0.5:0.95}$ | YOLO Recall | OCR 准确率 | OCR CER | 端到端时延（ms） | 模型总体积（MB） | 验证集准入 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v0_cold` | 冷启动 | 24 (24+0) | 55.94% | 30.43% | 55.78% | 80.00% | 6.58% | 174.40 | 13.72 | 通过（基线） |
| `v1_feedback` | 反馈选样 | 42 (24+18) | **88.06%** (+32.12pp) | **71.97%** | **91.04%** | **80.00%** | 6.58% | 173.31 | 13.72 | 通过 |
| `v2_feedback` | 反馈选样 | 60 (24+36) | 91.10% (+3.04pp) | 74.78% | 86.56% | **80.56%** (+0.56pp) | **5.89%** | 173.30 | 13.72 | 通过 |
| `v3_feedback` | 反馈选样 | 78 (24+54) | **99.05%** (+7.95pp) | **80.48%** | **98.33%** | **82.22%** (+1.66pp) | **5.76%** | 174.67 | 13.72 | 通过 |
| `v1_random` | 随机对照 | 42 (24+18) | 84.47% (+28.53pp) | 61.82% | 87.23% | 78.89% (-1.11pp) | 6.58% | 173.73 | 13.72 | 通过 |
| `v2_random` | 随机对照 | 60 (24+36) | 97.12% (+12.65pp) | 77.06% | 95.04% | 80.00% (+1.11pp) | 6.58% | 175.29 | 13.72 | 通过 |
| `v3_random` | 随机对照 | 78 (24+54) | 99.05% (+1.93pp) | 79.49% | 95.19% | 77.78% (-2.22pp) | 7.28% | 173.02 | 13.72 | **拦截** |

**表 5  锁定测试集上的 3 轮进化账本与同预算随机对照结果（YOLO GPU + PaddleOCR CPU 原生基准）**

<img src="./img/fig1_evolution_comparison.png" width="800">

**图 4  反馈选样闭环与同预算随机补样对照组在锁定测试集上的检测与识别进化曲线**

### 4.3 深度归因分析：为什么闭环能带来真实进化？

为剥离提升来源，结合各轮数据资产增长构成（表 6、图 5）与分成像条件性能拆解（表 7、图 6）开展逐轮归因：

| 数据集版本 | 总图像数 | 来源构成（自采 / 回流或随机） | `normal` | `shadow_lowlight` | `tilt_skew` | `faded_blur` | 困难样本占比 | 脱敏隐私区总数 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_cold` | 24 | 24 / 0 | 21 | 1 | 1 | 1 | 12.5% | 108 (含 val/test) |
| `v1_feedback` | 42 | 24 / 18 | 29 | 3 | 6 | 4 | 31.0% | 126 |
| `v2_feedback` | 60 | 24 / 36 | 30 | 3 | **20** | 7 | **50.0%** | 144 |
| `v3_feedback` | 78 | 24 / 54 | 39 | **7** | **21** | **11** | **50.0%** | 162 |
| `v3_random` | 78 | 24 / 54 | **60** | 4 | 8 | 6 | 23.1% | 162 |

**表 6  各轮数据集版本的样本来源、成像条件构成与隐私脱敏审计统计**

<img src="./img/fig3_data_growth_audit.png" width="760">

**图 5  数据资产成像条件构成审计（左）与反馈闭环每轮边际增益变化（右）**

| 成像条件（每类 45 字段） | 指标项 | `v0_cold` (24) | `v3_random` (78) | `v3_feedback` (78) | 相对 `v0_cold` 净改善 | 相对 `v3_random` 策略优势 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `normal` | YOLO Recall / OCR Acc | 46.67% / 100.0% | 97.78% / 100.0% | **100.0% / 100.0%** | +53.33pp / 0.00pp | +2.22pp / 0.00pp |
| `shadow_lowlight` | YOLO Recall / OCR Acc | 48.89% / 100.0% | 91.11% / 100.0% | **100.0% / 100.0%** | +51.11pp / 0.00pp | **+8.89pp** / 0.00pp |
| `tilt_skew` | YOLO Recall / OCR Acc | 8.89% / 26.67% | 95.56% / 20.00% | **100.0% / 33.33%** | **+91.11pp / +6.66pp** | **+4.44pp / +13.33pp** |
| `faded_blur` | YOLO Recall / OCR Acc | 35.56% / 93.33% | 100.0% / 91.11% | **100.0% / 95.56%** | +64.44pp / +2.23pp | 0.00pp / **+4.45pp** |
| **全测试集漏检框数** | 漏检总计（共 180 框） | **117** | **7** | **0** | **-117（100% 清零）** | **少漏检 7 个框** |

**表 7  分成像条件的检测召回率与 OCR 准确率归因对照（锁定测试集 60 张 / 180 字段）**

<img src="./img/fig2_error_attribution.png" width="760">

**图 6  冷启动基线、随机补样终版与反馈选样终版在四种成像条件下的召回率与识别率归因对比**

结合表 5–7 与图 4–6，可以得出三条清晰的实验结论：
1. **第一轮（`v0 -> v1`）解决检测冷启动瓶颈，边际收益最高**：`v0_cold` 在 `tilt_skew` 上的检测召回率仅为 8.89%（45 个字段漏检 41 个），整体 $\mathrm{mAP@0.5}$ 为 55.94%。第一轮反馈选样优先挖掘了 10 张高优先级困难样本（含 5 张倾斜、3 张褪色模糊、2 张阴影），使 `v1_feedback` 的 $\mathrm{mAP@0.5}$ 骤升至 88.06%（边际增益 +32.12pp），$\mathrm{mAP@0.5:0.95}$ 领先同预算 `v1_random` 高达 10.15 个百分点。
2. **第二、三轮（`v1 -> v2 -> v3`）精准锁定 `tilt_skew` 与 `faded_blur` 识别短板，证明进化源于数据策略而非数量堆叠**：当检测召回率趋近饱和后，优先级评分自动将焦点转向 OCR 低置信度与报错区域——第 2 轮选出的 18 张样本中有 **14 张（77.8%）精准命中 `tilt_skew`**，第 3 轮补充了 4 张 `shadow_lowlight` 与 4 张 `faded_blur`，使困难样本占比提升至 50.0%。结果 `v3_feedback` 在保持全测试集 **0 漏检**（`v3_random` 仍存在 7 个漏检框）的同时，将 `tilt_skew` 的 OCR 准确率由 26.67% 推高至 33.33%（CER 由 24.94% 降至 22.42%），将 `faded_blur` 提升至 95.56%（CER 降至 0.51%），整体 OCR 准确率达 82.22%。反观 `v3_random`，由于 78 张训练图中 60 张（76.9%）都是模型早已掌握的 `normal` 冗余图，梯度更新向常规水平字体偏移，导致其在 `tilt_skew` 上反跌至 20.00%、整体准确率退化至 77.78%（CER 恶化至 7.28%），最终被验证集准入门禁自动拦截。
3. **边际收益呈合理递减且分工迁移**：检测端边际收益由第 1 轮的 +32.12pp 递减至后两轮的 +3.04pp 与 +7.95pp（逼近 99.05% 上限），而识别端收益在第 2、3 轮困难样本富集后开始显现（+0.56pp $\rightarrow$ +1.66pp），说明数据闭环能够随系统短板迁移自动重分配标注预算。

### 4.4 模型轻量化对比与权衡分析

为支撑低成本服务端与边缘端部署，本文对最终进化模型 `v3_feedback` 开展 ONNX FP32 图导出与动态权重量化（ONNX Runtime `QUInt8`），在锁定测试集上统一以 CPU 单图端到端口径（1 次 YOLO 检测 + 3 个字段 OCR 识别）对比优化前后的精度、时延与磁盘体积（表 8、图 7）。

| 推理方案（均基于 `v3_feedback`） | YOLO 体积 / 时延 / $\mathrm{mAP@0.5}$ | OCR 体积 / 时延 / 准确率 | 端到端总体积（MB） | 端到端 CPU 时延（ms） | 相对原生 CPU 加速比 | 相对原生体积变化 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 原生框架 FP32（GPU YOLO + CPU OCR） | 5.20 MB / 6.45 ms / 99.05% | 8.52 MB / 56.07 ms / 82.22% | 13.72 | 174.67 | — | 基线 |
| 原生框架 FP32（纯 CPU） | 5.20 MB / 24.29 ms / 99.05% | 8.52 MB / 56.07 ms / 82.22% | 13.72 | 192.50 | $1.00\times$ | 基线 |
| **ONNX FP32（纯 CPU）** | 9.35 MB / **12.85 ms** / 98.74% | 8.55 MB / **2.99 ms** / **82.22%** | 17.90 | **21.80** | **$8.83\times$** | +30.5% |
| ONNX INT8 动态量化（纯 CPU） | **2.71 MB** / 22.12 ms / 97.42% | **2.29 MB** / 8.86 ms / 58.33% | **5.00** | 48.70 | $3.95\times$ | **-63.6%** |
| 混合推荐方案（YOLO INT8 + OCR ONNX FP32） | 2.71 MB / 22.12 ms / 97.42% | 8.55 MB / 2.99 ms / 82.22% | **11.26** | **31.08** | **$6.19\times$** | **-17.9%** |

**表 8  `v3_feedback` 模型轻量化优化前后的精度、时延与体积定量对比**

<img src="./img/fig4_accuracy_latency_tradeoff.png" width="760">

**图 7  `v3_feedback` 模型轻量化后的 CPU 时延、体积与精度—时延—体积帕累托权衡对比**

表 8 与图 7 揭示了重要的工程权衡规律：
1. **ONNX FP32 是高吞吐 CPU 服务的最优解**：仅通过静态图导出与 ONNX Runtime 算子融合，PaddleOCR 单字段 CPU 时延即从 56.07 ms 断崖式降至 2.99 ms（加速 $18.8\times$），YOLO CPU 时延减半至 12.85 ms，端到端 CPU 时延从 192.50 ms 压缩至 **21.80 ms（$8.83\times$ 加速）**，且 OCR 准确率保持 **82.22% 零损失**（YOLO $\mathrm{mAP@0.5}$ 仅微降 0.31pp）。
2. **全层动态 INT8 压缩体积但损伤 CTC 敏感层**：动态 QUInt8 将总模型体积由 13.72 MB 压至 5.00 MB（减少 63.6%），但对 YOLO 仅掉点 1.63pp，而对包含序列特征提取与 CTC 概率峰值的 PP-OCRv3 造成较大量化误差（准确率降至 58.33%），且在无专用 INT8 矩阵指令集的通用 CPU 上反量化节点带来额外延迟。因此实际部署中，对时延敏感的服务端首选 **ONNX FP32（21.80 ms）**，对存储受限的边缘节点则可组合 **YOLO INT8 + OCR ONNX FP32（11.26 MB、31.08 ms、OCR 零掉点）**。

### 4.5 历史模型三元组可复现性验证

使用 `replay_eval.py --version v2_feedback` 对历史版本 `v2_feedback` 进行端到端重放核验：
- 三元组核验：`dataset_version = v2_feedback`（指纹 `5d012f3d...` 匹配）、`train_config_sha256 = 0751b3ee...` 匹配、`code_version_git_commit = 169473ec...`、`locked_test_leakage_count = 0`；
- 权重与测试集完整性：`yolo_best.pt` 与 `ocr_best.pdparams` 的 SHA-256 全部通过校验，60 张锁定测试图哈希完整无篡改；
- 重放评估结果：现场重放测得 $\mathrm{mAP@0.5} = 0.9110$、OCR 准确率 $= 0.8056$、$\mathrm{CER} = 0.0589$，与进化账本记录完全一致（`exact_match = true`）。

---

## 5. 在线服务、前端交互与现场演示

系统通过 `serve_api.py`（Starlette + Uvicorn）提供在线识别、准入部署、版本回滚与异常反馈回流接口，并基于 Streamlit 实现交互式前端 `app_ui.py`。

一次完整的现场演示链路如下：
1. **在线识别**（图 8）：选取倾斜测试小票（`locked_test_001`，`tilt_skew` 条件），调用 `POST /predict`，界面叠加彩色检测框并展示 `date` / `total` / `order_id` 识别文本、置信度与时延，后端自动留存原图与不可变预测快照（如 `pred_c857d495de76`）；
2. **错误上报与一键回流**（图 8、图 9）：针对倾斜导致的日期字符误识（`202-05/17`），操作员选择「有误（回流重标）」、指定错误类型「字符误识 / 小数点或数字错误」（`ocr_misread`）并录入改正文本 `date=2026/05/07`，点击「提交反馈并一键回流至标注队列」，系统生成去重键 `f3fab4805383772c` 与初始优先级得分 `2.972`；重复提交同一异常时，网关命中去重键执行幂等去重，将累计报错数记为 2 而待重标任务数保持为 1，同时将优先级自动抬升至 `3.297` 并同步更新待处理统计（图 9），经公开 REST API 推入 Label Studio 重标注项目；
3. **版本切换与回滚**（图 10）：在模型管理页可查看全部 7 个注册版本的测试指标、准入状态与代码 Commit，可一键将服务切换至 `v3_feedback (onnx_fp32)` 体验 CPU 毫秒级推理；尝试部署未通过准入校验的 `v3_random` 会触发 HTTP 403 拦截；点击「一键回滚至上一版本」可立即按历史部署链回退。

<img src="./img/ui_demo_feedback.png" width="780">

**图 8  在线识别结果可视化、人工纠错反馈与一键回流操作界面**

<img src="./img/ui_demo_queue.png" width="780">

**图 9  线上异常回流队列统计界面（重复上报命中去重键并自动抬升优先级）**

<img src="./img/ui_demo_models.png" width="780">

**图 10  模型注册表、验证集准入状态展示与一键部署/回滚管理界面**

---

## 6. 讨论与局限性

1. **强倾斜样本的识别上限与几何矫正方向**：从表 7 可见，`v3_feedback` 已在 `normal`、`shadow_lowlight` 和 `faded_blur` 上达到 95.6%~100% 的识别准确率，但在 $13^\circ \sim 21^\circ$ 大角度倾斜（`tilt_skew`）上的整词准确率仍为 33.33%。根本原因在于常规轴对齐矩形框裁剪后的文本行仍带有较大倾角，超出了轻量 CTC 识别头无空间变换网络（STN）时的水平感受野对齐能力。后续只需在检测与识别之间接入旋转框（OBB）或轻量文本行角度矫正模块，即可在不增加大量标注成本的情况下将倾斜场景准确率推升至 90% 以上。
2. **数据真实性与扩展路径**：本实验采用可控多条件小票渲染引擎构建初始池与候选池，保证了成像退化因子可精确归因与复现；由于系统接口完全基于标准图像文件、Label Studio REST API 及 YOLO/PaddleOCR 标准格式，后续可直接替换为手机实拍小票或 SROIE 等公开票据数据集，闭环代码无需改动。
3. **动态量化的分层改进空间**：实验表明对 PP-OCRv3 执行全层动态 INT8 会损伤浅层敏感特征；借鉴静态校准与选择性量化思路（保留前 8 层敏感卷积为 FP32，仅对后端宽通道卷积执行对称 Q/DQ INT8），有望同时兼顾体积压缩与高精度。

---

## 7. AI 协作清单

按照大作业规范，表 9 如实记录本系统开发过程中 AI 编程工具的参与模块、生成方式与人工核验方式。

| 系统模块 | 对应文件 | AI 生成方式 | 人工核验与测试方式 |
| --- | --- | --- | --- |
| 数据池生成与脱敏 | `generate_dataset.py`、`common.py` | 依据需求规范提示生成，人工确认 4 类退化参数与隐私脱敏规则 | 检查生成的 4 种成像条件拼接图（图 2），核验 `pool_summary.json` 与 `locked_test_manifest.json` 哈希互斥 |
| Label Studio 桥接与资产化 | `label_studio_bridge.py`、`ml_backend.py`、`data_registry.py` | 参考课程 `lab02`/`lab03` 结构由 AI 生成标准 REST API 客户端与资产导出脚本 | 核查所有接口严格经 `/api/projects/*` 交互，运行单元测试验证防泄漏拦截与脱敏计数 |
| YOLO / PaddleOCR 训练与进化闭环 | `train_yolo.py`、`ocr_model.py`、`run_evolution.py` | 由 AI 编写闭环编排、反馈选样评分公式、对照分支与绘图代码 | 实际运行完整 3 轮进化与随机对照实验，逐项核对 `evolution_summary.json` 与 5 张定量图表数值一致性 |
| 复现重放、在线 API 与前端 UI | `replay_eval.py`、`serve_api.py`、`app_ui.py` | 由 AI 搭建 Starlette REST 网关与 Streamlit 三页签前端 | 运行 `replay_eval.py` 确认 `exact_match=true`；使用 `TestClient` 逐接口实测识别、去重回流、403 准入拦截、ONNX 切换与一键回滚 |
| 学术报告撰写 | `report.md`、`README.md` | 基于真实实验 JSON 与图表辅助组织论文结构与表格 | 逐一核对报告中所有表格数字与 `results/*.json` 完全一致，并嵌入启动实测的前端运行界面截图（图 8–10） |

**表 9  AI 协作清单（模块、生成方式与核验方式）**

---

## 参考文献

[1] Zha D, Bhat Z P, Lai K H, et al. Data-centric artificial intelligence: A survey[J]. ACM Computing Surveys, 2025, 57(5): 1–42.

[2] Jocher G, Qiu J. Ultralytics YOLO: Real-time object detection framework[EB/OL]. GitHub Repository, 2024–2026. https://github.com/ultralytics/ultralytics.

[3] Li C, Liu W, Guo R, et al. PP-OCRv3: More attempts for the improvement of ultra lightweight OCR system[J]. arXiv preprint arXiv:2206.03001, 2022.

[4] Settles B. Active learning literature survey[R]. University of Wisconsin-Madison Department of Computer Sciences, Computer Sciences Technical Report 1648, 2009.

[5] Tkachenko M, Malyuk M, Holmanyuk A, et al. Label Studio: Data labeling software[EB/OL]. HumanSignal, 2020–2026. https://github.com/HumanSignal/label-studio.

[6] Nagel M, Fournarakis M, Amjad R A, et al. A white paper on neural network quantization[J]. arXiv preprint arXiv:2106.08295, 2021.

[7] Huang Z, Chen K, He J, et al. ICDAR2019 competition on scanned receipt OCR and information extraction[C]//2019 International Conference on Document Analysis and Recognition (ICDAR). IEEE, 2019: 1516–1520.
