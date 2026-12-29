# 自然场景纸质小票识别：数据闭环驱动的模型进化系统

本目录为《人工智能综合实训》课程大作业完整代码、实验结果与学术论文报告。系统围绕自然场景纸质小票关键字段（`date`、`total`、`order_id`）检测与识别任务，基于 **Label Studio 公开 REST API / ML Backend 协议**、**YOLO (`yolo26n.pt`)** 与 **PaddleOCR (`en_PP-OCRv3`)** 构建可度量、可复现的数据闭环进化系统，并通过相同预算下的随机补样对照实验验证数据选样策略的真实收益。

## 目录结构

```text
Assignment/
├── common.py                  # 路径常量、SHA-256 防泄漏/去重工具、脱敏函数与评估指标
├── generate_dataset.py        # 多成像条件小票数据池生成（冷启动/候选池/验证集/锁定测试集）
├── label_config.xml           # Label Studio 标注界面配置（框选 + 每区域文本复核）
├── label_studio_bridge.py     # Label Studio 公开 REST API 客户端与内置同协议轻量服务
├── ml_backend.py              # Label Studio ML Backend 预测后端（/health /setup /predict）
├── data_registry.py           # 数据资产化：脱敏、防泄漏校验、YOLO/PaddleOCR 格式导出与版本快照
├── ocr_model.py               # PaddleOCR PP-OCRv3 CTC 识别微调、评估与 ONNX/INT8 导出
├── train_yolo.py              # YOLO 检测模型 GPU 微调、分条件评估与 ONNX/INT8 导出
├── run_evolution.py           # 3 轮进化闭环 + 随机补样对照 + 预标注基准 + 轻量化对比主脚本
├── replay_eval.py             # 历史模型三元组核验与锁定测试集现场重放评估脚本
├── serve_api.py               # 在线推理、版本准入部署/回滚与异常反馈回流 REST API
├── app_ui.py                  # Streamlit 交互式前端（识别可视化、人工反馈回流、版本回滚）
├── report.md                  # 中文学术论文格式大作业报告（可直接排版至深大考试答题纸）
├── results/                   # 进化账本、模型注册表与轻量化定量基准 JSON
└── img/                       # 全部实验定量图表与多条件脱敏示例图
```

## 快速运行与演示指南

> 使用仓库已有虚拟环境 `/root/Project/AISZU/.venv`，无需新建虚拟环境。

### 1. 现场重放历史模型评估（验证三元组可复现性）

直接核验 `v2_feedback` 或 `v3_feedback` 的「数据集指纹 + 训练配置哈希 + 代码 Commit」及锁定测试集完整性，并重放锁定测试集指标：

```bash
cd /root/Project/AISZU/Assignment
/root/Project/AISZU/.venv/bin/python replay_eval.py --version v2_feedback
/root/Project/AISZU/.venv/bin/python replay_eval.py --version v3_feedback
```

### 2. 启动在线识别与反馈回流演示（答辩现场演示）

**终端 1：启动轻量 Label Studio 兼容 API（可选；若已启动真实 Label Studio，设置 `LABEL_STUDIO_URL` 和 `LABEL_STUDIO_API_KEY` 即可）**

```bash
cd /root/Project/AISZU/Assignment
/root/Project/AISZU/.venv/bin/python label_studio_bridge.py --serve --port 8081
```

**终端 2：启动在线识别、版本切换与反馈回流 API 服务**

```bash
cd /root/Project/AISZU/Assignment
/root/Project/AISZU/.venv/bin/python serve_api.py --port 8000
```

**终端 3：启动 Streamlit 交互式前端界面**

```bash
cd /root/Project/AISZU/Assignment
/root/Project/AISZU/.venv/bin/streamlit run app_ui.py --server.port 8501
```

浏览器打开 `http://127.0.0.1:8501`，即可演示：
1. 在「1. 在线识别与反馈回流」选择小票图像并执行识别，查看检测框、字段文本与推理时延；
2. 标记「有误」、选择错误类型并填写改正文本，点击「提交反馈并一键回流至标注队列」；
3. 在「2. 异常回流队列统计」查看去重后的待重标任务与优先级排序；
4. 在「3. 模型版本切换与回滚」查看准入拦截记录、切换 `onnx_fp32` 轻量化后端或一键回滚。

### 3. 启动 Label Studio ML Backend 预标注后端（可选）

```bash
cd /root/Project/AISZU/Assignment
/root/Project/AISZU/.venv/bin/python ml_backend.py \
  --yolo-weights .workspace/models/v1_feedback/yolo_best.pt \
  --ocr-weights .workspace/models/v1_feedback/ocr_best.pdparams \
  --model-version v1_feedback --port 9090
```

### 4. 重新复现完整 3 轮进化与对照实验

```bash
cd /root/Project/AISZU/Assignment
/root/Project/AISZU/.venv/bin/python run_evolution.py --yolo-epochs 25 --ocr-epochs 5 --budget 18
```

> 说明：YOLO 在 RTX 4060 GPU 上运行（约 15 秒/轮），PaddleOCR 在当前环境为 CPU 版（约 1.5 分钟/轮），全流程 7 组模型与轻量化评测约需 15~18 分钟；已有完整实验输出保存在 `results/` 与 `img/`，可直接用于复核与前端演示。
