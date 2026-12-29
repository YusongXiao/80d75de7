"""数据闭环模型进化系统 —— Streamlit 交互式前端界面。

支持：
1. 在线识别与框选可视化（展示 YOLO 检测框、字段类型、PaddleOCR 文本及单图时延）。
2. 人工反馈控件（正确/有误标记、错误类型选择、可选改正文本）与异常样本一键回流标注队列。
3. 待处理回流队列实时统计（去重次数、优先级排序、错误分布）。
4. 模型版本管理：查看三元组与准入指标、一键切换上线版本/ONNX轻量化模式、一键回滚。
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
import streamlit as st

from common import RAW_DIR, load_json

st.set_page_config(page_title="自然场景小票数据闭环进化系统", layout="wide")


def api_call(base_url: str, method: str, endpoint: str, payload: dict | None = None) -> dict:
    """调用 serve_api.py 公开 REST 接口。"""
    headers = {}
    body = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(base_url.rstrip("/") + endpoint, data=body, headers=headers, method=method)
    with urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def draw_detections(image_bgr: np.ndarray, fields: list[dict]) -> np.ndarray:
    """在图像上绘制检测框、字段类别与识别文本。"""
    canvas = image_bgr.copy()
    colors = {"date": (235, 99, 37), "total": (38, 38, 220), "order_id": (105, 150, 5)}
    for f in fields:
        x1, y1, x2, y2 = [int(v) for v in f["bbox"]]
        color = colors.get(f["label"], (40, 140, 220))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{f['label']}: {f['text']} ({f['det_conf']:.2f})"
        cv2.putText(
            canvas, tag, (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA
        )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


st.title("自然场景纸质小票识别 —— 数据闭环驱动的模型进化系统")

api_url = st.sidebar.text_input("在线推理 API 地址", value="http://127.0.0.1:8000")
try:
    health = api_call(api_url, "GET", "/health")
    st.sidebar.success(
        f"服务在线 | 当前模型：{health['active_version']} ({health['runtime_mode']})\n\n"
        f"待处理回流任务：{health['pending_reflow_count']} 条"
    )
except Exception as exc:
    st.sidebar.error(f"无法连接 API ({api_url})，请先启动 `serve_api.py`。\n错误：{exc}")
    st.stop()

tab_infer, tab_queue, tab_models = st.tabs([
    "1. 在线识别与反馈回流",
    "2. 异常回流队列统计",
    "3. 模型版本切换与回滚",
])

# ---------------- Tab 1: 在线识别与人工反馈 ----------------
with tab_infer:
    col_left, col_right = st.columns([1.1, 1.0])

    with col_left:
        st.subheader("输入图像选择")
        input_mode = st.radio("图像来源", ["内置多条件测试样本", "上传本地小票图片"], horizontal=True)
        img_bgr = None
        img_name = "sample.jpg"

        if input_mode == "内置多条件测试样本":
            test_ann = RAW_DIR / "locked_test" / "annotations.json"
            if test_ann.exists():
                records = load_json(test_ann)
                cond = st.selectbox("按成像条件筛选", ["shadow_lowlight", "tilt_skew", "faded_blur", "normal"])
                filtered = [r for r in records if r["condition"] == cond]
                chosen = st.selectbox("选择测试小票", filtered, format_func=lambda r: f"{r['id']} ({r['condition']})")
                img_path = RAW_DIR / chosen["image_path"]
                img_bgr = cv2.imread(str(img_path))
                img_name = chosen["image"]
        else:
            up = st.file_uploader("上传 JPG / PNG 图片", type=["jpg", "jpeg", "png"])
            if up is not None:
                arr = np.frombuffer(up.read(), np.uint8)
                img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                img_name = up.name

        if img_bgr is not None:
            if st.button("执行识别", type="primary"):
                _, enc = cv2.imencode(".jpg", img_bgr)
                b64 = base64.b64encode(enc.tobytes()).decode("ascii")
                snap = api_call(api_url, "POST", "/predict", {"image_base64": b64, "filename": img_name})
                st.session_state["last_snapshot"] = snap
                st.session_state["last_image"] = img_bgr

            snap = st.session_state.get("last_snapshot")
            if snap is not None and st.session_state.get("last_image") is not None:
                vis = draw_detections(st.session_state["last_image"], snap["fields"])
                st.image(vis, caption=f"识别结果 | 模型：{snap['model_version']} ({snap['runtime_mode']}) | 时延：{snap['latency_ms']} ms", use_container_width=True)
            else:
                st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="待识别原图", use_container_width=True)

    with col_right:
        st.subheader("结构化识别结果与人工反馈")
        snap = st.session_state.get("last_snapshot")
        if snap is None:
            st.info("请点击左侧「执行识别」查看检测框、字段文本并提交反馈。")
        else:
            st.caption(f"快照编号：`{snap['prediction_id']}` | 推理时延：`{snap['latency_ms']} ms`")
            if snap["fields"]:
                st.dataframe(snap["fields"], use_container_width=True)
            else:
                st.warning("当前模型未检出任何字段，建议标记为漏检并回流标注队列。")

            st.divider()
            st.markdown("#### 人工纠错反馈与一键回流")
            verdict = st.radio("识别结果是否正确？", ["有误（回流重标）", "正确（记录正样本）"], horizontal=True)
            is_correct = verdict.startswith("正确")

            error_map = {
                "漏检 / 缺失关键字段": "missed_box",
                "字符误识 / 小数点或数字错误": "ocr_misread",
                "检测框定位偏差": "wrong_box",
                "阴影 / 低照度 / 褪色模糊干扰": "shadow_blur_interference",
                "倾斜旋转畸变导致识别错误": "tilt_distortion",
            }
            err_label = st.selectbox("错误类型", list(error_map.keys()), disabled=is_correct)
            corrected_text = st.text_input("可选改正文本（例如 total=$48.50）", disabled=is_correct)

            if st.button("提交反馈并一键回流至标注队列", type="primary"):
                res = api_call(api_url, "POST", "/feedback", {
                    "prediction_id": snap["prediction_id"],
                    "is_correct": is_correct,
                    "error_type": error_map[err_label],
                    "corrected_text": corrected_text,
                    "push_to_label_studio": True,
                })
                if is_correct:
                    st.success(f"已记录正确反馈！当前待重标队列：{res['pending_reflow_count']} 条。")
                else:
                    dup_tip = "（命中重复上报去重，已提升优先级）" if res["deduplicated"] else "（已生成新回流任务）"
                    st.success(
                        f"回流成功 {dup_tip}\n\n"
                        f"- 去重键：`{res['item']['dedup_key']}`\n"
                        f"- 优先级得分：`{res['item']['priority_score']}`\n"
                        f"- 当前待处理回流任务总数：`{res['pending_reflow_count']}`"
                    )

# ---------------- Tab 2: 异常回流队列统计 ----------------
with tab_queue:
    st.subheader("线上异常回流队列（按优先级降序）")
    q = api_call(api_url, "GET", "/reflow/queue")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("累计反馈事件", q["total_feedback_events"])
    m2.metric("报错反馈数", q["error_events"])
    m3.metric("去重后待重标任务", q["pending_reflow_count"])
    m4.metric("正确反馈数", q["positive_events"])

    if q["queue"]:
        table_rows = [
            {
                "去重键": it["dedup_key"],
                "优先级": it["priority_score"],
                "上报次数": it["report_count"],
                "错误类型": it["error_type"],
                "改正文本": it["corrected_text"],
                "触发模型版本": it["model_version"],
                "状态": it["status"],
            }
            for it in q["queue"]
        ]
        st.dataframe(table_rows, use_container_width=True)
    else:
        st.info("暂无待重标任务，可在「在线识别与反馈回流」页面触发一次错误上报演示。")

# ---------------- Tab 3: 模型版本切换与一键回滚 ----------------
with tab_models:
    st.subheader("模型注册表、准入校验与一键部署 / 回滚")
    meta = api_call(api_url, "GET", "/models")
    active = meta["active_deployment"]
    models = meta["models"]

    st.info(
        f"当前线上激活版本：**{active['active_version']}** | 推理引擎：**{active['runtime_mode']}** | "
        f"历史部署链：`{' -> '.join(active.get('history', []))}`"
    )

    rows = []
    for ver, card in models.items():
        tm = card["locked_test_metrics"]
        rows.append({
            "模型版本": ver,
            "数据策略": card["strategy"],
            "训练图数": card["train_images"],
            "mAP@0.5": tm["yolo_mAP50"],
            "OCR准确率": tm["ocr_accuracy"],
            "CER": tm["ocr_cer"],
            "体积(MB)": card["artifacts"]["total_size_mb"],
            "准入校验": "通过" if card["admission_gate"]["admitted"] else "拦截",
            "代码Commit": card["reproducibility_triplet"]["code_version_git_commit"][:8],
        })
    st.dataframe(rows, use_container_width=True)

    c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
    target_ver = c1.selectbox("选择部署版本", list(models.keys()), index=max(0, len(models) - 1))
    mode_choice = c2.selectbox("推理后端模式", ["native", "onnx_fp32", "onnx_int8"])
    force_flag = c3.checkbox("强制跳过准入校验（仅演示用）", value=False)

    b1, b2 = st.columns(2)
    if b1.button("一键部署所选版本", type="primary"):
        try:
            res = api_call(api_url, "POST", "/models/deploy", {
                "version": target_ver, "runtime_mode": mode_choice, "force": force_flag
            })
            st.success(f"部署成功：{res['deployment']['active_version']} ({res['deployment']['runtime_mode']})")
            st.rerun()
        except Exception as exc:
            st.error(f"部署被拦截或失败：{exc}")

    if b2.button("一键回滚至上一版本"):
        try:
            res = api_call(api_url, "POST", "/models/rollback", {})
            st.warning(f"已回滚至版本：{res['deployment']['active_version']}")
            st.rerun()
        except Exception as exc:
            st.error(f"回滚失败：{exc}")
