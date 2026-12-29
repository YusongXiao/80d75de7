"""在线推理、模型版本切换/回滚与异常反馈回流 REST API 服务。

核心接口：
- GET  /health           : 健康检查与当前激活模型状态
- GET  /models           : 查询已注册模型版本、准入状态与复现三元组
- POST /models/deploy    : 按准入校验部署指定模型版本（支持 native / onnx_fp32 / onnx_int8）
- POST /models/rollback  : 一键回滚至上一个已部署模型版本
- POST /predict          : 执行小票关键字段检测+识别，留存原图与预测快照
- POST /feedback         : 接收人工纠错反馈，执行去重、优先级评分并一键回流标注队列
- GET  /reflow/queue     : 查询当前待重标回流队列与统计信息
"""

from __future__ import annotations

import argparse
import base64
import math
import os
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from ultralytics import YOLO

from common import (
    CLASSES,
    DEPLOY_DIR,
    FEEDBACK_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    crop_xyxy,
    load_json,
    normalize_text,
    save_json,
    sha256_file,
    sha256_text,
    utc_now,
)
from label_studio_bridge import LabelStudioClient
from ocr_model import PaddleCTCRecognizer

SNAPSHOTS_DIR = FEEDBACK_DIR / "snapshots"
REFLOW_QUEUE_FILE = FEEDBACK_DIR / "reflow_queue.json"
DEPLOY_STATE_FILE = DEPLOY_DIR / "active_deployment.json"

ERROR_SEVERITY = {
    "missed_box": 3.0,
    "ocr_misread": 2.4,
    "wrong_box": 2.0,
    "shadow_blur_interference": 2.2,
    "tilt_distortion": 2.1,
    "other": 1.5,
}


class ModelServiceManager:
    """线程安全的在线模型加载、切换、回滚与快照推理管理器。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.active_version: str | None = None
        self.runtime_mode: str = "native"
        self.detector: YOLO | None = None
        self.recognizer: PaddleCTCRecognizer | None = None
        self.device: str = "0" if torch.cuda.is_available() else "cpu"
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
        self._load_initial_state()

    def _get_registry(self) -> dict:
        reg_path = RESULTS_DIR / "model_registry.json"
        if reg_path.exists():
            return load_json(reg_path)
        return {"models": {}}

    def _get_deploy_state(self) -> dict:
        if DEPLOY_STATE_FILE.exists():
            return load_json(DEPLOY_STATE_FILE)
        return {"active_version": "v3_feedback", "runtime_mode": "native", "history": ["v3_feedback"], "updated_at": utc_now()}

    def _save_deploy_state(self, state: dict) -> None:
        save_json(DEPLOY_STATE_FILE, state)

    def _load_initial_state(self) -> None:
        state = self._get_deploy_state()
        ver = state.get("active_version")
        mode = state.get("runtime_mode", "native")
        reg = self._get_registry()
        if ver and ver in reg.get("models", {}):
            self._load_weights_unlocked(ver, mode)

    def _load_weights_unlocked(self, version: str, runtime_mode: str) -> None:
        reg = self._get_registry()
        if version not in reg.get("models", {}):
            raise ValueError(f"模型版本不存在：{version}")
        model_dir = MODELS_DIR / version
        if runtime_mode in ("onnx_fp32", "onnx_int8"):
            suffix = "fp32" if runtime_mode == "onnx_fp32" else "int8"
            yolo_path = model_dir / "onnx_exports" / f"yolo_{suffix}.onnx"
            ocr_path = model_dir / "onnx_exports" / f"ocr_{suffix}.onnx"
            if not yolo_path.exists() or not ocr_path.exists():
                raise ValueError(f"版本 {version} 尚未导出 {runtime_mode} 轻量化模型")
            self.detector = YOLO(str(yolo_path), task="detect")
            self.recognizer = PaddleCTCRecognizer(onnx_path=ocr_path)
        else:
            card = reg["models"][version]
            self.detector = YOLO(str(card["artifacts"]["yolo_weights"]))
            self.recognizer = PaddleCTCRecognizer(weights_path=Path(card["artifacts"]["ocr_weights"]))
        self.active_version = version
        self.runtime_mode = runtime_mode

    def deploy(self, version: str, runtime_mode: str = "native", force: bool = False) -> dict:
        """按准入规则切换上线模型版本，并记录部署历史用于回滚。"""
        with self._lock:
            reg = self._get_registry()
            if version not in reg.get("models", {}):
                raise ValueError(f"未知模型版本：{version}")
            card = reg["models"][version]
            if not force and not card.get("admission_gate", {}).get("admitted", False):
                raise PermissionError(f"版本 {version} 未通过验证集准入校验：{card['admission_gate']['reason']}")
            self._load_weights_unlocked(version, runtime_mode)
            state = self._get_deploy_state()
            history = state.get("history", [])
            if not history or history[-1] != version:
                history.append(version)
            new_state = {
                "active_version": version,
                "runtime_mode": runtime_mode,
                "history": history[-20:],
                "updated_at": utc_now(),
            }
            self._save_deploy_state(new_state)
            return new_state

    def rollback(self) -> dict:
        """一键回滚至历史记录中的上一个模型版本。"""
        with self._lock:
            state = self._get_deploy_state()
            history = state.get("history", [])
            if len(history) < 2:
                raise ValueError("部署历史不足 2 个版本，无法执行回滚")
            history.pop()
            target_version = history[-1]
            self._load_weights_unlocked(target_version, "native")
            new_state = {
                "active_version": target_version,
                "runtime_mode": "native",
                "history": history,
                "updated_at": utc_now(),
                "rolled_back_from": state.get("active_version"),
            }
            self._save_deploy_state(new_state)
            return new_state

    def predict(self, image_bgr: np.ndarray, source_name: str = "upload.jpg", conf: float = 0.25) -> dict:
        """执行检测与识别，并留存原图 + 预测快照供后续异常回流关联。"""
        with self._lock:
            if self.detector is None or self.recognizer is None:
                raise RuntimeError("尚未加载任何上线模型，请先运行 run_evolution.py")
            dev = "cpu" if self.runtime_mode.startswith("onnx") else self.device
            t0 = time.perf_counter()
            det_res = self.detector.predict(image_bgr, imgsz=640, conf=conf, device=dev, verbose=False)[0]
            fields = []
            if det_res.boxes is not None and len(det_res.boxes) > 0:
                xyxy_list = det_res.boxes.xyxy.cpu().tolist()
                conf_list = det_res.boxes.conf.cpu().tolist()
                cls_list = det_res.boxes.cls.cpu().tolist()
                crops = [crop_xyxy(image_bgr, b) for b in xyxy_list]
                texts, tconfs = self.recognizer.predict_batch(crops)
                for box, dconf, cls_id, text, tconf in zip(xyxy_list, conf_list, cls_list, texts, tconfs):
                    label = CLASSES[int(cls_id)] if int(cls_id) < len(CLASSES) else CLASSES[0]
                    fields.append({
                        "label": label,
                        "bbox": [round(float(v), 2) for v in box],
                        "det_conf": round(float(dconf), 4),
                        "text": normalize_text(text),
                        "ocr_conf": round(float(tconf), 4),
                    })
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            active_ver = self.active_version
            mode = self.runtime_mode

        # 留存原图与预测快照（不可变），便于事后审计与回流重标
        pred_id = f"pred_{uuid4().hex[:12]}"
        snap_img_path = SNAPSHOTS_DIR / f"{pred_id}.jpg"
        cv2.imwrite(str(snap_img_path), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        img_sha = sha256_file(snap_img_path)

        snapshot = {
            "prediction_id": pred_id,
            "created_at": utc_now(),
            "source_name": source_name,
            "image_path": str(snap_img_path),
            "image_sha256": img_sha,
            "model_version": active_ver,
            "runtime_mode": mode,
            "latency_ms": latency_ms,
            "fields": fields,
        }
        save_json(SNAPSHOTS_DIR / f"{pred_id}.json", snapshot)
        return snapshot


manager = ModelServiceManager()


def _load_reflow_store() -> dict:
    if REFLOW_QUEUE_FILE.exists():
        return load_json(REFLOW_QUEUE_FILE)
    return {"total_feedback_events": 0, "positive_events": 0, "error_events": 0, "items": {}}


def _save_reflow_store(store: dict) -> None:
    save_json(REFLOW_QUEUE_FILE, store)


def _push_reflow_to_label_studio(item: dict) -> int | None:
    """尝试将异常回流任务经公开 REST API 推入 Label Studio 重标注项目。"""
    ls_url = os.getenv("LABEL_STUDIO_URL", "http://127.0.0.1:8081")
    client = LabelStudioClient(base_url=ls_url)
    try:
        projects = client.list_projects()
        reflow_proj = next((p for p in projects if p.get("title") == "receipt-online-reflow-queue"), None)
        if reflow_proj is None:
            reflow_proj = client.create_project("receipt-online-reflow-queue")
        pid = reflow_proj["id"]
        task = {
            "data": {
                "image": item["image_path"],
                "sample_id": item["prediction_id"],
                "source": "online_user_feedback",
                "sha256": item["image_sha256"],
                "error_type": item["error_type"],
                "corrected_text": item["corrected_text"],
                "priority_score": item["priority_score"],
                "model_version": item["model_version"],
            }
        }
        client.import_tasks(pid, [task])
        return pid
    except Exception:
        # 外部标注服务未启动时仅保存在本地回流队列，不阻断在线反馈接口
        return None


def submit_feedback(payload: dict) -> dict:
    """处理用户人工反馈：去重、优先级计算并写入待重标队列。"""
    pred_id = payload.get("prediction_id", "")
    snap_path = SNAPSHOTS_DIR / f"{pred_id}.json"
    if not snap_path.exists():
        raise FileNotFoundError(f"未找到对应的预测快照：{pred_id}")
    snapshot = load_json(snap_path)

    is_correct = bool(payload.get("is_correct", False))
    error_type = str(payload.get("error_type", "ocr_misread"))
    corrected_text = str(payload.get("corrected_text", "")).strip()
    push_ls = bool(payload.get("push_to_label_studio", True))

    store = _load_reflow_store()
    store["total_feedback_events"] += 1

    if is_correct:
        store["positive_events"] += 1
        _save_reflow_store(store)
        return {
            "status": "recorded_positive",
            "prediction_id": pred_id,
            "deduplicated": False,
            "pending_reflow_count": len(store["items"]),
        }

    store["error_events"] += 1
    # 基于「原图哈希 + 错误类型 + 模型版本」生成幂等去重键
    dedup_key = sha256_text(f"{snapshot['image_sha256']}:{error_type}:{snapshot['model_version']}")[:16]
    fields = snapshot.get("fields", [])
    avg_conf = float(np.mean([f["det_conf"] * f["ocr_conf"] for f in fields])) if fields else 0.0
    missing_penalty = max(0, 3 - len(fields)) * 1.2
    base_severity = ERROR_SEVERITY.get(error_type, 1.5)

    if dedup_key in store["items"]:
        item = store["items"][dedup_key]
        item["report_count"] += 1
        item["last_reported_at"] = utc_now()
        if corrected_text:
            item["corrected_text"] = corrected_text
        # 重复上报去重不新增冗余任务，仅提高优先级权重
        item["priority_score"] = round(
            base_severity + missing_penalty + 1.5 * avg_conf + 0.8 * math.log1p(item["report_count"]),
            3,
        )
        deduplicated = True
    else:
        # 高置信度却出错的样本（模型盲区）赋予更高优先级
        priority = round(base_severity + missing_penalty + 1.5 * avg_conf + 0.8 * math.log1p(1), 3)
        item = {
            "dedup_key": dedup_key,
            "prediction_id": pred_id,
            "image_path": snapshot["image_path"],
            "image_sha256": snapshot["image_sha256"],
            "model_version": snapshot["model_version"],
            "error_type": error_type,
            "corrected_text": corrected_text,
            "predicted_fields": fields,
            "report_count": 1,
            "priority_score": priority,
            "status": "pending_relabel",
            "created_at": utc_now(),
            "last_reported_at": utc_now(),
            "label_studio_project_id": None,
        }
        if push_ls:
            item["label_studio_project_id"] = _push_reflow_to_label_studio(item)
        store["items"][dedup_key] = item
        deduplicated = False

    _save_reflow_store(store)
    return {
        "status": "queued_for_relabel",
        "deduplicated": deduplicated,
        "item": item,
        "pending_reflow_count": len(store["items"]),
    }


def get_reflow_queue_summary() -> dict:
    """获取按优先级降序排列的待处理回流队列与统计汇总。"""
    store = _load_reflow_store()
    items = sorted(store["items"].values(), key=lambda x: x["priority_score"], reverse=True)
    err_dist = Counter(i["error_type"] for i in items)
    return {
        "total_feedback_events": store["total_feedback_events"],
        "positive_events": store["positive_events"],
        "error_events": store["error_events"],
        "pending_reflow_count": len(items),
        "error_type_distribution": dict(err_dist),
        "queue": items,
    }


# ---------------- HTTP 路由定义 ----------------

async def ep_health(_: Request) -> JSONResponse:
    q = get_reflow_queue_summary()
    return JSONResponse({
        "status": "UP",
        "active_version": manager.active_version,
        "runtime_mode": manager.runtime_mode,
        "pending_reflow_count": q["pending_reflow_count"],
    })


async def ep_models(_: Request) -> JSONResponse:
    reg = manager._get_registry()
    state = manager._get_deploy_state()
    return JSONResponse({
        "active_deployment": state,
        "models": reg.get("models", {}),
        "lightweight_exports": reg.get("lightweight_exports", {}),
    })


async def ep_deploy(request: Request) -> JSONResponse:
    body = await request.json()
    try:
        state = manager.deploy(
            version=body["version"],
            runtime_mode=body.get("runtime_mode", "native"),
            force=bool(body.get("force", False)),
        )
        return JSONResponse({"status": "deployed", "deployment": state})
    except PermissionError as e:
        return JSONResponse({"error": str(e)}, status_code=403)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


async def ep_rollback(_: Request) -> JSONResponse:
    try:
        state = manager.rollback()
        return JSONResponse({"status": "rolled_back", "deployment": state})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


async def ep_predict(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
        if "image_path" in body:
            p = Path(body["image_path"])
            img = cv2.imread(str(p))
            name = p.name
        elif "image_base64" in body:
            raw = base64.b64decode(body["image_base64"])
            arr = np.frombuffer(raw, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            name = body.get("filename", "upload.jpg")
        else:
            return JSONResponse({"error": "请提供 image_path 或 image_base64"}, status_code=400)
    else:
        form = await request.form()
        upload = form.get("file")
        if upload is None:
            return JSONResponse({"error": "缺少上传文件字段 file"}, status_code=400)
        raw = await upload.read()
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        name = getattr(upload, "filename", "upload.jpg")

    if img is None:
        return JSONResponse({"error": "图像解码失败"}, status_code=400)
    snap = manager.predict(img, source_name=name)
    return JSONResponse(snap)


async def ep_feedback(request: Request) -> JSONResponse:
    body = await request.json()
    try:
        res = submit_feedback(body)
        return JSONResponse(res)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


async def ep_reflow_queue(_: Request) -> JSONResponse:
    return JSONResponse(get_reflow_queue_summary())


app = Starlette(routes=[
    Route("/health", ep_health, methods=["GET"]),
    Route("/models", ep_models, methods=["GET"]),
    Route("/models/deploy", ep_deploy, methods=["POST"]),
    Route("/models/rollback", ep_rollback, methods=["POST"]),
    Route("/predict", ep_predict, methods=["POST"]),
    Route("/feedback", ep_feedback, methods=["POST"]),
    Route("/reflow/queue", ep_reflow_queue, methods=["GET"]),
])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动在线识别、版本管理与反馈回流 API 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
