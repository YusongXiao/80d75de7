"""Label Studio ML Backend 服务（符合 /health、/setup、/predict 公开预测后端协议）。

挂载 YOLO 检测模型 + PaddleOCR 识别模型，为 Label Studio 批量导入的待标任务生成
边界框与文本预标注结果，使标注员只需执行“改错”而非全量重画。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from uuid import uuid4

import cv2
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from common import CLASSES, crop_xyxy, normalize_text

# 进程内单例缓存，避免每次 /predict 重复加载权重
_RUNTIME_STATE = {
    "model_version": "uninitialized",
    "detector": None,
    "recognizer": None,
}


def load_models(yolo_weights: str, ocr_weights: str | None, model_version: str) -> None:
    """加载指定版本的 YOLO 检测器与 PaddleOCR 识别器。"""
    from ultralytics import YOLO
    from ocr_model import PaddleCTCRecognizer

    _RUNTIME_STATE["detector"] = YOLO(yolo_weights)
    _RUNTIME_STATE["recognizer"] = PaddleCTCRecognizer(weights_path=Path(ocr_weights) if ocr_weights else None)
    _RUNTIME_STATE["model_version"] = model_version


def predict_single_image(image_path: str, conf: float = 0.25) -> dict:
    """对单张图像执行检测 + 识别，返回 Label Studio 标准 prediction 对象。"""
    detector = _RUNTIME_STATE["detector"]
    recognizer = _RUNTIME_STATE["recognizer"]
    if detector is None or recognizer is None:
        raise RuntimeError("ML Backend 尚未初始化模型权重")

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{image_path}")
    h, w = img.shape[:2]

    det_res = detector.predict(img, conf=conf, verbose=False)[0]
    regions = []
    scores = []
    if det_res.boxes is not None and len(det_res.boxes) > 0:
        xyxy_list = det_res.boxes.xyxy.cpu().tolist()
        conf_list = det_res.boxes.conf.cpu().tolist()
        cls_list = det_res.boxes.cls.cpu().tolist()
        crops = [crop_xyxy(img, box) for box in xyxy_list]
        texts, text_confs = recognizer.predict_batch(crops)

        for box, score, cls_id, text, tconf in zip(xyxy_list, conf_list, cls_list, texts, text_confs):
            x1, y1, x2, y2 = box
            label = CLASSES[int(cls_id)] if int(cls_id) < len(CLASSES) else CLASSES[0]
            rid = uuid4().hex[:10]
            regions.append({
                "id": rid,
                "from_name": "box",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": w,
                "original_height": h,
                "image_rotation": 0,
                "score": float(score),
                "value": {
                    "x": max(0.0, x1) / w * 100.0,
                    "y": max(0.0, y1) / h * 100.0,
                    "width": max(1.0, x2 - x1) / w * 100.0,
                    "height": max(1.0, y2 - y1) / h * 100.0,
                    "rotation": 0,
                    "rectanglelabels": [label],
                },
            })
            regions.append({
                "id": rid,
                "from_name": "transcription",
                "to_name": "image",
                "type": "textarea",
                "original_width": w,
                "original_height": h,
                "image_rotation": 0,
                "score": float(tconf),
                "value": {"text": [normalize_text(text)]},
            })
            scores.append(float(score * tconf))

    return {
        "model_version": _RUNTIME_STATE["model_version"],
        "score": float(sum(scores) / len(scores)) if scores else 0.0,
        "result": regions,
    }


async def health(_: Request) -> JSONResponse:
    return JSONResponse({"status": "UP", "model_version": _RUNTIME_STATE["model_version"]})


async def setup(request: Request) -> JSONResponse:
    body = await request.json() if await request.body() else {}
    return JSONResponse({
        "model_version": _RUNTIME_STATE["model_version"],
        "project": body.get("project"),
        "status": "ok",
    })


async def predict(request: Request) -> JSONResponse:
    body = await request.json()
    tasks = body.get("tasks", [])
    results = []
    for task in tasks:
        img_path = task.get("data", {}).get("image", "")
        results.append(predict_single_image(img_path))
    return JSONResponse({"results": results})


async def webhook(request: Request) -> JSONResponse:
    body = await request.json() if await request.body() else {}
    return JSONResponse({"status": "received", "action": body.get("action", "unknown")})


ml_backend_app = Starlette(routes=[
    Route("/health", health, methods=["GET"]),
    Route("/setup", setup, methods=["POST"]),
    Route("/predict", predict, methods=["POST"]),
    Route("/webhook", webhook, methods=["POST"]),
])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动 Label Studio ML Backend 预标注服务")
    parser.add_argument("--yolo-weights", default=os.getenv("ML_YOLO_WEIGHTS", ""))
    parser.add_argument("--ocr-weights", default=os.getenv("ML_OCR_WEIGHTS", ""))
    parser.add_argument("--model-version", default=os.getenv("ML_MODEL_VERSION", "v0_cold"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9090)
    args = parser.parse_args()
    if not args.yolo_weights:
        raise SystemExit("请通过 --yolo-weights 指定 YOLO 权重路径")
    load_models(args.yolo_weights, args.ocr_weights or None, args.model_version)
    import uvicorn
    uvicorn.run(ml_backend_app, host=args.host, port=args.port, log_level="info")
