"""YOLO 检测模型微调、分条件评估与 ONNX 轻量化导出模块。

使用仓库已有预训练权重 weights/yolo26n.pt 在 GPU (RTX 4060) 上微调，
在锁定测试集上统计 mAP@0.5、Precision、Recall、分成像条件检出率、时延与模型体积。
"""

from __future__ import annotations

import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from common import (
    CLASS_TO_ID,
    CLASSES,
    SEED,
    YOLO_BASE_WEIGHTS,
    compute_iou,
    load_json,
    save_json,
)


def evaluate_yolo_by_condition(
    model_or_path: YOLO | Path | str,
    dataset_dir: Path,
    test_records: list[dict],
    conf: float = 0.25,
    iou_thr: float = 0.50,
    device: str | None = None,
) -> dict:
    """在锁定测试集上评估单图推理时延、分成像条件检测召回率与误检数。"""
    model = model_or_path if isinstance(model_or_path, YOLO) else YOLO(str(model_or_path))
    img_dir = dataset_dir / "yolo" / "images" / "test"

    # 预热 2 次以稳定 GPU/CPU 时延测量
    first_img = cv2.imread(str(img_dir / f"{test_records[0]['id']}.jpg"))
    for _ in range(2):
        model.predict(first_img, imgsz=640, conf=conf, device=device, verbose=False)

    latencies = []
    cond_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "gt": 0})
    per_image = []

    for rec in test_records:
        img_path = img_dir / f"{rec['id']}.jpg"
        img = cv2.imread(str(img_path))
        t0 = time.perf_counter()
        pred = model.predict(img, imgsz=640, conf=conf, device=device, verbose=False)[0]
        if device and device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        pred_boxes = []
        if pred.boxes is not None and len(pred.boxes) > 0:
            for xyxy, score, cls_id in zip(
                pred.boxes.xyxy.cpu().tolist(),
                pred.boxes.conf.cpu().tolist(),
                pred.boxes.cls.cpu().tolist(),
            ):
                pred_boxes.append({
                    "bbox": xyxy,
                    "conf": float(score),
                    "cls": int(cls_id),
                })

        gt_boxes = [
            {"bbox": b["bbox"], "cls": CLASS_TO_ID[b["label"]], "matched": False}
            for b in rec["boxes"]
            if b["label"] in CLASS_TO_ID
        ]
        pred_boxes.sort(key=lambda x: x["conf"], reverse=True)

        tp, fp = 0, 0
        for pb in pred_boxes:
            best_iou, best_idx = 0.0, -1
            for idx, gb in enumerate(gt_boxes):
                if gb["matched"] or gb["cls"] != pb["cls"]:
                    continue
                iou = compute_iou(pb["bbox"], gb["bbox"])
                if iou > best_iou:
                    best_iou, best_idx = iou, idx
            if best_iou >= iou_thr and best_idx >= 0:
                gt_boxes[best_idx]["matched"] = True
                tp += 1
            else:
                fp += 1
        fn = sum(1 for gb in gt_boxes if not gb["matched"])

        cs = cond_stats[rec["condition"]]
        cs["tp"] += tp
        cs["fp"] += fp
        cs["fn"] += fn
        cs["gt"] += len(gt_boxes)
        per_image.append({
            "sample_id": rec["id"],
            "condition": rec["condition"],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "pred_count": len(pred_boxes),
        })

    per_condition = {}
    for cond, st in cond_stats.items():
        prec = st["tp"] / max(1, st["tp"] + st["fp"])
        rec_val = st["tp"] / max(1, st["gt"])
        f1 = 2 * prec * rec_val / max(1e-9, prec + rec_val)
        per_condition[cond] = {
            "precision": round(prec, 4),
            "recall": round(rec_val, 4),
            "f1": round(f1, 4),
            "missed_boxes": st["fn"],
            "false_positives": st["fp"],
            "total_gt": st["gt"],
        }

    return {
        "avg_latency_ms": round(float(np.mean(latencies)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        "per_condition": per_condition,
        "per_image": per_image,
    }


def train_yolo_version(
    dataset_dir: Path,
    output_dir: Path,
    test_records: list[dict],
    epochs: int = 30,
    batch: int = 8,
    imgsz: int = 640,
    seed: int = SEED,
) -> dict:
    """在 RTX 4060 GPU 上微调 YOLO 检测器并在验证集与锁定测试集上评估。"""
    device = "0" if torch.cuda.is_available() else "cpu"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / "yolo_run"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    data_yaml = dataset_dir / "yolo" / "dataset.yaml"
    model = YOLO(str(YOLO_BASE_WEIGHTS))
    t0 = time.monotonic()

    # 关闭重度几何/色彩随机增强，以纯粹体现数据闭环选样策略本身带来的分布改善收益
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        seed=seed,
        deterministic=True,
        project=str(output_dir),
        name="yolo_run",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.002,
        patience=epochs,
        amp=False,
        plots=False,
        verbose=False,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=0.0,
        translate=0.02,
        scale=0.05,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        mosaic=0.0,
        mixup=0.0,
        erasing=0.0,
    )
    train_seconds = round(time.monotonic() - t0, 2)

    best_pt = output_dir / "yolo_run" / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = output_dir / "yolo_run" / "weights" / "last.pt"
    saved_pt = output_dir / "yolo_best.pt"
    shutil.copy2(best_pt, saved_pt)

    best_model = YOLO(str(saved_pt))
    val_m = best_model.val(
        data=str(data_yaml), split="val", imgsz=imgsz, batch=batch,
        device=device, workers=0, plots=False, verbose=False,
        project=str(output_dir), name="val_eval", exist_ok=True,
    )
    test_m = best_model.val(
        data=str(data_yaml), split="test", imgsz=imgsz, batch=batch,
        device=device, workers=0, plots=False, verbose=False,
        project=str(output_dir), name="test_eval", exist_ok=True,
    )
    cond_eval = evaluate_yolo_by_condition(best_model, dataset_dir, test_records, device=device)
    size_mb = round(saved_pt.stat().st_size / (1024 * 1024), 2)

    result = {
        "weights_path": str(saved_pt),
        "model_size_mb": size_mb,
        "train_seconds": train_seconds,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "val": {
            "precision": round(float(val_m.box.mp), 4),
            "recall": round(float(val_m.box.mr), 4),
            "mAP50": round(float(val_m.box.map50), 4),
            "mAP50_95": round(float(val_m.box.map), 4),
        },
        "test": {
            "precision": round(float(test_m.box.mp), 4),
            "recall": round(float(test_m.box.mr), 4),
            "mAP50": round(float(test_m.box.map50), 4),
            "mAP50_95": round(float(test_m.box.map), 4),
            "avg_latency_ms": cond_eval["avg_latency_ms"],
            "p95_latency_ms": cond_eval["p95_latency_ms"],
            "per_condition": cond_eval["per_condition"],
        },
    }
    save_json(output_dir / "yolo_metrics.json", result)
    return result


def export_yolo_onnx_and_quantize(
    weights_path: Path,
    export_dir: Path,
    imgsz: int = 640,
) -> dict[str, Path]:
    """将微调后的 YOLO 导出为 ONNX FP32，并执行动态 INT8 权重量化。"""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    export_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    exported = Path(model.export(format="onnx", imgsz=imgsz, simplify=False, opset=13))
    fp32_onnx = export_dir / "yolo_fp32.onnx"
    shutil.copy2(exported, fp32_onnx)

    int8_onnx = export_dir / "yolo_int8.onnx"
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QUInt8,
    )
    return {"fp32": fp32_onnx, "int8": int8_onnx}
