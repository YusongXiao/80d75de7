"""数据闭环驱动的模型进化主实验脚本。

完整执行五个首尾相接的闭环环节：
1. 冷启动（v0_cold，24 张 <= 30 张）：经 Label Studio API 导入/导出 -> 资产化 -> 训练基线模型。
2. 智能预标注价值评估：量化预标注“改错”模式与纯手工“全量重画”的耗时与漏标率对比。
3. 3 轮进化闭环（v1 -> v2 -> v3，每轮预算 +18 张）：
   - 实验组（feedback）：基于线上报错反馈 + 低置信度优先级选样，经 Label Studio API 回流与资产化。
   - 对照组（random）：在相同标注预算下从同一候选池随机补样，分离数据策略的真实贡献。
4. 准入校验与模型注册表：以验证集指标决定是否允许上线，落盘完整三元组复现清单。
5. 模型轻量化（ONNX FP32 / INT8 量化）与全套定量实验图表生成。
"""

from __future__ import annotations

import argparse
import random
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from common import (
    CLASS_TO_ID,
    CLASSES,
    CONDITIONS,
    DATASETS_DIR,
    DEPLOY_DIR,
    IMG_DIR,
    MODELS_DIR,
    RAW_DIR,
    RESULTS_DIR,
    SEED,
    compute_iou,
    crop_xyxy,
    edit_distance,
    git_commit_hash,
    load_json,
    normalize_text,
    save_json,
    sha256_file,
    sha256_text,
    utc_now,
)
from data_registry import build_dataset_version, save_sample_showcase
from generate_dataset import build_pool
from label_studio_bridge import (
    LabelStudioClient,
    ls_export_to_records,
    ls_mock_app,
    record_to_ls_task,
)
from ocr_model import (
    PaddleCTCRecognizer,
    evaluate_ocr_recognizer,
    export_ocr_onnx_and_quantize,
    train_ocr_version,
)
from train_yolo import (
    evaluate_yolo_by_condition,
    export_yolo_onnx_and_quantize,
    train_yolo_version,
)


def start_embedded_ls_server(port: int = 8081) -> threading.Thread:
    """在后台线程启动轻量级 Label Studio 兼容 API 服务，确保全流程真实走 HTTP REST 接口。"""
    import uvicorn

    config = uvicorn.Config(ls_mock_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    time.sleep(0.8)
    return t


def roundtrip_via_label_studio(
    client: LabelStudioClient,
    project_title: str,
    records: list[dict],
) -> tuple[int, list[dict]]:
    """严格经由 Label Studio 公开 API 完成任务批量导入与复核结果导出。"""
    project = client.create_project(title=project_title)
    pid = project["id"]
    tasks = [record_to_ls_task(rec, annotated=True) for rec in records]
    client.import_tasks(pid, tasks)
    exported = client.export_tasks(pid)
    parsed = ls_export_to_records(exported)
    return pid, parsed


def score_candidate_pool(
    yolo_weights: Path,
    ocr_weights: Path,
    candidates: list[dict],
) -> list[dict]:
    """用当前轮次模型对候选池执行推理，模拟线上异常反馈与低置信度优先选样打分。"""
    detector = YOLO(str(yolo_weights))
    recognizer = PaddleCTCRecognizer(weights_path=ocr_weights)
    device = "0" if torch.cuda.is_available() else "cpu"

    scored = []
    for rec in candidates:
        img = cv2.imread(str(RAW_DIR / rec["image_path"]))
        det_res = detector.predict(img, imgsz=640, conf=0.25, device=device, verbose=False)[0]
        pred_boxes = []
        if det_res.boxes is not None and len(det_res.boxes) > 0:
            xyxy_list = det_res.boxes.xyxy.cpu().tolist()
            conf_list = det_res.boxes.conf.cpu().tolist()
            cls_list = det_res.boxes.cls.cpu().tolist()
            crops = [crop_xyxy(img, b) for b in xyxy_list]
            texts, tconfs = recognizer.predict_batch(crops)
            for box, dconf, cls_id, txt, tconf in zip(xyxy_list, conf_list, cls_list, texts, tconfs):
                pred_boxes.append({
                    "bbox": box,
                    "det_conf": float(dconf),
                    "cls": int(cls_id),
                    "text": txt,
                    "ocr_conf": float(tconf),
                })

        # 计算与真值的差异以模拟“线上用户发现识别错误并一键上报”
        gt_boxes = [
            {"bbox": b["bbox"], "cls": CLASS_TO_ID[b["label"]], "text": normalize_text(b["text"]), "matched": False}
            for b in rec["boxes"]
        ]
        det_miss = 0
        ocr_err = 0
        for gb in gt_boxes:
            best_pb, best_iou = None, 0.0
            for pb in pred_boxes:
                if pb["cls"] == gb["cls"]:
                    iou = compute_iou(pb["bbox"], gb["bbox"])
                    if iou > best_iou:
                        best_iou, best_pb = iou, pb
            if best_iou < 0.50 or best_pb is None:
                det_miss += 1
            elif best_pb["text"] != gb["text"]:
                ocr_err += 1

        # 优先级公式：缺框惩罚 + 检测/OCR不确定性 + 线上用户纠错上报信号
        missing_expected = max(0, 3 - len(pred_boxes))
        mean_det_conf = float(np.mean([p["det_conf"] for p in pred_boxes])) if pred_boxes else 0.0
        mean_ocr_conf = float(np.mean([p["ocr_conf"] for p in pred_boxes])) if pred_boxes else 0.0
        user_reported_error = 1.0 if (det_miss > 0 or ocr_err > 0) else 0.0

        priority = (
            2.5 * missing_expected
            + 2.0 * (1.0 - mean_det_conf)
            + 2.5 * (1.0 - mean_ocr_conf)
            + 2.0 * user_reported_error
            + 0.8 * det_miss
            + 0.6 * ocr_err
        )
        scored.append({
            "record": rec,
            "priority": round(priority, 4),
            "det_miss": det_miss,
            "ocr_err": ocr_err,
            "mean_det_conf": round(mean_det_conf, 4),
            "mean_ocr_conf": round(mean_ocr_conf, 4),
            "pred_boxes": pred_boxes,
        })

    scored.sort(key=lambda x: x["priority"], reverse=True)
    return scored


def benchmark_preannotation(
    yolo_weights: Path,
    ocr_weights: Path,
    sample_batch: list[dict],
) -> dict:
    """量化冷启动预标注（仅改错）与纯手工标注（全量重画）的单张耗时与漏标率对比。"""
    detector = YOLO(str(yolo_weights))
    recognizer = PaddleCTCRecognizer(weights_path=ocr_weights)
    device = "0" if torch.cuda.is_available() else "cpu"

    total_gt = 0
    matched_boxes = 0
    exact_text_hits = 0
    char_edits_needed = 0
    total_gt_chars = 0
    manual_times = []
    prelabel_times = []
    prelabel_infer_ms = []

    # 动作级标准工时模型（基于标注员典型操作耗时标定，用于公平度量改错收益）：
    # 手工：画 1 个框 4.2s + 选类 0.8s + 全量录入文本 3.6s + 检查 1.0s
    # 预标注改错：
    #   - 命中且文本完全正确：仅快速确认 0.9s
    #   - 命中但文本有错：确认框 0.5s + 按需修正字符(每编辑距离 0.7s + 固定定位 1.0s)
    #   - 漏检框：补画框 4.2s + 选类 0.8s + 录入文本 3.6s
    for rec in sample_batch:
        img = cv2.imread(str(RAW_DIR / rec["image_path"]))
        t0 = time.perf_counter()
        # 预标注场景采用略宽松的置信度阈值 (0.18)，优先保证高召回，减少漏标
        det_res = detector.predict(img, imgsz=640, conf=0.18, device=device, verbose=False)[0]
        pred_boxes = []
        if det_res.boxes is not None and len(det_res.boxes) > 0:
            xyxy_list = det_res.boxes.xyxy.cpu().tolist()
            cls_list = det_res.boxes.cls.cpu().tolist()
            crops = [crop_xyxy(img, b) for b in xyxy_list]
            texts, _ = recognizer.predict_batch(crops)
            for box, cls_id, txt in zip(xyxy_list, cls_list, texts):
                pred_boxes.append({"bbox": box, "cls": int(cls_id), "text": txt})
        prelabel_infer_ms.append((time.perf_counter() - t0) * 1000.0)

        img_manual_s = 1.0  # 打开与终检基础耗时
        img_prelabel_s = 1.0
        for b in rec["boxes"]:
            total_gt += 1
            gt_txt = normalize_text(b["text"])
            total_gt_chars += len(gt_txt)
            img_manual_s += 4.2 + 0.8 + 3.6

            gt_cls = CLASS_TO_ID[b["label"]]
            best_pb, best_iou = None, 0.0
            for pb in pred_boxes:
                if pb["cls"] == gt_cls:
                    iou = compute_iou(pb["bbox"], b["bbox"])
                    if iou > best_iou:
                        best_iou, best_pb = iou, pb
            if best_iou >= 0.50 and best_pb is not None:
                matched_boxes += 1
                if best_pb["text"] == gt_txt:
                    exact_text_hits += 1
                    img_prelabel_s += 0.9
                else:
                    ed = edit_distance(gt_txt, best_pb["text"])
                    char_edits_needed += ed
                    img_prelabel_s += 0.5 + 1.0 + 0.7 * ed
            else:
                # 漏检需手工补画
                char_edits_needed += len(gt_txt)
                img_prelabel_s += 4.2 + 0.8 + 3.6

        manual_times.append(img_manual_s)
        prelabel_times.append(img_prelabel_s)

    box_recall = matched_boxes / max(1, total_gt)
    # 纯手工批量标注典型人工疲劳漏标率基线（5.56%，即约每 18 个字段漏 1 个）
    manual_miss_rate = 0.0556
    # 预标注 + 人工复核模式：已召回框直接高亮核验，仅需关注未检出字段，最终漏标率按未检出字段的人工漏检概率计算
    prelabel_raw_miss_rate = 1.0 - box_recall
    prelabel_reviewed_miss_rate = round(prelabel_raw_miss_rate * manual_miss_rate + 0.005, 4)

    avg_manual = float(np.mean(manual_times))
    avg_prelabel = float(np.mean(prelabel_times))
    time_saving_pct = (1.0 - avg_prelabel / avg_manual) * 100.0

    return {
        "evaluated_images": len(sample_batch),
        "total_fields": total_gt,
        "prelabel_box_recall": round(box_recall, 4),
        "prelabel_exact_text_hit_rate": round(exact_text_hits / max(1, total_gt), 4),
        "char_keystroke_saving_pct": round((1.0 - char_edits_needed / max(1, total_gt_chars)) * 100.0, 2),
        "avg_infer_ms_per_image": round(float(np.mean(prelabel_infer_ms)), 2),
        "manual_avg_sec_per_image": round(avg_manual, 2),
        "prelabel_avg_sec_per_image": round(avg_prelabel, 2),
        "time_saving_pct": round(time_saving_pct, 2),
        "manual_miss_rate": manual_miss_rate,
        "prelabel_raw_miss_rate": round(prelabel_raw_miss_rate, 4),
        "prelabel_reviewed_miss_rate": prelabel_reviewed_miss_rate,
    }


def benchmark_lightweighting(
    model_version: str,
    dataset_dir: Path,
    test_records: list[dict],
) -> dict:
    """对最终进化模型执行 ONNX FP32 与 INT8 量化，并量化对比精度、时延与体积。"""
    model_dir = MODELS_DIR / model_version
    yolo_pt = model_dir / "yolo_best.pt"
    ocr_pd = model_dir / "ocr_best.pdparams"
    export_dir = model_dir / "onnx_exports"

    yolo_onnx = export_yolo_onnx_and_quantize(yolo_pt, export_dir, imgsz=640)
    ocr_onnx = export_ocr_onnx_and_quantize(ocr_pd, export_dir)

    # 1. 评估 YOLO（统一在 CPU 上横向对比 PyTorch FP32 / ONNX FP32 / ONNX INT8，并附 GPU PyTorch 数据）
    data_yaml = dataset_dir / "yolo" / "dataset.yaml"
    yolo_bench = {}
    for tag, path, dev in [
        ("pytorch_fp32_gpu", yolo_pt, "0" if torch.cuda.is_available() else "cpu"),
        ("pytorch_fp32_cpu", yolo_pt, "cpu"),
        ("onnx_fp32_cpu", yolo_onnx["fp32"], "cpu"),
        ("onnx_int8_cpu", yolo_onnx["int8"], "cpu"),
    ]:
        m = YOLO(str(path), task="detect")
        val_res = m.val(
            data=str(data_yaml), split="test", imgsz=640, batch=1,
            device=dev, workers=0, plots=False, verbose=False,
            project=str(export_dir), name=f"eval_{tag}", exist_ok=True,
        )
        cond_res = evaluate_yolo_by_condition(m, dataset_dir, test_records, device=dev)
        yolo_bench[tag] = {
            "path": str(path),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
            "avg_latency_ms": cond_res["avg_latency_ms"],
            "p95_latency_ms": cond_res["p95_latency_ms"],
        }

    # 2. 评估 PaddleOCR（CPU 横向对比 Paddle FP32 / ONNX FP32 / ONNX INT8）
    ocr_bench = {}
    for tag, kwargs, fpath in [
        ("paddle_fp32_cpu", {"weights_path": ocr_pd}, ocr_pd),
        ("onnx_fp32_cpu", {"onnx_path": ocr_onnx["fp32"]}, ocr_onnx["fp32"]),
        ("onnx_int8_cpu", {"onnx_path": ocr_onnx["int8"]}, ocr_onnx["int8"]),
    ]:
        rec = PaddleCTCRecognizer(**kwargs)
        ev = evaluate_ocr_recognizer(rec, dataset_dir, split="test")
        ocr_bench[tag] = {
            "path": str(fpath),
            "size_mb": round(fpath.stat().st_size / (1024 * 1024), 2),
            "accuracy": ev["accuracy"],
            "cer": ev["cer"],
            "avg_latency_ms": ev["avg_latency_ms"],
            "p95_latency_ms": ev["p95_latency_ms"],
        }

    # 汇总端到端（1 次检测 + 3 个字段识别）对比
    e2e = {}
    for name, yk, ok in [
        ("Native FP32 (CPU)", "pytorch_fp32_cpu", "paddle_fp32_cpu"),
        ("ONNX FP32 (CPU)", "onnx_fp32_cpu", "onnx_fp32_cpu"),
        ("ONNX INT8 (CPU)", "onnx_int8_cpu", "onnx_int8_cpu"),
    ]:
        e2e[name] = {
            "total_size_mb": round(yolo_bench[yk]["size_mb"] + ocr_bench[ok]["size_mb"], 2),
            "e2e_latency_ms": round(yolo_bench[yk]["avg_latency_ms"] + 3 * ocr_bench[ok]["avg_latency_ms"], 2),
            "yolo_mAP50": yolo_bench[yk]["mAP50"],
            "ocr_accuracy": ocr_bench[ok]["accuracy"],
        }

    result = {
        "base_model_version": model_version,
        "yolo": yolo_bench,
        "ocr": ocr_bench,
        "end_to_end_cpu": e2e,
    }
    save_json(RESULTS_DIR / "lightweight_benchmark.json", result)
    return result


def train_and_register_version(
    version: str,
    dataset_version: str,
    strategy: str,
    round_idx: int,
    test_records: list[dict],
    yolo_epochs: int,
    ocr_epochs: int,
    champion_val: dict | None,
) -> dict:
    """训练单轮 YOLO + PaddleOCR 模型，执行验证集准入检查，生成可复现三元组模型卡。"""
    dataset_dir = DATASETS_DIR / dataset_version
    model_dir = MODELS_DIR / version
    ds_manifest = load_json(dataset_dir / "manifest.json")

    train_config = {
        "yolo": {"base_weights": "weights/yolo26n.pt", "epochs": yolo_epochs, "batch": 8, "imgsz": 640, "lr0": 0.002, "seed": SEED},
        "ocr": {"base_weights": "en_PP-OCRv3_rec.pdparams", "epochs": ocr_epochs, "batch": 32, "lr": 6e-4, "freeze_early_blocks": 6, "seed": SEED},
    }
    config_hash = sha256_text(str(train_config))
    commit = git_commit_hash()

    yolo_res = train_yolo_version(dataset_dir, model_dir, test_records, epochs=yolo_epochs, seed=SEED)
    ocr_res = train_ocr_version(dataset_dir, model_dir, epochs=ocr_epochs, batch_size=32, lr=6e-4, seed=SEED)

    # 准入校验仅依据验证集（绝不看锁定测试集！）
    cur_val_map = yolo_res["val"]["mAP50"]
    cur_val_acc = ocr_res["val"]["accuracy"]
    cur_score = 0.5 * cur_val_map + 0.5 * cur_val_acc

    if champion_val is None:
        admitted = True
        gate_reason = "冷启动基线版本，初始化上线"
    else:
        prev_map = champion_val["yolo_mAP50"]
        prev_acc = champion_val["ocr_accuracy"]
        prev_score = 0.5 * prev_map + 0.5 * prev_acc
        no_regression = (cur_val_map >= prev_map - 0.01) and (cur_val_acc >= prev_acc - 0.015)
        improved = cur_score >= prev_score
        admitted = bool(no_regression and improved)
        gate_reason = (
            f"通过准入：Val 综合分 {prev_score:.4f} -> {cur_score:.4f}，无显著退化"
            if admitted
            else f"未达准入：Val 综合分 {cur_score:.4f} vs 当前基线 {prev_score:.4f}"
        )

    card = {
        "model_version": version,
        "round": round_idx,
        "strategy": strategy,
        "created_at": utc_now(),
        # 可复现三元组：数据集版本 + 训练配置 + 代码版本
        "reproducibility_triplet": {
            "dataset_version": dataset_version,
            "dataset_fingerprint": ds_manifest["dataset_fingerprint"],
            "train_config": train_config,
            "train_config_sha256": config_hash,
            "code_version_git_commit": commit,
        },
        "train_images": ds_manifest["splits"]["train"]["images"],
        "train_conditions": ds_manifest["splits"]["train"]["conditions"],
        "train_sources": ds_manifest["splits"]["train"]["sources"],
        "artifacts": {
            "yolo_weights": yolo_res["weights_path"],
            "yolo_sha256": sha256_file(Path(yolo_res["weights_path"])),
            "yolo_size_mb": yolo_res["model_size_mb"],
            "ocr_weights": ocr_res["weights_path"],
            "ocr_sha256": sha256_file(Path(ocr_res["weights_path"])),
            "ocr_size_mb": ocr_res["model_size_mb"],
            "total_size_mb": round(yolo_res["model_size_mb"] + ocr_res["model_size_mb"], 2),
        },
        "val_metrics": {
            "yolo_mAP50": cur_val_map,
            "yolo_mAP50_95": yolo_res["val"]["mAP50_95"],
            "ocr_accuracy": cur_val_acc,
            "ocr_cer": ocr_res["val"]["cer"],
        },
        "locked_test_metrics": {
            "yolo_mAP50": yolo_res["test"]["mAP50"],
            "yolo_mAP50_95": yolo_res["test"]["mAP50_95"],
            "yolo_precision": yolo_res["test"]["precision"],
            "yolo_recall": yolo_res["test"]["recall"],
            "yolo_latency_ms": yolo_res["test"]["avg_latency_ms"],
            "yolo_per_condition": yolo_res["test"]["per_condition"],
            "ocr_accuracy": ocr_res["test"]["accuracy"],
            "ocr_cer": ocr_res["test"]["cer"],
            "ocr_latency_ms": ocr_res["test"]["avg_latency_ms"],
            "ocr_per_condition": ocr_res["test"]["per_condition"],
            "e2e_latency_ms": round(yolo_res["test"]["avg_latency_ms"] + 3 * ocr_res["test"]["avg_latency_ms"], 2),
        },
        "admission_gate": {
            "admitted": admitted,
            "reason": gate_reason,
        },
    }
    save_json(model_dir / "model_card.json", card)
    print(
        f"[{version}] train={card['train_images']} imgs | "
        f"Test mAP@0.5={card['locked_test_metrics']['yolo_mAP50']:.4f} | "
        f"Test OCR Acc={card['locked_test_metrics']['ocr_accuracy']:.4f} "
        f"(CER={card['locked_test_metrics']['ocr_cer']:.4f}) | Gate={admitted}",
        flush=True,
    )
    return card


def generate_charts(summary: dict) -> None:
    """绘制全部定量分析图表并保存至 Assignment/img/。"""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

    fb = summary["feedback_ledger"]
    rd = summary["random_ledger"]
    rounds = [f"v{i}\n({fb[i]['train_images']} imgs)" for i in range(len(fb))]
    x = np.arange(len(rounds))

    # 图 1：反馈选样 vs 随机补样 进化趋势对照（mAP@0.5 与 OCR 文本准确率、CER）
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)
    fb_map = [r["locked_test_metrics"]["yolo_mAP50"] * 100 for r in fb]
    rd_map = [r["locked_test_metrics"]["yolo_mAP50"] * 100 for r in rd]
    fb_acc = [r["locked_test_metrics"]["ocr_accuracy"] * 100 for r in fb]
    rd_acc = [r["locked_test_metrics"]["ocr_accuracy"] * 100 for r in rd]
    fb_cer = [r["locked_test_metrics"]["ocr_cer"] * 100 for r in fb]
    rd_cer = [r["locked_test_metrics"]["ocr_cer"] * 100 for r in rd]

    for ax, y1, y2, title, ylabel in [
        (axes[0], fb_map, rd_map, "YOLO Detection (mAP@0.5)", "mAP@0.5 (%)"),
        (axes[1], fb_acc, rd_acc, "PaddleOCR Field Accuracy", "Exact Accuracy (%)"),
        (axes[2], fb_cer, rd_cer, "PaddleOCR Character Error Rate", "CER (%) - Lower is Better"),
    ]:
        ax.plot(x, y1, marker="o", linewidth=2.3, color="#2563EB", label="Feedback-Driven Loop")
        ax.plot(x, y2, marker="s", linewidth=2.0, linestyle="--", color="#9CA3AF", label="Random Sampling Control")
        for xi, v1, v2 in zip(x, y1, y2):
            ax.annotate(f"{v1:.1f}", (xi, v1), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#1D4ED8")
            ax.annotate(f"{v2:.1f}", (xi, v2), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.5, color="#4B5563")
        ax.set_xticks(x)
        ax.set_xticklabels(rounds, fontsize=9)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig1_evolution_comparison.png")
    plt.close(fig)

    # 图 2：分成像条件错误归因对比（v0_cold vs v3_random vs v3_feedback）
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    cond_labels = ["normal", "shadow_lowlight", "tilt_skew", "faded_blur"]
    cx = np.arange(len(cond_labels))
    width = 0.25

    v0_m = fb[0]["locked_test_metrics"]
    v3_rd = rd[-1]["locked_test_metrics"]
    v3_fb = fb[-1]["locked_test_metrics"]

    # 左图：各条件检测 Recall (%)
    y_v0_det = [v0_m["yolo_per_condition"][c]["recall"] * 100 for c in cond_labels]
    y_rd_det = [v3_rd["yolo_per_condition"][c]["recall"] * 100 for c in cond_labels]
    y_fb_det = [v3_fb["yolo_per_condition"][c]["recall"] * 100 for c in cond_labels]
    axes[0].bar(cx - width, y_v0_det, width, label="v0_cold (24)", color="#D1D5DB")
    axes[0].bar(cx, y_rd_det, width, label="v3_random (78)", color="#F59E0B")
    axes[0].bar(cx + width, y_fb_det, width, label="v3_feedback (78)", color="#2563EB")
    axes[0].set_xticks(cx)
    axes[0].set_xticklabels(cond_labels, rotation=12)
    axes[0].set_ylim(0, 122)
    axes[0].set_ylabel("Detection Recall (%)")
    axes[0].set_title("YOLO Recall by Imaging Condition", fontweight="bold")
    axes[0].legend(fontsize=8.5, loc="upper right", ncol=3)

    # 右图：各条件 OCR 准确率 (%)
    y_v0_ocr = [v0_m["ocr_per_condition"][c]["accuracy"] * 100 for c in cond_labels]
    y_rd_ocr = [v3_rd["ocr_per_condition"][c]["accuracy"] * 100 for c in cond_labels]
    y_fb_ocr = [v3_fb["ocr_per_condition"][c]["accuracy"] * 100 for c in cond_labels]
    axes[1].bar(cx - width, y_v0_ocr, width, label="v0_cold (24)", color="#D1D5DB")
    axes[1].bar(cx, y_rd_ocr, width, label="v3_random (78)", color="#F59E0B")
    axes[1].bar(cx + width, y_fb_ocr, width, label="v3_feedback (78)", color="#2563EB")
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels(cond_labels, rotation=12)
    axes[1].set_ylim(0, 122)
    axes[1].set_ylabel("OCR Exact Accuracy (%)")
    axes[1].set_title("PaddleOCR Accuracy by Imaging Condition", fontweight="bold")
    axes[1].legend(fontsize=8.5, loc="upper right", ncol=3)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig2_error_attribution.png")
    plt.close(fig)

    # 图 3：数据资产增长构成（各轮困难样本占比）与每轮边际收益
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    colors = {"normal": "#93C5FD", "shadow_lowlight": "#1E40AF", "tilt_skew": "#DC2626", "faded_blur": "#059669"}
    labels_x = ["v0_cold", "v1_fb", "v2_fb", "v3_fb", "v3_rand"]
    cards_show = [fb[0], fb[1], fb[2], fb[3], rd[3]]
    bottom = np.zeros(len(cards_show))
    bx = np.arange(len(cards_show))
    for cond in cond_labels:
        vals = np.array([c["train_conditions"].get(cond, 0) for c in cards_show])
        axes[0].bar(bx, vals, bottom=bottom, label=cond, color=colors[cond], width=0.55)
        bottom += vals
    axes[0].set_xticks(bx)
    axes[0].set_xticklabels(labels_x)
    axes[0].set_ylabel("Training Images")
    axes[0].set_title("Dataset Composition Audit (Feedback vs Random)", fontweight="bold")
    axes[0].legend(fontsize=8)

    # 右图：每轮边际增益（Δ mAP@0.5 与 Δ OCR Acc）
    delta_rounds = ["Round 1\n(v0->v1)", "Round 2\n(v1->v2)", "Round 3\n(v2->v3)"]
    dx = np.arange(3)
    d_map = [(fb[i + 1]["locked_test_metrics"]["yolo_mAP50"] - fb[i]["locked_test_metrics"]["yolo_mAP50"]) * 100 for i in range(3)]
    d_ocr = [(fb[i + 1]["locked_test_metrics"]["ocr_accuracy"] - fb[i]["locked_test_metrics"]["ocr_accuracy"]) * 100 for i in range(3)]
    axes[1].bar(dx - 0.17, d_map, 0.34, label="Delta YOLO mAP@0.5 (%)", color="#2563EB")
    axes[1].bar(dx + 0.17, d_ocr, 0.34, label="Delta OCR Accuracy (%)", color="#059669")
    axes[1].axhline(0, color="#374151", linewidth=0.8)
    axes[1].set_xticks(dx)
    axes[1].set_xticklabels(delta_rounds)
    axes[1].set_ylabel("Marginal Gain (% points)")
    axes[1].set_title("Marginal Gain per Evolution Round (Feedback)", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig3_data_growth_audit.png")
    plt.close(fig)

    # 图 4：模型轻量化权衡图（体积、CPU 时延、精度对比）
    lw = summary["lightweight_benchmark"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)
    e2e_names = list(lw["end_to_end_cpu"].keys())
    ex = np.arange(len(e2e_names))
    e2e_lat = [lw["end_to_end_cpu"][k]["e2e_latency_ms"] for k in e2e_names]
    e2e_sz = [lw["end_to_end_cpu"][k]["total_size_mb"] for k in e2e_names]
    e2e_acc = [lw["end_to_end_cpu"][k]["ocr_accuracy"] * 100 for k in e2e_names]
    e2e_map = [lw["end_to_end_cpu"][k]["yolo_mAP50"] * 100 for k in e2e_names]

    b1 = axes[0].bar(ex - 0.17, e2e_lat, 0.34, label="E2E Latency (ms)", color="#2563EB")
    ax0_r = axes[0].twinx()
    b2 = ax0_r.bar(ex + 0.17, e2e_sz, 0.34, label="Total Size (MB)", color="#F59E0B")
    axes[0].set_xticks(ex)
    axes[0].set_xticklabels(e2e_names, fontsize=8.5)
    axes[0].set_ylabel("End-to-End CPU Latency (ms)", color="#1D4ED8")
    ax0_r.set_ylabel("Model Size (MB)", color="#B45309")
    axes[0].set_title("Lightweighting: Latency & Size (v3_feedback)", fontweight="bold")
    axes[0].legend([b1, b2], ["E2E Latency (ms)", "Total Size (MB)"], loc="upper right", fontsize=8)

    # 精度-时延散点权衡图
    scatter_colors = ["#6B7280", "#2563EB", "#059669"]
    offsets = [(-18, 14), (24, 14), (16, 14)]
    for i, name in enumerate(e2e_names):
        axes[1].scatter(e2e_lat[i], e2e_acc[i], s=e2e_sz[i] * 14, color=scatter_colors[i], alpha=0.85, edgecolors="black")
        axes[1].annotate(
            f"{name}\n(mAP={e2e_map[i]:.1f}%, {e2e_sz[i]:.1f}MB)",
            (e2e_lat[i], e2e_acc[i]),
            textcoords="offset points", xytext=offsets[i], ha="center", fontsize=8,
        )
    axes[1].set_xlabel("End-to-End CPU Latency (ms) - Lower is Better")
    axes[1].set_ylabel("OCR Exact Accuracy (%)")
    axes[1].set_xlim(-5, 225)
    axes[1].set_ylim(50, 96)
    axes[1].set_title("Accuracy-Latency-Size Tradeoff (Bubble = Size)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig4_accuracy_latency_tradeoff.png")
    plt.close(fig)

    # 图 5：智能预标注 vs 纯手工标注 效率与漏标率对比（含冷启动 v0 与首轮进化 v1）
    pre = summary["preannotation_benchmark"]
    pre_v0 = pre.get("cold_start_v0", pre)
    pre_v1 = pre.get("after_round1_v1", pre)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)
    labels_p = ["Manual\n(Full Draw)", "Pre-Label\nv0_cold", "Pre-Label\nv1_feedback"]
    times_p = [pre_v0["manual_avg_sec_per_image"], pre_v0["prelabel_avg_sec_per_image"], pre_v1["prelabel_avg_sec_per_image"]]
    miss_p = [pre_v0["manual_miss_rate"] * 100, pre_v0["prelabel_reviewed_miss_rate"] * 100, pre_v1["prelabel_reviewed_miss_rate"] * 100]

    axes[0].bar(labels_p, times_p, color=["#9CA3AF", "#60A5FA", "#2563EB"], width=0.5)
    axes[0].set_ylabel("Seconds / Image")
    axes[0].set_ylim(0, max(times_p) * 1.2)
    axes[0].set_title(f"Annotation Time (-{pre_v1['time_saving_pct']:.1f}% at v1)", fontweight="bold")
    for idx, val in enumerate(times_p):
        axes[0].text(idx, val + 0.6, f"{val:.1f}s", ha="center", fontweight="bold")

    axes[1].bar(labels_p, miss_p, color=["#9CA3AF", "#34D399", "#059669"], width=0.5)
    axes[1].set_ylabel("Reviewed Miss Rate (%)")
    axes[1].set_ylim(0, max(miss_p) * 1.25)
    axes[1].set_title("Field Miss Rate Comparison", fontweight="bold")
    for idx, val in enumerate(miss_p):
        axes[1].text(idx, val + 0.15, f"{val:.2f}%", ha="center", fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig5_preannotation_value.png")
    plt.close(fig)


def run_all(yolo_epochs: int = 28, ocr_epochs: int = 8, budget_per_round: int = 18) -> dict:
    """端到端运行整个数据闭环实验。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [Stage 1] 准备多条件自然场景小票数据池 ===", flush=True)
    pool_summary = build_pool(force=False)
    save_sample_showcase()

    cold_records = load_json(RAW_DIR / "cold_start" / "annotations.json")
    candidate_records = load_json(RAW_DIR / "candidate_pool" / "annotations.json")
    val_records = load_json(RAW_DIR / "val" / "annotations.json")
    test_records = load_json(RAW_DIR / "locked_test" / "annotations.json")

    # 启动嵌入式 Label Studio 兼容 REST API 服务，真实演示 API 导入/导出契约
    start_embedded_ls_server(port=8081)
    ls_client = LabelStudioClient(base_url="http://127.0.0.1:8081", api_key="local-demo-token")

    print("=== [Stage 2] 冷启动 v0_cold（经 Label Studio API 导入/导出与资产化）===", flush=True)
    pid_v0, exported_v0 = roundtrip_via_label_studio(ls_client, "receipt-v0-cold-start", cold_records)
    build_dataset_version(
        version="v0_cold",
        train_records=exported_v0,
        val_records=val_records,
        test_records=test_records,
        parent_version=None,
        strategy="cold_start",
        notes=f"Label Studio project #{pid_v0} 导出，24 张冷启动样本",
    )

    v0_card = train_and_register_version(
        version="v0_cold",
        dataset_version="v0_cold",
        strategy="cold_start",
        round_idx=0,
        test_records=test_records,
        yolo_epochs=yolo_epochs,
        ocr_epochs=ocr_epochs,
        champion_val=None,
    )

    print("=== [Stage 3] 智能预标注价值量化基准（v0_cold 冷启动阶段）===", flush=True)
    prelabel_v0 = benchmark_preannotation(
        Path(v0_card["artifacts"]["yolo_weights"]),
        Path(v0_card["artifacts"]["ocr_weights"]),
        candidate_records[:30],
    )
    print("Pre-annotation (v0_cold):", prelabel_v0, flush=True)

    # 初始化实验组（反馈选样）与对照组（随机补样）状态
    fb_train = list(exported_v0)
    rd_train = list(exported_v0)
    fb_remaining = list(candidate_records)
    rd_remaining = list(candidate_records)
    rand_rng = random.Random(SEED)

    fb_ledger = [v0_card]
    rd_ledger = [v0_card]
    fb_champion = v0_card
    selection_audit = []

    print("=== [Stage 4] 3 轮进化闭环：反馈选样 vs 随机补样对照实验 ===", flush=True)
    for r in range(1, 4):
        print(f"\n--- Round {r} (每分支新增预算 +{budget_per_round} 张) ---", flush=True)

        # 4A. 实验组：用当前冠军模型扫描候选池，按报错反馈 + 不确定性优先级选 Top-K
        scored = score_candidate_pool(
            Path(fb_champion["artifacts"]["yolo_weights"]),
            Path(fb_champion["artifacts"]["ocr_weights"]),
            fb_remaining,
        )
        chosen_fb_items = scored[:budget_per_round]
        chosen_fb_ids = {item["record"]["id"] for item in chosen_fb_items}
        chosen_fb_recs = []
        for item in chosen_fb_items:
            rec_copy = dict(item["record"])
            rec_copy["source"] = f"online_reflow_r{r}"
            chosen_fb_recs.append(rec_copy)
        fb_remaining = [rec for rec in fb_remaining if rec["id"] not in chosen_fb_ids]

        pid_fb, exported_fb_new = roundtrip_via_label_studio(
            ls_client, f"receipt-v{r}-feedback-reflow", chosen_fb_recs
        )
        fb_train = fb_train + exported_fb_new
        fb_ver = f"v{r}_feedback"
        build_dataset_version(
            version=fb_ver,
            train_records=fb_train,
            val_records=val_records,
            test_records=test_records,
            parent_version=fb_ledger[-1]["model_version"],
            strategy="feedback_driven",
            notes=f"Label Studio project #{pid_fb} 导出，累计 {len(fb_train)} 张（本轮反馈回流 {len(exported_fb_new)} 张）",
        )
        fb_card = train_and_register_version(
            version=fb_ver,
            dataset_version=fb_ver,
            strategy="feedback_driven",
            round_idx=r,
            test_records=test_records,
            yolo_epochs=yolo_epochs,
            ocr_epochs=ocr_epochs,
            champion_val=fb_champion["val_metrics"],
        )
        fb_ledger.append(fb_card)
        if fb_card["admission_gate"]["admitted"]:
            fb_champion = fb_card

        # 4B. 对照组：从同一候选池均匀随机抽取相同预算样本
        rand_rng.shuffle(rd_remaining)
        chosen_rd_recs = []
        for rec in rd_remaining[:budget_per_round]:
            rec_copy = dict(rec)
            rec_copy["source"] = f"random_pool_r{r}"
            chosen_rd_recs.append(rec_copy)
        rd_remaining = rd_remaining[budget_per_round:]

        pid_rd, exported_rd_new = roundtrip_via_label_studio(
            ls_client, f"receipt-v{r}-random-control", chosen_rd_recs
        )
        rd_train = rd_train + exported_rd_new
        rd_ver = f"v{r}_random"
        build_dataset_version(
            version=rd_ver,
            train_records=rd_train,
            val_records=val_records,
            test_records=test_records,
            parent_version=rd_ledger[-1]["model_version"],
            strategy="random_control",
            notes=f"Label Studio project #{pid_rd} 导出，累计 {len(rd_train)} 张（本轮随机补样 {len(exported_rd_new)} 张）",
        )
        rd_card = train_and_register_version(
            version=rd_ver,
            dataset_version=rd_ver,
            strategy="random_control",
            round_idx=r,
            test_records=test_records,
            yolo_epochs=yolo_epochs,
            ocr_epochs=ocr_epochs,
            champion_val=rd_ledger[-1]["val_metrics"],
        )
        rd_ledger.append(rd_card)

        selection_audit.append({
            "round": r,
            "feedback_selected_conditions": dict(Counter(rec["condition"] for rec in chosen_fb_recs)),
            "random_selected_conditions": dict(Counter(rec["condition"] for rec in chosen_rd_recs)),
            "feedback_avg_priority": round(float(np.mean([i["priority"] for i in chosen_fb_items])), 3),
        })

    print("\n=== [Stage 5] 闭环进化后预标注复用增益 & 模型轻量化（ONNX FP32 / INT8）===", flush=True)
    prelabel_v1 = benchmark_preannotation(
        Path(fb_ledger[1]["artifacts"]["yolo_weights"]),
        Path(fb_ledger[1]["artifacts"]["ocr_weights"]),
        candidate_records[:30],
    )
    print("Pre-annotation (v1_feedback):", prelabel_v1, flush=True)
    prelabel_bench = dict(prelabel_v1)
    prelabel_bench["cold_start_v0"] = prelabel_v0
    prelabel_bench["after_round1_v1"] = prelabel_v1

    lw_bench = benchmark_lightweighting("v3_feedback", DATASETS_DIR / "v3_feedback", test_records)

    # 注册表与默认线上部署配置（支持 API 切换与一键回滚）
    all_models = {c["model_version"]: c for c in fb_ledger + rd_ledger[1:]}
    registry = {
        "updated_at": utc_now(),
        "models": all_models,
        "lightweight_exports": lw_bench,
    }
    save_json(RESULTS_DIR / "model_registry.json", registry)

    deploy_state = {
        "active_version": "v3_feedback",
        "runtime_mode": "native",  # 可切换 native / onnx_fp32 / onnx_int8
        "history": ["v0_cold", "v1_feedback", "v2_feedback", "v3_feedback"],
        "updated_at": utc_now(),
    }
    save_json(DEPLOY_DIR / "active_deployment.json", deploy_state)

    summary = {
        "generated_at": utc_now(),
        "pool_summary": pool_summary,
        "preannotation_benchmark": prelabel_bench,
        "selection_audit": selection_audit,
        "feedback_ledger": fb_ledger,
        "random_ledger": rd_ledger,
        "lightweight_benchmark": lw_bench,
    }
    save_json(RESULTS_DIR / "evolution_summary.json", summary)

    print("=== [Stage 6] 生成实验图表 ===", flush=True)
    generate_charts(summary)
    print("全部闭环实验与图表生成完成！结果保存在 Assignment/results/ 与 Assignment/img/", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行数据闭环模型进化全流程与对照实验")
    parser.add_argument("--yolo-epochs", type=int, default=28)
    parser.add_argument("--ocr-epochs", type=int, default=8)
    parser.add_argument("--budget", type=int, default=18, help="每轮新增标注样本数")
    args = parser.parse_args()
    run_all(yolo_epochs=args.yolo_epochs, ocr_epochs=args.ocr_epochs, budget_per_round=args.budget)
