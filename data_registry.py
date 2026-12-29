"""数据资产化与版本管理模块。

功能：
1. 接收 Label Studio API 导出的标注记录，构建不可变数据集版本快照（datasets/<version>/）。
2. 执行敏感信息（手机号/卡号）高斯模糊脱敏，并写入脱敏审计计数。
3. 强制执行 SHA-256 防泄漏校验，确保锁定测试集样本绝对不会混入训练集或验证集。
4. 自动导出 YOLO 训练格式（images/labels/dataset.yaml）与 PaddleOCR 裁剪识别格式（crops/ocr_*.json）。
5. 生成完整 manifest.json（版本链、样本来源构成、成像条件构成、SHA-256 资产指纹）。
"""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from common import (
    CLASS_TO_ID,
    CLASSES,
    DATASETS_DIR,
    IMG_DIR,
    RAW_DIR,
    crop_xyxy,
    desensitize_image,
    load_json,
    normalize_text,
    save_json,
    sha256_text,
    utc_now,
)


def load_locked_test_hashes() -> set[str]:
    """读取锁定测试集的 SHA-256 哈希集合，用于硬性防泄漏拦截。"""
    manifest = load_json(RAW_DIR / "locked_test_manifest.json")
    return set(manifest["sha256_set"])


def _resolve_image_path(record: dict) -> Path:
    if "abs_image_path" in record and Path(record["abs_image_path"]).exists():
        return Path(record["abs_image_path"])
    candidate = RAW_DIR / record["image_path"]
    if candidate.exists():
        return candidate
    return Path(record["image_path"])


def _export_split(
    split_name: str,
    records: list[dict],
    target_dir: Path,
    apply_desensitize: bool = True,
) -> tuple[dict, list[dict], int]:
    """将单个划分写入 YOLO 与 PaddleOCR 训练目录，并统计审计信息。"""
    img_out = target_dir / "yolo" / "images" / split_name
    lbl_out = target_dir / "yolo" / "labels" / split_name
    crop_out = target_dir / "ocr" / "crops" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    crop_out.mkdir(parents=True, exist_ok=True)

    ocr_rows = []
    cond_counts = Counter()
    source_counts = Counter()
    class_counts = Counter()
    desensitized_regions = 0

    for rec in records:
        src_path = _resolve_image_path(rec)
        image = cv2.imread(str(src_path))
        if image is None:
            raise FileNotFoundError(f"读取图像失败：{src_path}")

        if apply_desensitize and rec.get("pii_boxes"):
            image, masked = desensitize_image(image, rec["pii_boxes"])
            desensitized_regions += masked

        h, w = image.shape[:2]
        stem = rec["id"]
        dst_img = img_out / f"{stem}.jpg"
        cv2.imwrite(str(dst_img), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        yolo_lines = []
        for idx, box in enumerate(rec["boxes"]):
            label = box["label"]
            if label not in CLASS_TO_ID:
                continue
            x1, y1, x2, y2 = box["bbox"]
            x1 = max(0.0, min(float(w - 1), x1))
            y1 = max(0.0, min(float(h - 1), y1))
            x2 = max(x1 + 1.0, min(float(w), x2))
            y2 = max(y1 + 1.0, min(float(h), y2))
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            yolo_lines.append(f"{CLASS_TO_ID[label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            class_counts[label] += 1

            # 同步导出字段裁剪图供 PaddleOCR 训练与评估
            crop = crop_xyxy(image, [x1, y1, x2, y2], pad=3)
            crop_rel = f"ocr/crops/{split_name}/{stem}_{idx}_{label}.jpg"
            cv2.imwrite(str(target_dir / crop_rel), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            ocr_rows.append({
                "id": f"{stem}_{idx}",
                "sample_id": stem,
                "label": label,
                "condition": rec.get("condition", "normal"),
                "path": crop_rel,
                "text": normalize_text(box["text"]),
            })

        (lbl_out / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        cond_counts[rec.get("condition", "normal")] += 1
        source_counts[rec.get("source", "unknown")] += 1

    save_json(target_dir / "ocr" / f"ocr_{split_name}.json", ocr_rows)
    stats = {
        "images": len(records),
        "boxes": sum(class_counts.values()),
        "ocr_crops": len(ocr_rows),
        "conditions": dict(cond_counts),
        "sources": dict(source_counts),
        "classes": dict(class_counts),
    }
    return stats, ocr_rows, desensitized_regions


def build_dataset_version(
    version: str,
    train_records: list[dict],
    val_records: list[dict],
    test_records: list[dict],
    parent_version: str | None,
    strategy: str,
    notes: str = "",
) -> dict:
    """构建不可变数据集版本快照，执行防泄漏检查并落盘清单。"""
    locked_hashes = load_locked_test_hashes()

    # 严格校验：训练集和验证集绝不能出现锁定测试集中的任何图像哈希
    train_val_hashes = {r["sha256"] for r in train_records} | {r["sha256"] for r in val_records}
    leakage = train_val_hashes & locked_hashes
    if leakage:
        raise ValueError(f"检测到测试集数据泄漏！重叠 SHA-256 数量：{len(leakage)}")

    # 对训练集按 sample_id 去重，保证版本资产干净可审计
    dedup_train: dict[str, dict] = {}
    for rec in train_records:
        dedup_train[rec["id"]] = rec
    clean_train = list(dedup_train.values())

    target_dir = DATASETS_DIR / version
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    train_stats, _, mask_train = _export_split("train", clean_train, target_dir, apply_desensitize=True)
    val_stats, _, mask_val = _export_split("val", val_records, target_dir, apply_desensitize=True)
    test_stats, _, mask_test = _export_split("test", test_records, target_dir, apply_desensitize=True)

    # 写入 YOLO dataset.yaml
    yolo_yaml = {
        "path": str((target_dir / "yolo").resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASSES)},
    }
    (target_dir / "yolo" / "dataset.yaml").write_text(
        yaml.safe_dump(yolo_yaml, sort_keys=False), encoding="utf-8"
    )

    # 计算本版本训练集指纹（用于复现校验）
    train_ids_sorted = sorted(f"{r['id']}:{r['sha256']}" for r in clean_train)
    dataset_fingerprint = sha256_text("\n".join(train_ids_sorted))

    manifest = {
        "dataset_version": version,
        "parent_version": parent_version,
        "strategy": strategy,
        "notes": notes,
        "created_at": utc_now(),
        "dataset_fingerprint": dataset_fingerprint,
        "locked_test_leakage_count": 0,
        "desensitized_pii_regions": {
            "train": mask_train,
            "val": mask_val,
            "test": mask_test,
            "total": mask_train + mask_val + mask_test,
        },
        "splits": {
            "train": train_stats,
            "val": val_stats,
            "locked_test": test_stats,
        },
        "train_sample_ids": [r["id"] for r in clean_train],
    }
    save_json(target_dir / "manifest.json", manifest)
    return manifest


def save_sample_showcase() -> Path:
    """生成 4 种成像条件示例与脱敏前后对比图，供实验报告引用。"""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    records = load_json(RAW_DIR / "locked_test" / "annotations.json")
    by_cond = {}
    for rec in records:
        if rec["condition"] not in by_cond:
            by_cond[rec["condition"]] = rec

    panels = []
    for cond in ["normal", "shadow_lowlight", "tilt_skew", "faded_blur"]:
        rec = by_cond[cond]
        img = cv2.imread(str(RAW_DIR / rec["image_path"]))
        masked, _ = desensitize_image(img, rec.get("pii_boxes", []))
        # 在脱敏图上绘制真值框，直观展示 3 类关键字段及隐私脱敏区域
        colors = {"date": (235, 99, 37), "total": (38, 38, 220), "order_id": (105, 150, 5)}
        for b in rec["boxes"]:
            x1, y1, x2, y2 = [int(v) for v in b["bbox"]]
            cv2.rectangle(masked, (x1, y1), (x2, y2), colors[b["label"]], 2)
            cv2.putText(
                masked, b["label"], (x1, max(16, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, colors[b["label"]], 2, cv2.LINE_AA
            )
        for pb in rec.get("pii_boxes", []):
            x1, y1, x2, y2 = [int(v) for v in pb]
            cv2.rectangle(masked, (x1, y1), (x2, y2), (128, 128, 128), 2)
            cv2.putText(
                masked, "PII MASKED", (x1, max(16, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 90), 2, cv2.LINE_AA
            )
        panel = cv2.resize(masked, (320, 320))
        cv2.rectangle(panel, (0, 0), (320, 28), (30, 30, 30), -1)
        cv2.putText(panel, cond, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)

    top = np.concatenate(panels[:2], axis=1)
    bottom = np.concatenate(panels[2:], axis=1)
    grid = np.concatenate([top, bottom], axis=0)
    out_path = IMG_DIR / "dataset_conditions_showcase.jpg"
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path
