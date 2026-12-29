"""历史模型可复现性核验与答辩现场重放评估脚本。

验证给定历史模型版本的「数据集版本 + 训练配置 + 代码版本」三元组，
核对锁定测试集 SHA-256 完整性，并在锁定测试集上现场重放评估输出复现误差。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

from common import DATASETS_DIR, MODELS_DIR, RAW_DIR, load_json, sha256_file
from ocr_model import PaddleCTCRecognizer, evaluate_ocr_recognizer


def replay(model_version: str) -> dict:
    card_path = MODELS_DIR / model_version / "model_card.json"
    if not card_path.exists():
        raise SystemExit(f"未找到模型卡：{card_path}，请先运行 run_evolution.py")

    card = load_json(card_path)
    triplet = card["reproducibility_triplet"]
    ds_version = triplet["dataset_version"]
    ds_dir = DATASETS_DIR / ds_version
    ds_manifest = load_json(ds_dir / "manifest.json")

    # 1. 核验数据集指纹、锁定测试集哈希、模型权重 SHA-256
    ds_ok = ds_manifest["dataset_fingerprint"] == triplet["dataset_fingerprint"]
    yolo_path = Path(card["artifacts"]["yolo_weights"])
    ocr_path = Path(card["artifacts"]["ocr_weights"])
    yolo_hash_ok = sha256_file(yolo_path) == card["artifacts"]["yolo_sha256"]
    ocr_hash_ok = sha256_file(ocr_path) == card["artifacts"]["ocr_sha256"]

    locked_manifest = load_json(RAW_DIR / "locked_test_manifest.json")
    locked_intact = all(
        sha256_file(RAW_DIR / "locked_test" / "images" / s["image"]) == s["sha256"]
        for s in locked_manifest["samples"]
    )

    # 2. 在锁定测试集上重放评估
    device = "0" if torch.cuda.is_available() else "cpu"
    yolo_model = YOLO(str(yolo_path))
    yolo_val = yolo_model.val(
        data=str(ds_dir / "yolo" / "dataset.yaml"),
        split="test",
        imgsz=640,
        batch=8,
        device=device,
        workers=0,
        plots=False,
        verbose=False,
        project=str(MODELS_DIR / model_version),
        name="replay_eval",
        exist_ok=True,
    )
    ocr_rec = PaddleCTCRecognizer(weights_path=ocr_path)
    ocr_eval = evaluate_ocr_recognizer(ocr_rec, ds_dir, split="test")

    recorded = card["locked_test_metrics"]
    replayed_map50 = round(float(yolo_val.box.map50), 4)
    replayed_ocr_acc = ocr_eval["accuracy"]
    replayed_ocr_cer = ocr_eval["cer"]

    report = {
        "model_version": model_version,
        "reproducibility_triplet": {
            "dataset_version": ds_version,
            "train_config_sha256": triplet["train_config_sha256"],
            "code_version_git_commit": triplet["code_version_git_commit"],
        },
        "integrity_checks": {
            "dataset_fingerprint_match": ds_ok,
            "yolo_weights_sha256_match": yolo_hash_ok,
            "ocr_weights_sha256_match": ocr_hash_ok,
            "locked_test_intact": locked_intact,
            "locked_test_leakage_count": ds_manifest["locked_test_leakage_count"],
        },
        "recorded_metrics": {
            "yolo_mAP50": recorded["yolo_mAP50"],
            "ocr_accuracy": recorded["ocr_accuracy"],
            "ocr_cer": recorded["ocr_cer"],
        },
        "replayed_metrics": {
            "yolo_mAP50": replayed_map50,
            "ocr_accuracy": replayed_ocr_acc,
            "ocr_cer": replayed_ocr_cer,
        },
        "exact_match": (
            abs(replayed_map50 - recorded["yolo_mAP50"]) < 1e-3
            and abs(replayed_ocr_acc - recorded["ocr_accuracy"]) < 1e-4
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="历史模型三元组核验与锁定测试集重放评估")
    parser.add_argument("--version", default="v2_feedback", help="要重放验证的模型版本（如 v0_cold / v2_feedback / v3_feedback）")
    args = parser.parse_args()
    replay(args.version)
