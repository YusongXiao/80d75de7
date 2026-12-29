"""公共配置、元数据契约、脱敏工具与评估指标。"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# 目录与基础常量
ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
ASSETS_DIR = ROOT / ".assets"
WORKSPACE = ROOT / ".workspace"
RAW_DIR = WORKSPACE / "raw_pool"
DATASETS_DIR = WORKSPACE / "datasets"
MODELS_DIR = WORKSPACE / "models"
DEPLOY_DIR = WORKSPACE / "deployments"
FEEDBACK_DIR = WORKSPACE / "feedback"
RESULTS_DIR = ROOT / "results"
IMG_DIR = ROOT / "img"

# 预训练权重路径
YOLO_BASE_WEIGHTS = REPO_ROOT / "weights" / "yolo26n.pt"
PADDLE_SRC_DIR = ASSETS_DIR / "PaddleOCR"
PADDLE_BASE_WEIGHTS = ASSETS_DIR / "en_PP-OCRv3_rec.pdparams"

# 类别定义（与 Label Studio 配置严格一致）
CLASSES = ["date", "total", "order_id"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
CONDITIONS = ["normal", "shadow_lowlight", "tilt_skew", "faded_blur"]
SEED = 42


def utc_now() -> str:
    """返回标准 UTC ISO-8601 时间戳。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    """计算单个文件的 SHA-256 摘要，用于数据防泄漏与资产校验。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """计算字符串 SHA-256 摘要，用于去重键和配置指纹。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit_hash() -> str:
    """获取当前仓库 Git Commit 哈希，作为模型复现三元组中的代码版本。"""
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def save_json(path: Path, data: Any) -> None:
    """格式化写入 UTF-8 JSON 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    """读取 UTF-8 JSON 文件。"""
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_text(text: str) -> str:
    """规范化 OCR 识别文本：去除首尾空白并统一为大写。"""
    return "".join(str(text).strip().upper().split())


def edit_distance(a: str, b: str) -> int:
    """计算两个字符串的 Levenshtein 编辑距离。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_iou(box1: list[float], box2: list[float]) -> float:
    """计算两个 xyxy 矩形框的交并比 (IoU)。"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def desensitize_image(image: np.ndarray, pii_boxes: list[list[int]]) -> tuple[np.ndarray, int]:
    """对小票上的敏感信息区域（手机号、卡号）执行高斯模糊脱敏。"""
    out = image.copy()
    h, w = out.shape[:2]
    masked = 0
    for box in pii_boxes:
        x1 = max(0, min(w - 1, int(box[0])))
        y1 = max(0, min(h - 1, int(box[1])))
        x2 = max(x1 + 1, min(w, int(box[2])))
        y2 = max(y1 + 1, min(h, int(box[3])))
        roi = out[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        blurred = cv2.GaussianBlur(roi, (23, 23), 12)
        # 叠加半透明遮罩条，确保肉眼与 OCR 均无法还原隐私数字
        out[y1:y2, x1:x2] = (blurred * 0.45 + 140 * 0.55).astype(np.uint8)
        masked += 1
    return out, masked


def crop_xyxy(image: np.ndarray, box: list[float], pad: int = 3) -> np.ndarray:
    """按 xyxy 坐标裁剪字段图像，并附加少量边界留白。"""
    h, w = image.shape[:2]
    x1 = max(0, int(round(box[0])) - pad)
    y1 = max(0, int(round(box[1])) - pad)
    x2 = min(w, int(round(box[2])) + pad)
    y2 = min(h, int(round(box[3])) + pad)
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return image[0:max(2, min(h, 16)), 0:max(2, min(w, 32))].copy()
    return image[y1:y2, x1:x2].copy()
