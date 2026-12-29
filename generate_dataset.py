"""生成自然场景纸质小票多条件数据集（冷启动集 / 候选池 / 验证集 / 锁定测试集）。

涵盖 4 种典型自然成像条件：
1. normal          : 正常光照、平整纸面、端正拍摄
2. shadow_lowlight : 低照度与不均匀斜向阴影遮挡
3. tilt_skew       : 明显倾斜旋转（12°~20°）与透视畸变
4. faded_blur      : 热敏纸褪色、低对比度与拍摄模糊/噪点

每张小票包含 3 类关键字段（date / total / order_id）及 1 行敏感信息（TEL/CARD，供脱敏审计）。
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import (
    CONDITIONS,
    RAW_DIR,
    SEED,
    save_json,
    sha256_file,
    utc_now,
)

FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
]

STORES = [
    "SZU CAMPUS MART",
    "SUNSHINE BAKERY",
    "NANSHAN COFFEE",
    "TECH BOOKSTORE",
    "FRESH MARKET 24H",
    "GREEN TEA HOUSE",
]

ITEMS = [
    ("LATTE COFFEE", 18.50),
    ("MILK BREAD", 12.00),
    ("NOTEBOOK A5", 9.80),
    ("GEL PEN 0.5", 4.50),
    ("MINERAL WATER", 3.00),
    ("SANDWICH", 16.50),
    ("ORANGE JUICE", 14.00),
    ("SNACK BOX", 22.80),
    ("APPLE PACK", 15.60),
    ("GREEN TEA", 6.50),
]


def load_font(rng: random.Random, size: int) -> ImageFont.FreeTypeFont:
    """随机选择系统等宽或衬线字体，模拟不同小票打印机字形。"""
    available = [p for p in FONT_PATHS if Path(p).exists()]
    return ImageFont.truetype(rng.choice(available), size=size)


def make_desk_background(h: int, w: int, rng: np.random.Generator, condition: str) -> np.ndarray:
    """构造不同材质与明暗的桌面背景（木纹、深色桌面、杂乱浅灰桌面）。"""
    if condition == "shadow_lowlight":
        base = rng.integers(35, 75, size=3, dtype=np.int32)
    elif condition == "faded_blur":
        base = rng.integers(120, 175, size=3, dtype=np.int32)
    else:
        base = rng.integers(70, 145, size=3, dtype=np.int32)
    bg = np.ones((h, w, 3), dtype=np.float32) * base.reshape(1, 1, 3)
    # 添加横向/纵向轻微木纹纹理与噪声
    stripe = np.sin(np.linspace(0, rng.uniform(8, 20), h)).reshape(h, 1, 1) * rng.uniform(5, 14)
    bg += stripe
    bg += rng.normal(0, 6.0, size=(h, w, 3))
    return np.clip(bg, 0, 255).astype(np.uint8)


def apply_perspective_and_transform(
    img: np.ndarray,
    boxes: list[dict],
    pii_boxes: list[list[float]],
    condition: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict], list[list[int]]]:
    """根据成像条件施加仿射旋转/透视变换，并同步更新字段标注框与隐私区域坐标。"""
    h, w = img.shape[:2]
    if condition == "tilt_skew":
        angle = float(rng.choice([-1.0, 1.0]) * rng.uniform(13.0, 21.0))
        scale = float(rng.uniform(0.86, 0.94))
        dx, dy = float(rng.uniform(-18, 18)), float(rng.uniform(-16, 16))
        # 透视扰动幅度更大，模拟手机斜拍
        jitter = 28.0
    elif condition == "normal":
        angle = float(rng.uniform(-2.5, 2.5))
        scale = float(rng.uniform(0.95, 1.0))
        dx, dy = float(rng.uniform(-8, 8)), float(rng.uniform(-8, 8))
        jitter = 4.0
    else:
        angle = float(rng.uniform(-6.0, 6.0))
        scale = float(rng.uniform(0.90, 0.98))
        dx, dy = float(rng.uniform(-12, 12)), float(rng.uniform(-12, 12))
        jitter = 10.0

    # 先旋转缩放，再叠加四点透视矩阵
    center = (w / 2.0, h / 2.0)
    rot_m = cv2.getRotationMatrix2D(center, angle, scale)
    rot_m[0, 2] += dx
    rot_m[1, 2] += dy
    rot_3x3 = np.vstack([rot_m, [0.0, 0.0, 1.0]])

    src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst_pts = src_pts + rng.uniform(-jitter, jitter, size=(4, 2)).astype(np.float32)
    persp_m = cv2.getPerspectiveTransform(src_pts, dst_pts)
    total_m = persp_m @ rot_3x3

    warped = cv2.warpPerspective(img, total_m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    def warp_box(b: list[float]) -> list[int]:
        x1, y1, x2, y2 = b
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32).reshape(-1, 1, 2)
        tpts = cv2.perspectiveTransform(pts, total_m).reshape(-1, 2)
        nx1 = int(np.clip(np.floor(tpts[:, 0].min()), 0, w - 2))
        ny1 = int(np.clip(np.floor(tpts[:, 1].min()), 0, h - 2))
        nx2 = int(np.clip(np.ceil(tpts[:, 0].max()), nx1 + 2, w - 1))
        ny2 = int(np.clip(np.ceil(tpts[:, 1].max()), ny1 + 2, h - 1))
        return [nx1, ny1, nx2, ny2]

    new_boxes = []
    for item in boxes:
        new_boxes.append({
            "label": item["label"],
            "text": item["text"],
            "bbox": warp_box(item["bbox"]),
        })
    new_pii = [warp_box(b) for b in pii_boxes]
    return warped, new_boxes, new_pii


def apply_photometric_degradation(
    img: np.ndarray, condition: str, rng: np.random.Generator
) -> np.ndarray:
    """根据成像条件施加光照阴影、热敏褪色、模糊与传感器噪声。"""
    out = img.astype(np.float32)
    h, w = out.shape[:2]

    if condition == "shadow_lowlight":
        # 整体暗化 + 强斜向投影遮挡
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        slope_x = rng.uniform(-1.0, 1.0)
        slope_y = rng.uniform(-1.0, 1.0)
        plane = (xx / w - 0.5) * slope_x + (yy / h - 0.5) * slope_y
        shadow = 1.0 / (1.0 + np.exp(-plane * rng.uniform(7.0, 11.0)))
        illum = rng.uniform(0.32, 0.48) + rng.uniform(0.30, 0.45) * shadow
        out = out * illum[:, :, None]
        # 叠加暖黄台灯偏色和暗部噪声
        out[:, :, 0] *= 0.86
        out[:, :, 2] *= 1.08
        out += rng.normal(0, 7.5, size=out.shape)
    elif condition == "faded_blur":
        # 热敏纸褪色：拉低对比度，墨水变浅灰
        fade = rng.uniform(0.45, 0.62)
        bg_val = rng.uniform(190, 220)
        out = out * fade + bg_val * (1.0 - fade)
        out = np.clip(out, 0, 255).astype(np.uint8)
        # 运动模糊或高斯模糊
        k = int(rng.choice([3, 5]))
        if rng.random() < 0.5:
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            out = cv2.filter2D(out, -1, kernel)
        else:
            out = cv2.GaussianBlur(out, (k, k), rng.uniform(0.9, 1.6))
        out = out.astype(np.float32) + rng.normal(0, 8.0, size=out.shape)
    elif condition == "tilt_skew":
        # 轻度光照梯度 + 轻微噪声
        out *= rng.uniform(0.85, 1.05)
        out += rng.normal(0, 4.0, size=out.shape)
    else:
        # 正常条件：微弱自然噪声
        out *= rng.uniform(0.95, 1.04)
        out += rng.normal(0, 2.0, size=out.shape)

    return np.clip(out, 0, 255).astype(np.uint8)


def render_receipt(
    sample_id: str,
    condition: str,
    source_tag: str,
    py_rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """渲染单张自然场景小票图像并返回完整真值标注。"""
    canvas_w, canvas_h = 640, 640
    bg = make_desk_background(canvas_h, canvas_w, np_rng, condition)
    pil_img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    # 小票纸张区域
    paper_w = py_rng.randint(360, 420)
    paper_h = py_rng.randint(460, 520)
    px1 = (canvas_w - paper_w) // 2 + py_rng.randint(-15, 15)
    py1 = (canvas_h - paper_h) // 2 + py_rng.randint(-15, 15)
    px2, py2 = px1 + paper_w, py1 + paper_h

    paper_rgb = (
        py_rng.randint(232, 248),
        py_rng.randint(230, 246),
        py_rng.randint(220, 242),
    )
    draw.rectangle([px1, py1, px2, py2], fill=paper_rgb, outline=(180, 178, 170), width=2)

    # 选择字体与颜色（热敏纸炭黑或深灰蓝）
    ink = (
        py_rng.randint(22, 48),
        py_rng.randint(22, 48),
        py_rng.randint(28, 56),
    )
    title_font = load_font(py_rng, py_rng.randint(21, 24))
    body_font = load_font(py_rng, py_rng.randint(17, 20))
    field_font = load_font(py_rng, py_rng.randint(20, 23))

    y = py1 + 20
    margin_x = px1 + 22
    store = py_rng.choice(STORES)
    draw.text((margin_x + 24, y), store, fill=ink, font=title_font)
    y += 34
    draw.text((margin_x, y), "-" * 28, fill=ink, font=body_font)
    y += 26

    # 生成字段真值
    year = py_rng.choice([2025, 2026])
    month = py_rng.randint(1, 12)
    day = py_rng.randint(1, 28)
    sep = py_rng.choice(["-", "/"])
    date_val = f"{year}{sep}{month:02d}{sep}{day:02d}"
    order_prefix = py_rng.choice(["NO.", "ID-", "ORD"])
    order_val = f"{order_prefix}{py_rng.randint(100000, 999999)}"

    chosen_items = py_rng.sample(ITEMS, k=py_rng.randint(3, 4))
    total_amount = 0.0
    boxes = []

    def draw_key_field(prefix: str, value: str, label: str, y_pos: int) -> int:
        draw.text((margin_x, y_pos), prefix, fill=ink, font=field_font)
        p_box = draw.textbbox((margin_x, y_pos), prefix, font=field_font)
        val_x = p_box[2] + 8
        draw.text((val_x, y_pos), value, fill=ink, font=field_font)
        v_box = draw.textbbox((val_x, y_pos), value, font=field_font)
        boxes.append({
            "label": label,
            "text": value,
            "bbox": [float(v_box[0] - 4), float(v_box[1] - 3), float(v_box[2] + 4), float(v_box[3] + 3)],
        })
        return y_pos + 34

    # 随机交换 date / order_id 行顺序，增加版式多样性
    if py_rng.random() < 0.5:
        y = draw_key_field("DATE:", date_val, "date", y)
        y = draw_key_field("ORDER:", order_val, "order_id", y)
    else:
        y = draw_key_field("ORDER:", order_val, "order_id", y)
        y = draw_key_field("DATE:", date_val, "date", y)

    draw.text((margin_x, y), "-" * 28, fill=ink, font=body_font)
    y += 24

    for item_name, unit_price in chosen_items:
        qty = py_rng.randint(1, 3)
        subtotal = unit_price * qty
        total_amount += subtotal
        line = f"{item_name[:12]:<12} x{qty}  {subtotal:6.2f}"
        draw.text((margin_x, y), line, fill=ink, font=body_font)
        y += 27

    draw.text((margin_x, y), "=" * 28, fill=ink, font=body_font)
    y += 28

    currency = py_rng.choice(["$", "RMB"])
    total_val = f"{currency}{total_amount:.2f}"
    y = draw_key_field("TOTAL:", total_val, "total", y)
    y += 8

    # 绘制敏感信息行（手机号 / 银行卡尾号），供数据资产化环节脱敏
    phone = f"1{py_rng.choice([3, 5, 8, 9])}{py_rng.randint(100000000, 999999999)}"
    pii_text = f"TEL:{phone}"
    draw.text((margin_x, y), pii_text, fill=ink, font=body_font)
    pii_bbox = draw.textbbox((margin_x, y), pii_text, font=body_font)
    pii_boxes = [[float(pii_bbox[0] - 4), float(pii_bbox[1] - 2), float(pii_bbox[2] + 4), float(pii_bbox[3] + 2)]]
    y += 28
    draw.text((margin_x + 18, y), "THANK YOU FOR SHOPPING", fill=ink, font=body_font)

    # 转换回 BGR 并施加纸面微噪点、几何畸变和光学退化
    img_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    img_bgr, warped_boxes, warped_pii = apply_perspective_and_transform(
        img_bgr, boxes, pii_boxes, condition, np_rng
    )
    img_bgr = apply_photometric_degradation(img_bgr, condition, np_rng)

    record = {
        "id": sample_id,
        "condition": condition,
        "source": source_tag,
        "width": canvas_w,
        "height": canvas_h,
        "boxes": warped_boxes,
        "pii_boxes": warped_pii,
    }
    return img_bgr, record


def build_pool(force: bool = False) -> dict:
    """构建冷启动集、候选池、验证集和锁定测试集。"""
    summary_path = RAW_DIR / "pool_summary.json"
    if summary_path.exists() and not force:
        return load_existing_summary(summary_path)

    py_rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)

    # 数据划分方案：
    # - cold_start (24张，<=30张要求)：以常规成像为主，模拟冷启动极少样本条件
    # - candidate_pool (150张)：模拟线上长尾分布（60%常规 + 40%三类困难场景）
    # - val (24张)：均衡验证集，仅用于检查点选择与准入评估
    # - locked_test (60张)：均衡锁定测试集，SHA-256 锁定，严禁参与任何训练与调参
    split_specs = {
        "cold_start": {
            "counts": {"normal": 21, "shadow_lowlight": 1, "tilt_skew": 1, "faded_blur": 1},
            "source": "initial_self_collected",
        },
        "candidate_pool": {
            "counts": {"normal": 90, "shadow_lowlight": 20, "tilt_skew": 20, "faded_blur": 20},
            "source": "online_stream_pool",
        },
        "val": {
            "counts": {"normal": 6, "shadow_lowlight": 6, "tilt_skew": 6, "faded_blur": 6},
            "source": "validation_benchmark",
        },
        "locked_test": {
            "counts": {"normal": 15, "shadow_lowlight": 15, "tilt_skew": 15, "faded_blur": 15},
            "source": "locked_test_benchmark",
        },
    }

    summary = {"created_at": utc_now(), "seed": SEED, "splits": {}}
    locked_manifest = {"locked_at": utc_now(), "description": "严格锁定测试集，仅用于最终评估", "samples": []}

    for split_name, spec in split_specs.items():
        img_dir = RAW_DIR / split_name / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        records = []
        cond_counter = Counter()
        idx = 0
        # 生成每个条件下的样本并打乱顺序
        plan = []
        for cond in CONDITIONS:
            plan.extend([cond] * spec["counts"][cond])
        py_rng.shuffle(plan)

        for cond in plan:
            idx += 1
            sample_id = f"{split_name}_{idx:03d}"
            img, rec = render_receipt(sample_id, cond, spec["source"], py_rng, np_rng)
            filename = f"{sample_id}.jpg"
            img_path = img_dir / filename
            cv2.imwrite(str(img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            rec["image"] = filename
            rec["image_path"] = str(img_path.relative_to(RAW_DIR))
            rec["sha256"] = sha256_file(img_path)
            records.append(rec)
            cond_counter[cond] += 1
            if split_name == "locked_test":
                locked_manifest["samples"].append({
                    "id": sample_id,
                    "image": filename,
                    "condition": cond,
                    "sha256": rec["sha256"],
                })

        save_json(RAW_DIR / split_name / "annotations.json", records)
        summary["splits"][split_name] = {
            "images": len(records),
            "boxes": sum(len(r["boxes"]) for r in records),
            "conditions": dict(cond_counter),
            "source": spec["source"],
        }

    locked_manifest["total_images"] = len(locked_manifest["samples"])
    locked_manifest["sha256_set"] = sorted(s["sha256"] for s in locked_manifest["samples"])
    save_json(RAW_DIR / "locked_test_manifest.json", locked_manifest)
    save_json(summary_path, summary)
    return summary


def load_existing_summary(path: Path) -> dict:
    from common import load_json
    return load_json(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成自然场景纸质小票多条件数据集")
    parser.add_argument("--force", action="store_true", help="强制重新生成全部原始数据池")
    args = parser.parse_args()
    result = build_pool(force=args.force)
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2))
