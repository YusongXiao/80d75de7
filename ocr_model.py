"""PaddleOCR PP-OCRv3 识别分支微调、推理与 ONNX 轻量化模块。

复用 PaddleOCR 官方 MobileNetV1Enhance + SequenceEncoder + CTCHead 结构和
en_PP-OCRv3_rec 预训练权重，实现小票关键字段的端到端微调、评估与 ONNX/INT8 导出。
"""

from __future__ import annotations

import copy
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from common import (
    PADDLE_BASE_WEIGHTS,
    PADDLE_SRC_DIR,
    SEED,
    edit_distance,
    load_json,
    normalize_text,
    save_json,
)

# 固定单行裁剪输入尺寸，兼容官方 PP-OCRv3 与 ONNX 静态/动态推理
OCR_IMG_H = 48
OCR_IMG_W = 320


def preprocess_crop(image: np.ndarray) -> np.ndarray:
    """将 BGR 字段裁剪图等比缩放至高度 48、宽度不超过 320 并归一化至 [-1, 1]。"""
    h, w = image.shape[:2]
    ratio = w / max(1, h)
    resized_w = min(OCR_IMG_W, max(4, math.ceil(OCR_IMG_H * ratio)))
    resized = cv2.resize(image, (resized_w, OCR_IMG_H)).astype(np.float32) / 127.5 - 1.0
    canvas = np.zeros((3, OCR_IMG_H, OCR_IMG_W), dtype=np.float32)
    canvas[:, :, :resized_w] = resized.transpose(2, 0, 1)
    return canvas


def load_dictionary() -> tuple[list[str], dict[str, int]]:
    """读取官方 en_dict.txt 字符表，索引 0 保留为 CTC blank。"""
    dict_path = PADDLE_SRC_DIR / "ppocr" / "utils" / "en_dict.txt"
    chars = [""] + dict_path.read_text(encoding="utf-8").splitlines() + [" "]
    char_to_id = {ch: i for i, ch in enumerate(chars)}
    return chars, char_to_id


def ctc_greedy_decode(probs: np.ndarray, characters: list[str]) -> tuple[list[str], list[float]]:
    """对 [B, T, C] 概率/logits 执行贪心 CTC 解码，同时返回平均置信度。"""
    # 若输入为未归一化 logits，先做稳定 softmax 计算字符置信度
    shifted = probs - probs.max(axis=-1, keepdims=True)
    exp_p = np.exp(shifted)
    softmax_p = exp_p / np.clip(exp_p.sum(axis=-1, keepdims=True), 1e-9, None)

    texts, confs = [], []
    pred_ids = softmax_p.argmax(axis=-1)
    max_probs = softmax_p.max(axis=-1)

    for row_ids, row_probs in zip(pred_ids, max_probs):
        prev = -1
        chars_out = []
        char_confs = []
        for idx, prob in zip(row_ids.tolist(), row_probs.tolist()):
            if idx != 0 and idx != prev and idx < len(characters):
                chars_out.append(characters[idx])
                char_confs.append(float(prob))
            prev = idx
        texts.append(normalize_text("".join(chars_out)))
        confs.append(float(np.mean(char_confs)) if char_confs else 0.0)
    return texts, confs


def build_paddle_ctc_model():
    """构建官方 PP-OCRv3 CTC 网络并加载预训练参数。"""
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    import paddle

    if str(PADDLE_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(PADDLE_SRC_DIR))
    from ppocr.modeling.backbones.rec_mv1_enhance import MobileNetV1Enhance
    from ppocr.modeling.heads.rec_ctc_head import CTCHead
    from ppocr.modeling.necks.rnn import SequenceEncoder

    cfg_path = PADDLE_SRC_DIR / "configs" / "rec" / "PP-OCRv3" / "en_PP-OCRv3_mobile_rec.yml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    characters, _ = load_dictionary()

    class CTCRecognizer(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            arch = copy.deepcopy(config["Architecture"])
            backbone_cfg = arch["Backbone"]
            backbone_cfg.pop("name")
            self.backbone = MobileNetV1Enhance(in_channels=3, **backbone_cfg)
            ctc_cfg = arch["Head"]["head_list"][0]["CTCHead"]
            neck_cfg = ctc_cfg["Neck"]
            neck_cfg["encoder_type"] = neck_cfg.pop("name")
            self.head = paddle.nn.Layer()
            self.head.ctc_encoder = SequenceEncoder(
                in_channels=self.backbone.out_channels, **neck_cfg
            )
            self.head.ctc_head = CTCHead(
                in_channels=self.head.ctc_encoder.out_channels,
                out_channels=len(characters),
                **ctc_cfg["Head"],
            )

        def forward(self, x):
            return self.head.ctc_head(self.head.ctc_encoder(self.backbone(x)))

    model = CTCRecognizer()
    return model, characters


def load_pretrained_or_checkpoint(model, weights_path: Path | None = None) -> None:
    """加载官方预训练权重或本闭环微调后的 .pdparams 权重。"""
    import paddle

    target = weights_path if (weights_path and weights_path.exists()) else PADDLE_BASE_WEIGHTS
    raw_state = paddle.load(str(target))
    state = model.state_dict()
    matched = {k: raw_state[k] for k in state if k in raw_state and list(state[k].shape) == list(raw_state[k].shape)}
    if len(matched) != len(state):
        missing = [k for k in state if k not in matched]
        raise ValueError(f"OCR 权重参数不匹配，缺失键示例：{missing[:5]}")
    model.set_state_dict(matched)


class PaddleCTCRecognizer:
    """推理封装类：支持 Paddle 原生推理和 ONNX Runtime 轻量化推理。"""

    def __init__(self, weights_path: Path | None = None, onnx_path: Path | None = None):
        self.characters, _ = load_dictionary()
        self.onnx_session = None
        self.model = None
        self.input_name = None

        if onnx_path is not None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.onnx_session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.input_name = self.onnx_session.get_inputs()[0].name
        else:
            import paddle

            paddle.set_device("cpu")
            self.model, _ = build_paddle_ctc_model()
            load_pretrained_or_checkpoint(self.model, weights_path)
            self.model.eval()

    def predict_batch(self, crops: list[np.ndarray]) -> tuple[list[str], list[float]]:
        """批量识别字段裁剪图，返回 (文本列表, 置信度列表)。"""
        if not crops:
            return [], []
        batch = np.stack([preprocess_crop(c) for c in crops], axis=0)
        if self.onnx_session is not None:
            # ONNX 静态单样本推理，逐张执行并汇总
            all_texts, all_confs = [], []
            for i in range(batch.shape[0]):
                logits = self.onnx_session.run(None, {self.input_name: batch[i:i + 1]})[0]
                t, c = ctc_greedy_decode(logits, self.characters)
                all_texts.extend(t)
                all_confs.extend(c)
            return all_texts, all_confs
        else:
            import paddle

            with paddle.no_grad():
                logits = self.model(paddle.to_tensor(batch)).numpy()
            return ctc_greedy_decode(logits, self.characters)


def evaluate_ocr_recognizer(
    recognizer: PaddleCTCRecognizer,
    dataset_dir: Path,
    split: str = "test",
) -> dict:
    """在指定划分上评估整词准确率、字符错误率(CER)、分条件指标与单图时延。"""
    rows = load_json(dataset_dir / "ocr" / f"ocr_{split}.json")
    crops = []
    for r in rows:
        img = cv2.imread(str(dataset_dir / r["path"]))
        if img is None:
            raise FileNotFoundError(f"缺失裁剪图：{dataset_dir / r['path']}")
        crops.append(img)

    # 1. 批量推理计算全部样本准确率与 CER（大幅提速）
    preds, confs = [], []
    if recognizer.onnx_session is not None:
        latencies = []
        if crops:
            recognizer.predict_batch([crops[0]])
        for crop in crops:
            t0 = time.perf_counter()
            t_list, c_list = recognizer.predict_batch([crop])
            latencies.append((time.perf_counter() - t0) * 1000.0)
            preds.append(t_list[0])
            confs.append(c_list[0])
    else:
        for start in range(0, len(crops), 32):
            t_list, c_list = recognizer.predict_batch(crops[start:start + 32])
            preds.extend(t_list)
            confs.extend(c_list)
        # 2. 抽样 30 张单字段裁剪图测量真实单张推理时延（含预热）
        latencies = []
        if crops:
            for _ in range(2):
                recognizer.predict_batch([crops[0]])
            for crop in crops[:30]:
                t0 = time.perf_counter()
                recognizer.predict_batch([crop])
                latencies.append((time.perf_counter() - t0) * 1000.0)

    total_correct = 0
    total_dist = 0
    total_chars = 0
    cond_stats = defaultdict(lambda: {"correct": 0, "total": 0, "dist": 0, "chars": 0})
    details = []

    for row, pred, conf in zip(rows, preds, confs):
        gt = normalize_text(row["text"])
        ok = int(gt == pred)
        dist = edit_distance(gt, pred)
        total_correct += ok
        total_dist += dist
        total_chars += max(1, len(gt))
        cs = cond_stats[row["condition"]]
        cs["correct"] += ok
        cs["total"] += 1
        cs["dist"] += dist
        cs["chars"] += max(1, len(gt))
        details.append({
            "id": row["id"],
            "sample_id": row["sample_id"],
            "condition": row["condition"],
            "label": row["label"],
            "gt": gt,
            "pred": pred,
            "correct": bool(ok),
            "conf": round(float(conf), 4),
        })

    per_condition = {}
    for cond, st in cond_stats.items():
        per_condition[cond] = {
            "accuracy": round(st["correct"] / max(1, st["total"]), 4),
            "cer": round(st["dist"] / max(1, st["chars"]), 4),
            "samples": st["total"],
        }

    return {
        "accuracy": round(total_correct / max(1, len(rows)), 4),
        "cer": round(total_dist / max(1, total_chars), 4),
        "samples": len(rows),
        "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)) if latencies else 0.0, 3),
        "per_condition": per_condition,
        "details": details,
    }


def train_ocr_version(
    dataset_dir: Path,
    output_dir: Path,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 4e-4,
    seed: int = SEED,
) -> dict:
    """在指定数据集版本上微调 PaddleOCR PP-OCRv3 识别器，并在验证集择优、测试集评估。"""
    import paddle

    paddle.set_device("cpu")
    paddle.seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    model, characters = build_paddle_ctc_model()
    _, char_to_id = load_dictionary()
    load_pretrained_or_checkpoint(model, PADDLE_BASE_WEIGHTS)

    # 冻结底层通用边缘卷积特征，仅微调高层特征块、SVTR 序列编码器与 CTC 分类头，
    # 既能防止小样本过拟合，又能将 CPU 反向传播速度提升约 3 倍。
    for name, param in model.named_parameters():
        if name.startswith("backbone.conv1") or any(
            name.startswith(f"backbone.block_list.{i}.") for i in range(6)
        ):
            param.stop_gradient = True

    train_rows = load_json(dataset_dir / "ocr" / "ocr_train.json")
    val_rows = load_json(dataset_dir / "ocr" / "ocr_val.json")

    # 预加载内存缓存（小票裁剪图规模小，缓存可大幅提速）
    def preload(rows: list[dict]) -> list[tuple[np.ndarray, list[int], str]]:
        loaded = []
        for r in rows:
            img = cv2.imread(str(dataset_dir / r["path"]))
            arr = preprocess_crop(img)
            gt = normalize_text(r["text"])
            ids = [char_to_id[ch] for ch in gt if ch in char_to_id]
            if ids:
                loaded.append((arr, ids, gt))
        return loaded

    train_cache = preload(train_rows)
    val_cache = preload(val_rows)

    trainable_params = [p for p in model.parameters() if not p.stop_gradient]
    optimizer = paddle.optimizer.Adam(
        learning_rate=lr,
        parameters=trainable_params,
        grad_clip=paddle.nn.ClipGradByGlobalNorm(5.0),
    )
    criterion = paddle.nn.CTCLoss(blank=0, reduction="mean")

    best_weights = output_dir / "ocr_best.pdparams"
    best_cer = float("inf")
    best_epoch = 0
    history = []

    def eval_cache(cache):
        model.eval()
        correct, dist, chars = 0, 0, 0
        with paddle.no_grad():
            for start in range(0, len(cache), batch_size):
                chunk = cache[start:start + batch_size]
                x = paddle.to_tensor(np.stack([c[0] for c in chunk], axis=0))
                logits = model(x).numpy()
                preds, _ = ctc_greedy_decode(logits, characters)
                for (_, _, gt), pred in zip(chunk, preds):
                    correct += int(gt == pred)
                    dist += edit_distance(gt, pred)
                    chars += max(1, len(gt))
        return correct / max(1, len(cache)), dist / max(1, chars)

    # 记录微调前的零样本基线，确保微调不会劣于预训练权重
    init_acc, init_cer = eval_cache(val_cache)
    best_cer = init_cer
    paddle.save(model.state_dict(), str(best_weights))

    t_start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_cache)
        losses = []
        for start in range(0, len(train_cache), batch_size):
            chunk = train_cache[start:start + batch_size]
            x = paddle.to_tensor(np.stack([c[0] for c in chunk], axis=0))
            logits = model(x).transpose([1, 0, 2])
            max_len = max(len(c[1]) for c in chunk)
            labels = np.zeros((len(chunk), max_len), dtype="int32")
            label_lens = []
            for i, (_, ids, _) in enumerate(chunk):
                labels[i, :len(ids)] = ids
                label_lens.append(len(ids))
            loss = criterion(
                logits,
                paddle.to_tensor(labels),
                paddle.full([len(chunk)], logits.shape[0], dtype="int64"),
                paddle.to_tensor(label_lens, dtype="int64"),
            )
            if bool(paddle.isfinite(loss)):
                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
                losses.append(float(loss))
        val_acc, val_cer = eval_cache(val_cache)
        history.append({
            "epoch": epoch,
            "train_loss": round(float(np.mean(losses)) if losses else 0.0, 4),
            "val_accuracy": round(val_acc, 4),
            "val_cer": round(val_cer, 4),
        })
        if val_cer <= best_cer:
            best_cer = val_cer
            best_epoch = epoch
            paddle.save(model.state_dict(), str(best_weights))

    train_seconds = round(time.monotonic() - t_start, 2)
    recognizer = PaddleCTCRecognizer(weights_path=best_weights)
    val_eval = evaluate_ocr_recognizer(recognizer, dataset_dir, split="val")
    test_eval = evaluate_ocr_recognizer(recognizer, dataset_dir, split="test")
    size_mb = round(best_weights.stat().st_size / (1024 * 1024), 2)

    result = {
        "weights_path": str(best_weights),
        "model_size_mb": size_mb,
        "train_seconds": train_seconds,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "init_val_accuracy": round(init_acc, 4),
        "val": {k: v for k, v in val_eval.items() if k != "details"},
        "test": {k: v for k, v in test_eval.items() if k != "details"},
        "history": history,
    }
    save_json(output_dir / "ocr_metrics.json", result)
    save_json(output_dir / "ocr_test_predictions.json", test_eval["details"])
    return result


def export_ocr_onnx_and_quantize(
    weights_path: Path,
    export_dir: Path,
) -> dict[str, Path]:
    """将微调后的 PaddleOCR 模型导出为 FP32 ONNX，并通过动态量化生成 INT8 ONNX。"""
    import paddle
    from onnxruntime.quantization import QuantType, quantize_dynamic

    export_dir.mkdir(parents=True, exist_ok=True)
    fp32_prefix = export_dir / "ocr_fp32"
    fp32_onnx = export_dir / "ocr_fp32.onnx"
    int8_onnx = export_dir / "ocr_int8.onnx"

    paddle.set_device("cpu")
    model, _ = build_paddle_ctc_model()
    load_pretrained_or_checkpoint(model, weights_path)
    model.eval()

    x_spec = paddle.static.InputSpec(shape=[1, 3, OCR_IMG_H, OCR_IMG_W], dtype="float32", name="image")
    paddle.onnx.export(model, str(fp32_prefix), input_spec=[x_spec], opset_version=13)

    # 动态权重量化（QUInt8），无需破坏敏感首层特征，显著压缩体积并加速 CPU 推理
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QUInt8,
    )
    return {"fp32": fp32_onnx, "int8": int8_onnx}
