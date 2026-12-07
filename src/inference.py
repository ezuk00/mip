
from pathlib import Path

import cv2
import numpy as np
import torch

from src.dataset import (
    read_image,
    read_mask,
    resize_and_pad,
    normalize_image,
    restore_mask
)


# ==========================================
# 1. 단일 이미지 추론
# ==========================================

@torch.inference_mode()
def predict_image(
    model,
    image_path,
    device,
    image_size=512,
    threshold=0.5
):

    model.eval()

    original_image = read_image(image_path)

    h, w = original_image.shape[:2]

    dummy_mask = np.zeros(
        (h, w),
        dtype=np.uint8
    )

    image, _, valid_mask, info = resize_and_pad(
        original_image,
        dummy_mask,
        image_size
    )

    image_tensor = normalize_image(image)

    image_tensor = image_tensor.unsqueeze(0).to(device)

    logits = model(image_tensor)

    probability = torch.sigmoid(logits)

    probability = (
        probability[0, 0]
        .detach()
        .cpu()
        .numpy()
    )

    # Threshold 적용
    prediction = (
        probability >= threshold
    ).astype(np.uint8)

    # Padding 영역 제거
    prediction = prediction * valid_mask

    # 원본 해상도 복원
    restored_prediction = restore_mask(
        prediction,
        info
    )

    return {
        "original_image": original_image,
        "probability": probability,
        "processed_mask": prediction,
        "original_mask": restored_prediction,
        "valid_mask": valid_mask,
        "info": info
    }


# ==========================================
# 2. Binary Segmentation Metrics
# ==========================================

def calculate_metrics(prediction, ground_truth):

    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    if pred.shape != gt.shape:
        raise ValueError(
            "Prediction and GT shape mismatch"
        )

    tp = np.count_nonzero(pred & gt)
    fp = np.count_nonzero(pred & ~gt)
    fn = np.count_nonzero(~pred & gt)
    tn = np.count_nonzero(~pred & ~gt)

    def divide(a, b, empty_value=0.0):
        return float(a / b) if b else empty_value

    dice = divide(
        2 * tp,
        2 * tp + fp + fn,
        empty_value=1.0
    )

    iou = divide(
        tp,
        tp + fp + fn,
        empty_value=1.0
    )

    precision = divide(tp, tp + fp)

    recall = divide(tp, tp + fn)

    accuracy = divide(
        tp + tn,
        tp + tn + fp + fn
    )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn)
    }


# ==========================================
# 3. 예측 마스크 저장
# ==========================================

def save_binary_mask(mask, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    mask = (mask > 0).astype(np.uint8) * 255

    success = cv2.imwrite(
        str(output_path),
        mask
    )

    if not success:
        raise IOError(
            f"Failed to save mask: {output_path}"
        )

    return output_path


# ==========================================
# 4. Overlay 생성
# ==========================================

def create_overlay(
    image,
    mask,
    color=(255, 0, 0),
    alpha=0.4
):

    overlay = image.copy()

    mask_bool = mask.astype(bool)

    color_array = np.array(
        color,
        dtype=np.float32
    )

    overlay[mask_bool] = (
        image[mask_bool].astype(np.float32)
        * (1 - alpha)
        + color_array * alpha
    ).astype(np.uint8)

    return overlay


# ==========================================
# 5. Error Map 생성
# ==========================================

def create_error_map(prediction, ground_truth):

    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    h, w = gt.shape

    error_map = np.zeros(
        (h, w, 3),
        dtype=np.uint8
    )

    # TP: Green
    error_map[pred & gt] = (0, 200, 0)

    # FP: Red
    error_map[pred & ~gt] = (255, 0, 0)

    # FN: Blue
    error_map[~pred & gt] = (0, 100, 255)

    return error_map


# ==========================================
# 6. RGB 이미지 저장
# ==========================================

def save_rgb_image(image, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    bgr_image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    success = cv2.imwrite(
        str(output_path),
        bgr_image
    )

    if not success:
        raise IOError(
            f"Failed to save image: {output_path}"
        )

    return output_path
