
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import (
    read_image,
    read_mask,
    resize_and_pad,
    normalize_image,
    restore_mask
)


ROOT = Path(__file__).resolve().parents[1]


FEATURE_LAYERS = [
    "e0", "e1", "e2", "e3", "e4",
    "d1", "d2", "d3", "d4"
]


# ==========================================
# 1. U-Net 내부 Feature 추출
# ==========================================

@torch.inference_mode()
def extract_features(
    model,
    image_path,
    device,
    image_size=512,
    mask_path=None
):

    model.eval()

    original_image = read_image(
        image_path
    )

    h, w = original_image.shape[:2]

    if mask_path is None:

        original_mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )

    else:

        original_mask = read_mask(
            mask_path
        )

        if original_mask.shape != (h, w):

            raise ValueError(
                "Image and mask shape mismatch"
            )

    image, mask, valid_mask, info = (
        resize_and_pad(
            original_image,
            original_mask,
            image_size
        )
    )

    x = normalize_image(image)

    x = x.unsqueeze(0).to(device)

    # Encoder
    e0 = model.encoder0(x)

    e1 = model.encoder1(
        model.pool(e0)
    )

    e2 = model.encoder2(e1)

    e3 = model.encoder3(e2)

    e4 = model.encoder4(e3)

    # Decoder
    d1 = model.decoder1(e4, e3)

    d2 = model.decoder2(d1, e2)

    d3 = model.decoder3(d2, e1)

    d4 = model.decoder4(d3, e0)

    # Segmentation Head
    logits = model.head(d4)

    logits = F.interpolate(
        logits,
        size=x.shape[-2:],
        mode="bilinear",
        align_corners=False
    )

    probability = torch.sigmoid(
        logits
    )[0, 0]

    features = {
        "e0": e0,
        "e1": e1,
        "e2": e2,
        "e3": e3,
        "e4": e4,
        "d1": d1,
        "d2": d2,
        "d3": d3,
        "d4": d4
    }

    features = {
        name: value[0].float().cpu()
        for name, value in features.items()
    }

    return {
        "original_image": original_image,
        "original_gt": original_mask,
        "mask": mask,
        "valid_mask": valid_mask,
        "info": info,
        "features": features,
        "probability":
            probability.float().cpu().numpy()
    }


# ==========================================
# 2. Feature 해상도에 맞는 Mask 생성
# ==========================================

def resize_feature_masks(
    mask,
    valid_mask,
    feature_size
):

    mask_tensor = torch.from_numpy(
        mask.astype(np.float32)
    )[None, None]

    valid_tensor = torch.from_numpy(
        valid_mask.astype(np.float32)
    )[None, None]

    # Area interpolation을 이용해
    # 각 Feature 위치의 상처 점유율 계산
    wound_fraction = F.interpolate(
        mask_tensor,
        size=feature_size,
        mode="area"
    )[0, 0]

    valid_fraction = F.interpolate(
        valid_tensor,
        size=feature_size,
        mode="area"
    )[0, 0]

    wound_fraction = (
        wound_fraction
        / valid_fraction.clamp_min(1e-6)
    ).clamp(0, 1)

    valid = valid_fraction >= 0.99

    return wound_fraction, valid


# ==========================================
# 3. 환자별 Foreground / Background
#    Prototype 생성
# ==========================================

def build_prototype(
    feature,
    mask,
    valid_mask,
    background_mode="local",
    local_radius=32
):

    channels, h, w = feature.shape

    wound_fraction, valid = (
        resize_feature_masks(
            mask,
            valid_mask,
            (h, w)
        )
    )

    # 충분히 상처가 포함된 Feature 선택
    foreground = (
        (wound_fraction >= 0.5)
        & valid
    )

    # 작은 상처가 저해상도에서
    # 사라지는 경우 완화
    if foreground.sum() == 0:

        foreground = (
            (wound_fraction > 0)
            & valid
        )

    background = (
        (wound_fraction <= 0.01)
        & valid
    )

    if background_mode == "local":

        kernel_size = (
            2 * local_radius + 1
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size)
        )

        dilated = cv2.dilate(
            mask.astype(np.uint8),
            kernel
        )

        ring = (
            (dilated > 0)
            & (mask == 0)
            & (valid_mask > 0)
        ).astype(np.float32)

        ring_tensor = torch.from_numpy(
            ring
        )[None, None]

        ring_fraction = F.interpolate(
            ring_tensor,
            size=(h, w),
            mode="area"
        )[0, 0]

        local_background = (
            background
            & (ring_fraction >= 0.25)
        )

        # 주변 배경 Feature가 충분한 경우
        # Local Background 사용
        if local_background.sum() >= 3:

            background = local_background

    elif background_mode != "global":

        raise ValueError(
            "Unknown background mode"
        )

    if foreground.sum() == 0:

        raise ValueError(
            "No foreground feature"
        )

    if background.sum() == 0:

        raise ValueError(
            "No background feature"
        )

    # 각 위치의 Feature vector 정규화
    normalized = F.normalize(
        feature,
        p=2,
        dim=0,
        eps=1e-6
    )

    vectors = normalized.permute(
        1, 2, 0
    )

    fg_vectors = vectors[
        foreground
    ]

    bg_vectors = vectors[
        background
    ]

    fg_prototype = F.normalize(
        fg_vectors.mean(dim=0),
        dim=0,
        eps=1e-6
    )

    bg_prototype = F.normalize(
        bg_vectors.mean(dim=0),
        dim=0,
        eps=1e-6
    )

    similarity = torch.dot(
        fg_prototype,
        bg_prototype
    ).item()

    return {
        "foreground": fg_prototype,
        "background": bg_prototype,
        "foreground_count":
            int(foreground.sum().item()),
        "background_count":
            int(background.sum().item()),
        "prototype_similarity":
            float(similarity),
        "channels": channels,
        "height": h,
        "width": w
    }


# ==========================================
# 4. Query Similarity Map
# ==========================================

def calculate_similarity_maps(
    query_feature,
    prototype,
    image_size=512,
    temperature=0.1
):

    if temperature <= 0:

        raise ValueError(
            "Temperature must be positive"
        )

    normalized = F.normalize(
        query_feature,
        p=2,
        dim=0,
        eps=1e-6
    )

    fg = prototype[
        "foreground"
    ][:, None, None]

    bg = prototype[
        "background"
    ][:, None, None]

    fg_similarity = (
        normalized * fg
    ).sum(dim=0)

    bg_similarity = (
        normalized * bg
    ).sum(dim=0)

    margin = (
        fg_similarity - bg_similarity
    )

    def upsample(tensor):

        return F.interpolate(
            tensor[None, None],
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False
        )[0, 0]

    fg_similarity = upsample(
        fg_similarity
    )

    bg_similarity = upsample(
        bg_similarity
    )

    margin = upsample(
        margin
    )

    probability = torch.sigmoid(
        margin / temperature
    )

    return {
        "foreground_similarity":
            fg_similarity.numpy(),
        "background_similarity":
            bg_similarity.numpy(),
        "margin": margin.numpy(),
        "probability":
            probability.numpy()
    }


# ==========================================
# 5. Probability -> Original Mask
# ==========================================

def probability_to_mask(
    probability,
    valid_mask,
    info,
    threshold=0.5
):

    mask = (
        probability >= threshold
    ).astype(np.uint8)

    mask = mask * (
        valid_mask > 0
    ).astype(np.uint8)

    return restore_mask(
        mask,
        info
    )


# ==========================================
# 6. Confidence-guided Fusion
# ==========================================

def fuse_prototype_probability(
    baseline_probability,
    prototype_probability,
    alpha=0.25,
    mode="constant",
    gamma=1.0
):

    if not 0 <= alpha <= 1:

        raise ValueError(
            "Invalid alpha"
        )

    if mode == "constant":

        weight = alpha

    elif mode == "confidence":

        # Baseline probability가 0.5에
        # 가까울수록 환자 특징을 많이 반영
        uncertainty = (
            1.0
            - np.abs(
                2.0 * baseline_probability - 1.0
            )
        )

        uncertainty = np.clip(
            uncertainty,
            0.0,
            1.0
        )

        weight = (
            alpha * uncertainty ** gamma
        )

    else:

        raise ValueError(
            "Unknown fusion mode"
        )

    fused = (
        (1.0 - weight)
        * baseline_probability
        + weight
        * prototype_probability
    )

    return np.clip(
        fused,
        0.0,
        1.0
    )
