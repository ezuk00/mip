
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import expit, logit


# ==========================================
# 1. Feature 조합
# ==========================================

FEATURE_GROUPS = {
    "appearance": [
        "lab", "e0", "e1"
    ],
    "encoder": [
        "lab", "e1", "e2", "e3"
    ],
    "multiscale": [
        "lab", "e0", "e1", "e2", "d4"
    ],
    "decoder": [
        "d3", "d4"
    ]
}


# ==========================================
# 2. Multi-scale Feature 생성
# ==========================================

def make_feature_matrix(
    result,
    group="multiscale",
    feature_size=256
):

    selected = FEATURE_GROUPS[group]

    arrays = []

    for name in selected:

        if name == "lab":

            image = result["original_image"]
            info = result["info"]

            resized = cv2.resize(
                image,
                (
                    info["resized_width"],
                    info["resized_height"]
                ),
                interpolation=cv2.INTER_LINEAR
            )

            padded = cv2.copyMakeBorder(
                resized,
                info["pad_top"],
                info["pad_bottom"],
                info["pad_left"],
                info["pad_right"],
                cv2.BORDER_CONSTANT,
                value=(124, 116, 104)
            )

            lab = cv2.cvtColor(
                padded,
                cv2.COLOR_RGB2LAB
            ).astype(np.float32)

            lab = cv2.resize(
                lab,
                (feature_size, feature_size),
                interpolation=cv2.INTER_AREA
            )

            lab = lab / 255.0

            arrays.append(
                lab.reshape(-1, 3)
            )

        else:

            feature = result["features"][name]

            feature = F.interpolate(
                feature.unsqueeze(0),
                size=(
                    feature_size,
                    feature_size
                ),
                mode="bilinear",
                align_corners=False
            )[0]

            feature = F.normalize(
                feature,
                dim=0,
                eps=1e-6
            )

            matrix = (
                feature.permute(1, 2, 0)
                .reshape(
                    -1,
                    feature.shape[0]
                )
                .numpy()
            )

            arrays.append(matrix)

    matrix = np.concatenate(
        arrays,
        axis=1
    ).astype(np.float32)

    if not np.isfinite(matrix).all():
        raise RuntimeError(
            "Invalid feature values"
        )

    return matrix


# ==========================================
# 3. Support 픽셀 선택
# ==========================================

def sample_support_pixels(
    support,
    feature_size=256,
    max_samples=4000,
    seed=42
):

    rng = np.random.default_rng(seed)

    mask = support["mask"].astype(
        np.float32
    )

    valid = support["valid_mask"].astype(
        np.float32
    )

    wound_fraction = cv2.resize(
        mask,
        (feature_size, feature_size),
        interpolation=cv2.INTER_AREA
    )

    valid_fraction = cv2.resize(
        valid,
        (feature_size, feature_size),
        interpolation=cv2.INTER_AREA
    )

    fg = (
        (wound_fraction >= 0.75)
        & (valid_fraction >= 0.99)
    )

    if fg.sum() == 0:

        fg = (
            (wound_fraction > 0)
            & (valid_fraction >= 0.99)
        )

    bg = (
        (wound_fraction <= 0.01)
        & (valid_fraction >= 0.99)
    )

    # 상처 주변 배경
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (65, 65)
    )

    dilated = cv2.dilate(
        mask.astype(np.uint8),
        kernel
    )

    ring = (
        (dilated > 0)
        & (mask == 0)
        & (valid > 0)
    ).astype(np.float32)

    ring = cv2.resize(
        ring,
        (feature_size, feature_size),
        interpolation=cv2.INTER_AREA
    )

    local_bg = (
        bg & (ring >= 0.25)
    )

    global_bg = (
        bg & ~local_bg
    )

    fg_idx = np.flatnonzero(fg.ravel())

    local_idx = np.flatnonzero(
        local_bg.ravel()
    )

    global_idx = np.flatnonzero(
        global_bg.ravel()
    )

    all_bg_idx = np.flatnonzero(
        bg.ravel()
    )

    if len(fg_idx) == 0:
        raise RuntimeError(
            "No foreground samples"
        )

    if len(all_bg_idx) == 0:
        raise RuntimeError(
            "No background samples"
        )

    def sample(indices, n):

        return rng.choice(
            indices,
            size=min(n, len(indices)),
            replace=False
        )

    # 상처와 배경의 표본 수 균형 유지
    n = min(
        max_samples,
        len(fg_idx),
        len(all_bg_idx)
    )

    fg_selected = sample(
        fg_idx,
        n
    )

    local_selected = sample(
        local_idx,
        int(n * 0.7)
    )

    global_selected = sample(
        global_idx,
        n - len(local_selected)
    )

    bg_selected = np.concatenate([
        local_selected,
        global_selected
    ])

    # 부족한 배경 표본 보충
    if len(bg_selected) < n:

        remaining = np.setdiff1d(
            all_bg_idx,
            bg_selected
        )

        extra = sample(
            remaining,
            n - len(bg_selected)
        )

        bg_selected = np.concatenate([
            bg_selected,
            extra
        ])

    indices = np.concatenate([
        fg_selected,
        bg_selected
    ])

    labels = np.concatenate([
        np.ones(len(fg_selected)),
        np.zeros(len(bg_selected))
    ]).astype(np.int32)

    return indices, labels


# ==========================================
# 4. 환자별 분류기 학습
# ==========================================

def train_patient_classifier(
    support,
    group="multiscale",
    feature_size=256,
    regularization=0.1,
    seed=42
):

    matrix = make_feature_matrix(
        support,
        group,
        feature_size
    )

    indices, labels = sample_support_pixels(
        support,
        feature_size,
        seed=seed
    )

    x = matrix[indices]

    scaler = StandardScaler()

    x = scaler.fit_transform(x)

    # 극단적인 표준화 값 제한
    x = np.clip(x, -5.0, 5.0)

    classifier = LogisticRegression(
        C=regularization,
        solver="lbfgs",
        max_iter=500,
        random_state=seed
    )

    classifier.fit(
        x,
        labels
    )

    return {
        "scaler": scaler,
        "classifier": classifier,
        "group": group,
        "feature_size": feature_size,
        "foreground_samples":
            int((labels == 1).sum()),
        "background_samples":
            int((labels == 0).sum()),
        "feature_dimensions":
            int(x.shape[1]),
        "iterations":
            int(classifier.n_iter_.max())
    }


# ==========================================
# 5. Query 분류
# ==========================================

def predict_patient_probability(
    query,
    trained,
    image_size=512
):

    size = trained["feature_size"]

    matrix = make_feature_matrix(
        query,
        trained["group"],
        size
    )

    scaler = trained["scaler"]

    classifier = trained["classifier"]

    outputs = []

    # 메모리 사용량 제한
    for start in range(
        0, len(matrix), 8192
    ):

        x = matrix[
            start:start + 8192
        ]

        x = scaler.transform(x)

        x = np.clip(x, -5.0, 5.0)

        prob = classifier.predict_proba(
            x
        )[:, 1]

        outputs.append(prob)

    probability = np.concatenate(
        outputs
    ).reshape(size, size)

    probability = cv2.resize(
        probability.astype(np.float32),
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR
    )

    return probability


# ==========================================
# 6. Fusion
# ==========================================

def fuse_classifier_probability(
    baseline,
    personal,
    alpha=0.5,
    mode="constant"
):

    if mode == "constant":

        fused = (
            (1 - alpha) * baseline
            + alpha * personal
        )

    elif mode == "confidence":

        uncertainty = (
            1 - np.abs(2 * baseline - 1)
        )

        weight = alpha * uncertainty

        fused = (
            (1 - weight) * baseline
            + weight * personal
        )

    elif mode == "logit":

        b = logit(
            np.clip(
                baseline,
                1e-5,
                1 - 1e-5
            )
        )

        p = logit(
            np.clip(
                personal,
                1e-5,
                1 - 1e-5
            )
        )

        fused = expit(
            (1 - alpha) * b
            + alpha * p
        )

    else:

        raise ValueError(
            f"Unknown fusion mode: {mode}"
        )

    return np.clip(
        fused,
        0,
        1
    ).astype(np.float32)
