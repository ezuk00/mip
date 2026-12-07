
import numpy as np
import cv2

from src.personalization_v4 import (
    make_feature_matrix,
    train_patient_classifier,
    predict_patient_probability,
)


# ==========================================
# 1. Feature signature
# ==========================================

def normalize_vector(vector):

    vector = np.asarray(vector, dtype=np.float32)

    return vector / max(
        np.linalg.norm(vector), 1e-8
    )


def cosine_similarity(a, b):

    return float(
        np.clip(
            np.dot(
                normalize_vector(a),
                normalize_vector(b)
            ),
            -1.0,
            1.0
        )
    )


def make_signature(
    result,
    foreground,
    background,
    group="encoder",
    feature_size=256,
    min_pixels=100,
):

    matrix = make_feature_matrix(
        result,
        group=group,
        feature_size=feature_size
    )

    fg = cv2.resize(
        foreground.astype(np.float32),
        (feature_size, feature_size),
        interpolation=cv2.INTER_AREA
    ).reshape(-1) >= 0.75

    bg = cv2.resize(
        background.astype(np.float32),
        (feature_size, feature_size),
        interpolation=cv2.INTER_AREA
    ).reshape(-1) >= 0.75

    if fg.sum() < min_pixels:
        return None

    if bg.sum() < min_pixels:
        return None

    return {
        "foreground": normalize_vector(
            matrix[fg].mean(axis=0)
        ),
        "background": normalize_vector(
            matrix[bg].mean(axis=0)
        ),
        "foreground_pixels": int(fg.sum()),
        "background_pixels": int(bg.sum()),
    }


def signature_similarity(current, previous):

    fg_similarity = cosine_similarity(
        current["foreground"],
        previous["foreground"]
    )

    bg_similarity = cosine_similarity(
        current["background"],
        previous["background"]
    )

    return float(
        np.clip(
            (fg_similarity + bg_similarity) / 2,
            0.0,
            1.0
        )
    )


# ==========================================
# 2. Initial memory from T1 ground truth
# ==========================================

def initialize_memory(support, config):

    valid = support["valid_mask"] > 0

    foreground = (
        (support["mask"] > 0) & valid
    )

    background = (
        (support["mask"] == 0) & valid
    )

    signature = make_signature(
        support,
        foreground,
        background,
        group=config["group"],
        feature_size=config["feature_size"],
        min_pixels=1,
    )

    if signature is None:
        raise RuntimeError(
            "Cannot initialize T1 memory"
        )

    classifier = train_patient_classifier(
        support,
        group=config["group"],
        feature_size=config["feature_size"],
        regularization=config["C"],
        seed=config["seed"],
    )

    return [{
        "visit": 1,
        "source": "GT",
        "reliability": 1.0,
        "signature": signature,
        "classifier": classifier,
    }]


# ==========================================
# 3. Current visit signature
# ==========================================

def current_signature(query, config):

    probability = query["probability"]
    valid = query["valid_mask"] > 0

    foreground = (
        (probability >= 0.90) & valid
    )

    background = (
        (probability <= 0.10) & valid
    )

    return make_signature(
        query,
        foreground,
        background,
        group=config["group"],
        feature_size=config["feature_size"],
        min_pixels=100,
    )


# ==========================================
# 4. Memory selection
# ==========================================

def select_memory(
    memory,
    signature,
    mode="selective"
):

    if mode == "first":

        entry = memory[0]

    elif mode == "recent":

        entry = memory[-1]

    elif mode == "selective":

        if signature is None:
            return None, 0.0, 0.0

        entry = max(
            memory,
            key=lambda item: (
                signature_similarity(
                    signature,
                    item["signature"]
                )
                * (0.9 + 0.1 * item["reliability"])
            )
        )

    else:

        raise ValueError(mode)

    if signature is None:
        return entry, 0.0, 0.0

    similarity = signature_similarity(
        signature,
        entry["signature"]
    )

    score = similarity * (
        0.9 + 0.1 * entry["reliability"]
    )

    return entry, similarity, score


# ==========================================
# 5. Prediction and selective fusion
# ==========================================

def predict_with_memory(
    query,
    memory,
    config,
    mode="selective",
    adaptive=True,
    score_threshold=0.80,
    alpha_max=0.5,
):

    baseline = query["probability"]

    signature = current_signature(
        query, config
    )

    entry, similarity, score = select_memory(
        memory,
        signature,
        mode=mode
    )

    log = {
        "selected_visit": -1,
        "memory_source": "NONE",
        "similarity": similarity,
        "memory_score": score,
        "alpha_mean": 0.0,
        "alpha_max_used": 0.0,
        "memory_used": False,
        "memory_size": len(memory),
    }

    if entry is None:
        return baseline.copy(), log

    log["selected_visit"] = entry["visit"]
    log["memory_source"] = entry["source"]

    if adaptive and score < score_threshold:
        return baseline.copy(), log

    personal = predict_patient_probability(
        query,
        entry["classifier"],
        image_size=config["image_size"]
    )

    if adaptive:

        uncertainty = (
            1.0 - np.abs(2.0 * baseline - 1.0)
        )

        gate = np.clip(
            (score - score_threshold)
            / max(1.0 - score_threshold, 1e-6),
            0.0,
            1.0
        )

        alpha = (
            alpha_max * gate
            * (0.4 + 0.6 * uncertainty)
        )

    else:

        alpha = np.full_like(
            baseline, alpha_max
        )

    fused = (
        (1.0 - alpha) * baseline
        + alpha * personal
    )

    valid = query["valid_mask"] > 0

    log["alpha_mean"] = float(
        alpha[valid].mean()
    )

    log["alpha_max_used"] = float(
        alpha[valid].max()
    )

    log["memory_used"] = bool(
        alpha[valid].max() > 0
    )

    return fused.astype(np.float32), log


# ==========================================
# 6. Reliable memory update
# ==========================================

def update_memory(
    memory,
    query,
    final_probability,
    visit,
    config,
    confidence_threshold=0.90,
    min_pixels=100,
    prediction_reliability=0.95,
):

    baseline = query["probability"]
    valid = query["valid_mask"] > 0

    foreground = (
        (baseline >= confidence_threshold)
        & (final_probability >= confidence_threshold)
        & valid
    )

    background = (
        (baseline <= 1.0 - confidence_threshold)
        & (
            final_probability
            <= 1.0 - confidence_threshold
        )
        & valid
    )

    signature = make_signature(
        query,
        foreground,
        background,
        group=config["group"],
        feature_size=config["feature_size"],
        min_pixels=min_pixels,
    )

    if signature is None:
        return False, "insufficient_reliable_pixels"

    reliable = foreground | background

    pseudo_support = dict(query)

    pseudo_support["mask"] = (
        foreground.astype(np.uint8)
    )

    pseudo_support["valid_mask"] = (
        reliable.astype(np.uint8)
    )

    # Skip unusable pseudo-labels safely.
    try:

        classifier = train_patient_classifier(
            pseudo_support,
            group=config["group"],
            feature_size=config["feature_size"],
            regularization=config["C"],
            seed=config["seed"],
        )

    except ValueError as error:

        return False, f"classifier_error: {error}"

    fg_confidence = float(
        baseline[foreground].mean()
    )

    bg_confidence = float(
        (1.0 - baseline[background]).mean()
    )

    reliability = (
        prediction_reliability
        * (fg_confidence + bg_confidence) / 2
    )

    memory.append({
        "visit": int(visit),
        "source": "PRED",
        "reliability": float(reliability),
        "signature": signature,
        "classifier": classifier,
    })

    return True, "stored"
