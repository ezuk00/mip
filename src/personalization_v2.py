
import numpy as np
import torch
import torch.nn as nn

from src.dataset import (
    WoundDataset,
    restore_mask
)

from src.losses import BCEDiceLoss

from src.personalization import (
    set_seed,
    make_support_batch
)

from src.inference import (
    predict_image,
    calculate_metrics
)


# ==========================================
# 1. 학습 범위 설정
# ==========================================

def configure_model(model, mode):

    for param in model.parameters():
        param.requires_grad = False

    if mode == "head_only":

        trainable_modules = [
            model.head
        ]

    elif mode == "decoder_head":

        trainable_modules = [
            model.decoder1,
            model.decoder2,
            model.decoder3,
            model.decoder4,
            model.head
        ]

    else:
        raise ValueError(
            f"Unknown mode: {mode}"
        )

    for module in trainable_modules:

        for param in module.parameters():
            param.requires_grad = True

    model.eval()

    for module in trainable_modules:
        module.train()

    # BatchNorm running statistics 고정
    for module in model.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm
        ):
            module.eval()

    return model


# ==========================================
# 2. 학습 파라미터 수
# ==========================================

def parameter_summary(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_percent":
            100 * trainable / total
    }


# ==========================================
# 3. 개선된 환자별 추가 학습
# ==========================================

def adapt_patient(
    model,
    support_df,
    device,
    mode="head_only",
    learning_rate=1e-5,
    steps=10,
    batch_size=4,
    image_size=512,
    seed=42
):

    set_seed(seed)

    if len(support_df) != 1:
        raise ValueError(
            "Exactly one support image required"
        )

    if not support_df[
        "visit_role"
    ].eq("support").all():
        raise ValueError("Invalid support role")

    if not support_df[
        "wound_mask_quality"
    ].eq("양호").all():
        raise ValueError("Invalid support mask")

    dataset = WoundDataset(
        support_df,
        image_size=image_size,
        augment=True
    )

    model = configure_model(
        model,
        mode
    )

    optimizer = torch.optim.AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=learning_rate,
        weight_decay=1e-4
    )

    criterion = BCEDiceLoss(
        bce_weight=0.5,
        dice_weight=0.5
    )

    history = []

    for step in range(1, steps + 1):

        images, masks, valid_masks = (
            make_support_batch(
                dataset,
                batch_size,
                device
            )
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(images)

        loss = criterion(
            logits,
            masks,
            valid_masks
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite training loss"
            )

        loss.backward()

        optimizer.step()

        history.append({
            "step": step,
            "loss": float(loss.item())
        })

    model.eval()

    return model, history


# ==========================================
# 4. Probability Fusion
# ==========================================

def fuse_predictions(
    baseline_result,
    personalized_result,
    alpha=0.25,
    threshold=0.5
):

    if not 0 <= alpha <= 1:
        raise ValueError(
            "Alpha must be between 0 and 1"
        )

    base_prob = baseline_result[
        "probability"
    ]

    personal_prob = personalized_result[
        "probability"
    ]

    if base_prob.shape != personal_prob.shape:
        raise ValueError(
            "Probability shape mismatch"
        )

    if baseline_result["info"] != personalized_result["info"]:
        raise ValueError(
            "Preprocessing geometry mismatch"
        )

    fused_probability = (
        (1 - alpha) * base_prob
        + alpha * personal_prob
    )

    valid_mask = baseline_result[
        "valid_mask"
    ]

    processed_mask = (
        fused_probability >= threshold
    ).astype(np.uint8)

    processed_mask *= valid_mask

    original_mask = restore_mask(
        processed_mask,
        baseline_result["info"]
    )

    return {
        "probability": fused_probability,
        "processed_mask": processed_mask,
        "original_mask": original_mask
    }


# ==========================================
# 5. 고정 Support 영상 평가
# ==========================================

@torch.inference_mode()
def evaluate_support(
    model,
    support_df,
    device,
    image_size=512,
    threshold=0.5
):

    dataset = WoundDataset(
        support_df,
        image_size=image_size,
        augment=False
    )

    sample = dataset[0]

    model.eval()

    image = sample["image"].unsqueeze(0).to(device)
    mask = sample["mask"].unsqueeze(0).to(device)
    valid = sample["valid_mask"].unsqueeze(0).to(device)

    logits = model(image)

    criterion = BCEDiceLoss(
        bce_weight=0.5,
        dice_weight=0.5
    )

    loss = criterion(
        logits,
        mask,
        valid
    )

    prediction = (
        torch.sigmoid(logits) >= threshold
    ).float() * valid

    metrics = calculate_metrics(
        prediction[0, 0].cpu().numpy(),
        (mask * valid)[0, 0].cpu().numpy()
    )

    return {
        "support_loss": float(loss.item()),
        "support_dice": metrics["dice"]
    }
