
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.dataset import (
    WoundDataset,
    read_mask
)

from src.model import ResNet34UNet
from src.losses import BCEDiceLoss
from src.inference import (
    predict_image,
    calculate_metrics
)


ROOT = Path(__file__).resolve().parents[1]

BASELINE_PATH = (
    ROOT / "models" / "baseline" / "best_model.pth"
)


# ==========================================
# 1. Random Seed
# ==========================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. Baseline Model 불러오기
# ==========================================

def load_baseline_model(
    device,
    checkpoint_path=BASELINE_PATH
):

    model = ResNet34UNet(
        pretrained=False
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    state_dict = None

    for key in [
        "model_state_dict",
        "model_state",
        "state_dict",
        "model"
    ]:

        if key in checkpoint:

            candidate = checkpoint[key]

            if isinstance(candidate, dict):
                state_dict = candidate
                break

    if state_dict is None:

        if all(
            torch.is_tensor(v)
            for v in checkpoint.values()
        ):
            state_dict = checkpoint

        else:
            raise KeyError(
                f"Checkpoint keys: {list(checkpoint.keys())}"
            )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    return model


# ==========================================
# 3. Fine-tuning 준비
# ==========================================

def prepare_finetuning(model):

    # Encoder 가중치 고정
    model.freeze_encoder()

    # Decoder 및 Head 학습
    model.train()

    # Encoder BatchNorm 통계 고정
    model.set_encoder_eval()

    # 전체 BatchNorm 통계 고정
    # Support 영상이 한 장이므로
    # 불안정한 통계 업데이트 방지
    for module in model.modules():

        if isinstance(module, nn.BatchNorm2d):
            module.eval()

    return model


# ==========================================
# 4. Support Batch 생성
# ==========================================

def make_support_batch(
    dataset,
    batch_size,
    device
):

    samples = [
        dataset[0]
        for _ in range(batch_size)
    ]

    images = torch.stack([
        sample["image"]
        for sample in samples
    ]).to(device)

    masks = torch.stack([
        sample["mask"]
        for sample in samples
    ]).to(device)

    valid_masks = torch.stack([
        sample["valid_mask"]
        for sample in samples
    ]).to(device)

    return images, masks, valid_masks


# ==========================================
# 5. Patient-Specific Fine-tuning
# ==========================================

def finetune_patient(
    model,
    support_df,
    device,
    learning_rate=1e-5,
    steps=25,
    batch_size=4,
    image_size=512,
    seed=42
):

    set_seed(seed)

    if len(support_df) != 1:
        raise ValueError(
            "Exactly one support image is required."
        )

    if not support_df["visit_role"].eq("support").all():
        raise ValueError("Invalid support data.")

    if not support_df["wound_mask_quality"].eq("양호").all():
        raise ValueError("Support mask failed QC.")

    patient_id = str(
        support_df.iloc[0]["patient_id"]
    )

    support_dataset = WoundDataset(
        support_df,
        image_size=image_size,
        augment=True
    )

    model = prepare_finetuning(model)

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
                support_dataset,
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
            raise RuntimeError("Non-finite loss")

        loss.backward()

        optimizer.step()

        history.append({
            "patient_id": patient_id,
            "step": step,
            "loss": float(loss.item()),
            "learning_rate": learning_rate
        })

    model.eval()

    return model, pd.DataFrame(history)


# ==========================================
# 6. Query 영상 평가
# ==========================================

@torch.inference_mode()
def evaluate_patient(
    model,
    query_df,
    device,
    image_size=512,
    threshold=0.5
):

    model.eval()

    records = []

    for _, row in query_df.iterrows():

        image_path = ROOT / row["image_path"]

        mask_path = (
            ROOT / row["wound_mask_path"]
        )

        result = predict_image(
            model=model,
            image_path=image_path,
            device=device,
            image_size=image_size,
            threshold=threshold
        )

        ground_truth = read_mask(mask_path)

        metrics = calculate_metrics(
            result["original_mask"],
            ground_truth
        )

        records.append({
            "patient_id": row["patient_id"],
            "visit": int(row["visit"]),
            "difficulty": row["difficulty"],
            "wound_mask_quality":
                row["wound_mask_quality"],
            "tissue_mask_quality":
                row["tissue_mask_quality"],
            **metrics
        })

    return pd.DataFrame(records)
