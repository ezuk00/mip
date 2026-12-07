
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset


# ==========================================
# 1. 기본 설정
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_SIZE = 512

IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


# ==========================================
# 2. 이미지 및 마스크 읽기
# ==========================================

def read_image(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            f"Cannot read image: {path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    return image


def read_mask(path):

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        raise ValueError(
            f"Cannot read mask: {path}"
        )

    mask = (mask == 255).astype(np.uint8)

    return mask


# ==========================================
# 3. 종횡비 유지 Resize + Padding
# ==========================================

def resize_and_pad(
    image,
    mask,
    target_size=IMAGE_SIZE
):

    h, w = image.shape[:2]

    if mask.shape != (h, w):
        raise ValueError(
            "Image and mask size mismatch"
        )

    scale = min(
        target_size / h,
        target_size / w
    )

    new_h = max(1, round(h * scale))
    new_w = max(1, round(w * scale))

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR
    )

    resized_image = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=interpolation
    )

    resized_mask = cv2.resize(
        mask,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top

    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left

    padded_image = cv2.copyMakeBorder(
        resized_image,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(124, 116, 104)
    )

    padded_mask = cv2.copyMakeBorder(
        resized_mask,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=0
    )

    # 실제 영상 영역과 Padding 영역 구분
    valid_mask = np.zeros(
        (target_size, target_size),
        dtype=np.uint8
    )

    valid_mask[
        pad_top:pad_top + new_h,
        pad_left:pad_left + new_w
    ] = 1

    info = {
        "original_height": h,
        "original_width": w,
        "resized_height": new_h,
        "resized_width": new_w,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "pad_left": pad_left,
        "pad_right": pad_right
    }

    return (
        padded_image,
        padded_mask,
        valid_mask,
        info
    )


# ==========================================
# 4. Data Augmentation
# ==========================================

def augment_image(image, mask, valid_mask):

    # Horizontal Flip
    if np.random.random() < 0.5:

        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
        valid_mask = np.flip(valid_mask, axis=1)

    # Vertical Flip
    if np.random.random() < 0.3:

        image = np.flip(image, axis=0)
        mask = np.flip(mask, axis=0)
        valid_mask = np.flip(valid_mask, axis=0)

    # 90-degree Rotation
    if np.random.random() < 0.5:

        k = np.random.randint(1, 4)

        image = np.rot90(image, k)
        mask = np.rot90(mask, k)
        valid_mask = np.rot90(valid_mask, k)

    # Mild brightness and contrast variation
    if np.random.random() < 0.5:

        alpha = np.random.uniform(0.85, 1.15)
        beta = np.random.uniform(-15, 15)

        image = (
            image.astype(np.float32) * alpha
            + beta
        )

        image = np.clip(
            image, 0, 255
        ).astype(np.uint8)

    return (
        np.ascontiguousarray(image),
        np.ascontiguousarray(mask),
        np.ascontiguousarray(valid_mask)
    )


# ==========================================
# 5. ImageNet Normalization
# ==========================================

def normalize_image(image):

    image = image.astype(np.float32) / 255.0

    image = (
        image - IMAGENET_MEAN
    ) / IMAGENET_STD

    image = np.transpose(
        image,
        (2, 0, 1)
    )

    return torch.from_numpy(
        np.ascontiguousarray(image)
    ).float()


def denormalize_image(tensor):

    image = tensor.detach().cpu().numpy()

    image = np.transpose(
        image,
        (1, 2, 0)
    )

    image = (
        image * IMAGENET_STD
        + IMAGENET_MEAN
    )

    image = np.clip(image, 0, 1)

    return image


# ==========================================
# 6. 원본 해상도로 마스크 복원
# ==========================================

def restore_mask(mask, info):

    top = int(info["pad_top"])
    left = int(info["pad_left"])

    new_h = int(info["resized_height"])
    new_w = int(info["resized_width"])

    original_h = int(info["original_height"])
    original_w = int(info["original_width"])

    cropped = mask[
        top:top + new_h,
        left:left + new_w
    ]

    restored = cv2.resize(
        cropped.astype(np.uint8),
        (original_w, original_h),
        interpolation=cv2.INTER_NEAREST
    )

    return restored


# ==========================================
# 7. PyTorch Dataset
# ==========================================

class WoundDataset(Dataset):

    def __init__(
        self,
        dataframe,
        image_size=IMAGE_SIZE,
        augment=False
    ):

        self.df = dataframe.reset_index(
            drop=True
        ).copy()

        self.image_size = image_size
        self.augment = augment

        if len(self.df) == 0:
            raise ValueError(
                "Dataset is empty"
            )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = ROOT / row["image_path"]

        mask_path = (
            ROOT / row["wound_mask_path"]
        )

        image = read_image(image_path)
        mask = read_mask(mask_path)

        image, mask, valid_mask, info = (
            resize_and_pad(
                image,
                mask,
                self.image_size
            )
        )

        if self.augment:

            image, mask, valid_mask = (
                augment_image(
                    image,
                    mask,
                    valid_mask
                )
            )

        image_tensor = normalize_image(image)

        mask_tensor = torch.from_numpy(
            np.ascontiguousarray(mask)
        ).unsqueeze(0).float()

        valid_tensor = torch.from_numpy(
            np.ascontiguousarray(valid_mask)
        ).unsqueeze(0).float()

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "valid_mask": valid_tensor,
            "patient_id": str(row["patient_id"]),
            "visit": int(row["visit"]),
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "info": info
        }


# ==========================================
# 8. 실험 데이터 불러오기
# ==========================================

def load_manifest():

    path = (
        ROOT / "results" / "data_split"
        / "experiment_manifest.csv"
    )

    return pd.read_csv(path)


def get_train_dataframe():

    df = load_manifest()

    return df[
        (df["experiment_split"] == "train")
        & (df["use_wound_train"] == True)
    ].copy()


def get_eval_dataframe(
    split="val",
    role="query"
):

    df = load_manifest()

    return df[
        (df["experiment_split"] == split)
        & (df["visit_role"] == role)
        & (df["status"] == "PASS")
    ].copy()
