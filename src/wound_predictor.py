
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import joblib

from src.personalization import (
    load_baseline_model,
    set_seed,
)

from src.personalization_v3 import (
    extract_features,
    probability_to_mask,
)

from src.personalization_v5 import (
    initialize_memory,
    predict_with_memory,
    update_memory,
)

from src.inference import create_overlay


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    ROOT / "models/baseline/best_model.pth"
)

DEFAULT_CONFIG = (
    ROOT / "models/personalization_final/"
    "temporal_final_config.json"
)


class WoundPredictor:

    METHODS = {
        "baseline": "A_baseline",
        "recent_fixed": "D_recent_fixed",
        "stmf": "F_STMF",
    }

    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        config_path=DEFAULT_CONFIG,
        device=None,
    ):

        self.device = torch.device(
            device or (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        with open(config_path, encoding="utf-8") as f:
            self.final_config = json.load(f)

        self.config = {
            "group": self.final_config["feature_group"],
            "C": self.final_config["C"],
            "feature_size": self.final_config["feature_size"],
            "image_size": self.final_config["image_size"],
            "seed": self.final_config["seed"],
            "threshold": self.final_config[
                "segmentation_threshold"
            ],
            "alpha": self.final_config["alpha"],
        }

        self.confidence_threshold = (
            self.final_config["confidence_threshold"]
        )

        self.min_pixels = self.final_config["min_pixels"]
        self.score_threshold = 0.80

        set_seed(self.config["seed"])

        self.model = load_baseline_model(
            self.device,
            checkpoint_path=checkpoint_path,
        )

        self.model.eval()

        self.patients = {}

        print(
            f"WoundPredictor ready: {self.device}"
        )

    @staticmethod
    def area_ratio(mask):

        return float(
            np.count_nonzero(mask)
            / mask.size * 100.0
        )

    @staticmethod
    def binary_mask(mask):

        return (
            (np.asarray(mask) > 0)
            .astype(np.uint8) * 255
        )

    def initialize_patient(
        self,
        patient_id,
        image_path,
        mask_path,
        overwrite=False,
    ):

        patient_id = str(patient_id)

        if patient_id in self.patients and not overwrite:
            raise ValueError(
                f"{patient_id} already initialized"
            )

        image_path = Path(image_path)
        mask_path = Path(mask_path)

        image = cv2.imread(str(image_path))
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None or mask is None:
            raise ValueError("Cannot read T1 image or mask")

        if image.shape[:2] != mask.shape:
            raise ValueError("Image/mask shape mismatch")

        if not np.isin(mask, [0, 255]).all():
            raise ValueError(
                "T1 mask must contain only 0 and 255"
            )

        if not np.any(mask == 255):
            raise ValueError("T1 wound mask is empty")

        if not np.any(mask == 0):
            raise ValueError("T1 background is empty")

        support = extract_features(
            self.model,
            str(image_path),
            self.device,
            image_size=self.config["image_size"],
            mask_path=str(mask_path),
        )

        initial_memory = initialize_memory(
            support,
            self.config,
        )

        original_mask = self.binary_mask(
            support["original_gt"]
        )

        ratio = self.area_ratio(original_mask)

        self.patients[patient_id] = {
            "last_visit": 1,
            "memory": {
                "recent_fixed": list(initial_memory),
                "stmf": list(initial_memory),
            },
            "history": {
                method: [{
                    "visit": 1,
                    "ratio": ratio,
                    "source": "GT",
                    "change_from_first": 0.0,
                    "change_from_previous": 0.0,
                }]
                for method in self.METHODS
            },
        }

        return {
            "patient_id": patient_id,
            "visit": 1,
            "source": "GT",
            "image": support["original_image"],
            "mask": original_mask,
            "wound_ratio": ratio,
        }

    def predict_visit(
        self,
        patient_id,
        image_path,
        visit,
    ):

        patient_id = str(patient_id)
        visit = int(visit)

        if patient_id not in self.patients:
            raise ValueError(
                "Initialize patient with T1 first"
            )

        state = self.patients[patient_id]

        if visit <= state["last_visit"]:
            raise ValueError(
                "Visits must be processed in chronological order"
            )

        query = extract_features(
            self.model,
            str(image_path),
            self.device,
            image_size=self.config["image_size"],
        )

        original_image = query["original_image"]

        results = {}

        # Work on temporary copies before committing state.
        pending_memory = {
            name: list(memory)
            for name, memory in state["memory"].items()
        }

        pending_history = {
            name: list(history)
            for name, history in state["history"].items()
        }

        for method in self.METHODS:

            if method == "baseline":

                probability = query["probability"].copy()

                log = {
                    "selected_visit": -1,
                    "memory_source": "NONE",
                    "memory_score": 0.0,
                    "alpha_mean": 0.0,
                    "memory_used": False,
                    "memory_updated": False,
                    "update_reason": "baseline",
                }

            else:

                memory = pending_memory[method]

                mode = (
                    "recent"
                    if method == "recent_fixed"
                    else "selective"
                )

                adaptive = method == "stmf"

                probability, log = predict_with_memory(
                    query,
                    memory,
                    self.config,
                    mode=mode,
                    adaptive=adaptive,
                    score_threshold=self.score_threshold,
                    alpha_max=self.config["alpha"],
                )

                if log["selected_visit"] >= visit:
                    raise RuntimeError(
                        "Temporal leakage detected"
                    )

                updated, reason = update_memory(
                    memory,
                    query,
                    probability,
                    visit,
                    self.config,
                    confidence_threshold=(
                        self.confidence_threshold
                    ),
                    min_pixels=self.min_pixels,
                )

                log["memory_updated"] = bool(updated)
                log["update_reason"] = reason

            original_mask = probability_to_mask(
                probability,
                query["valid_mask"],
                query["info"],
                threshold=self.config["threshold"],
            )

            original_mask = self.binary_mask(
                original_mask
            )

            ratio = self.area_ratio(original_mask)

            history = pending_history[method]

            first_ratio = history[0]["ratio"]
            previous_ratio = history[-1]["ratio"]

            record = {
                "visit": visit,
                "ratio": ratio,
                "source": "PRED",
                "change_from_first": (
                    ratio - first_ratio
                ),
                "change_from_previous": (
                    ratio - previous_ratio
                ),
            }

            history.append(record)

            overlay = create_overlay(
                original_image,
                original_mask,
            )

            results[method] = {
                "method": method,
                "mask": original_mask,
                "probability": probability,
                "overlay": overlay,
                "wound_pixels": int(
                    np.count_nonzero(original_mask)
                ),
                "wound_ratio": ratio,
                "change_from_first": (
                    ratio - first_ratio
                ),
                "change_from_previous": (
                    ratio - previous_ratio
                ),
                "memory_log": log,
            }

        state["memory"] = pending_memory
        state["history"] = pending_history
        state["last_visit"] = visit

        return {
            "patient_id": patient_id,
            "visit": visit,
            "image": original_image,
            "height": original_image.shape[0],
            "width": original_image.shape[1],
            "results": results,
        }

    def get_history(
        self,
        patient_id,
        method="recent_fixed",
    ):

        return [
            dict(row)
            for row in self.patients[
                str(patient_id)
            ]["history"][method]
        ]

    def save_patient(self, patient_id, output_path):

        patient_id = str(patient_id)

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(
            {
                "patient_id": patient_id,
                "config": self.config,
                "algorithm_version": "STMF_V5.1",
                "state": self.patients[patient_id],
            },
            output_path,
            compress=3,
        )

        return str(output_path)

    def load_patient(self, input_path):

        # Only load trusted, locally generated files.
        saved = joblib.load(input_path)

        if saved["config"] != self.config:
            raise ValueError(
                "Saved patient configuration mismatch"
            )

        if saved["algorithm_version"] != "STMF_V5.1":
            raise ValueError(
                "Saved patient algorithm version mismatch"
            )

        patient_id = saved["patient_id"]

        if patient_id in self.patients:
            raise ValueError(
                f"{patient_id} already loaded"
            )

        self.patients[patient_id] = saved["state"]

        return patient_id

    def reset_patient(self, patient_id):

        self.patients.pop(
            str(patient_id),
            None,
        )
