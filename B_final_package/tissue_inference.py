from pathlib import Path
import copy
import json
import threading

import numpy as np
import torch

PACKAGE = Path(__file__).resolve().parent

CLASSES = {
    1: "Epithelial",
    2: "Slough",
    3: "Granulation",
    4: "Necrotic",
    5: "Other"
}

COLORS = np.array([
    [0, 0, 0],
    [138, 196, 154],
    [231, 203, 100],
    [211, 107, 122],
    [121, 84, 71],
    [146, 152, 162]
], dtype=np.uint8)

METHODS = [
    "Global_MTS",
    "First_Fixed",
    "First_Adaptive",
    "Latest_Memory",
    "STMF_Selective"
]


def validate_input(rgb, wound):

    rgb = np.asarray(rgb)
    wound = np.asarray(wound)

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB image must have shape H,W,3")

    if rgb.dtype != np.uint8:
        raise ValueError("RGB image must be uint8")

    if wound.shape != rgb.shape[:2]:
        raise ValueError("Image and wound mask size mismatch")

    if not np.isin(wound, [0, 1, 255]).all():
        raise ValueError("Wound mask must be binary")

    wound = wound > 0

    if not wound.any():
        raise ValueError("Empty wound mask")

    return rgb, wound


def calculate_ratios(mask):

    mask = np.asarray(mask)

    valid = np.isin(mask, np.arange(1, 6))

    total = int(valid.sum())

    if total == 0:
        raise ValueError("No labeled tissue pixels")

    return {
        name: float(100 * (mask == cid).sum() / total)
        for cid, name in CLASSES.items()
    }


def calculate_changes(previous_ratios, current_ratios):

    return {
        name: float(
            current_ratios[name] - previous_ratios[name]
        )
        for name in CLASSES.values()
    }


def colorize_mask(mask):

    mask = np.asarray(mask)

    if not np.isin(mask, np.arange(6)).all():
        raise ValueError("Invalid prediction labels")

    return COLORS[mask.astype(np.int64)]


def overlay_mask(rgb, mask, alpha=0.45):

    if not 0 <= alpha <= 1:
        raise ValueError("Invalid alpha")

    output = rgb.copy()
    valid = mask > 0

    colored = colorize_mask(mask)

    output[valid] = (
        (1 - alpha) * rgb[valid]
        + alpha * colored[valid]
    ).astype(np.uint8)

    return output


def encode(value):

    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": value.tolist(),
            "dtype": str(value.dtype)
        }

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(k): encode(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]

    return value


def decode(value):

    if isinstance(value, dict):

        if "__ndarray__" in value:
            return np.asarray(
                value["__ndarray__"],
                dtype=value["dtype"]
            )

        return {
            k: decode(v)
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [decode(v) for v in value]

    return value


class TissueInference:

    def __init__(self, device=None, seed=42):

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)
        self.lock = threading.RLock()
        self.history = {}

        core_path = PACKAGE / "_core.py"

        self.g = {
            "__file__": str(core_path),
            "__name__": "_tissue_core",
            "DEVICE": self.device,
            "rng": np.random.default_rng(seed),
            "memory": {},
            "memory_log": [],
            "selection_log": [],
            "update_log": []
        }

        exec(
            compile(
                core_path.read_text(),
                str(core_path),
                "exec"
            ),
            self.g
        )

        assert self.g["NUM_CLASSES"] == 5
        assert self.g["SIZE"] == 512

        assert self.g["UPDATE_CONF"] == 0.90
        assert self.g["QUERY_CONF"] == 0.65
        assert self.g["MIN_PIXELS"] == 100
        assert self.g["MAX_ALPHA"] == 0.7
        assert self.g["FIXED_ALPHA"] == 0.5

        self.original_model = self._load(
            "models/multiclass_unet/best_unet.pt"
        )

        self.focal_model = self._load(
            "models/roi_focal/best_roi_focal.pt",
            roi=True
        )

        self.patch_model = self._load(
            "models/patch_unet/best_patch_unet.pt",
            roi=True,
            patch=True
        )

        self.g[
            self.g["ORIGINAL_MODEL_VARIABLE"]
        ] = self.original_model

        self.g[
            self.g["ROI_MODEL_VARIABLE"]
        ] = self.focal_model

        print("B tissue inference ready:", self.device)


    def _load(self, name, roi=False, patch=False):

        checkpoint = torch.load(
            PACKAGE / name,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["num_classes"] == 5
        assert checkpoint["input_size"] == 512

        if roi:

            assert checkpoint["roi_crop"]

            assert np.isclose(
                checkpoint["roi_margin"],
                self.g["ROI_MARGIN"]
            )

        if patch:

            assert checkpoint["patch_training"]

            for key, constant in [
                ("patch_max", "PATCH_MAX"),
                ("patch_fraction", "PATCH_FRACTION"),
                ("patch_stride", "PATCH_STRIDE")
            ]:

                assert np.isclose(
                    checkpoint[key],
                    self.g[constant]
                )

        model = self.g["ResNetUNet"](
            pretrained=False
        ).to(self.device)

        model.load_state_dict(
            checkpoint["model_state"],
            strict=True
        )

        model.eval()

        return model


    def _features(self, rgb, wound):

        lab = self.g["make_lab"](rgb)

        return self.g["standardize"](
            lab[wound]
        )


    @torch.inference_mode()
    def _probabilities(self, rgb, wound):

        original = self.g[
            "get_original_prob"
        ](rgb, wound)

        focal = self.g[
            "get_roi_prob"
        ](rgb, wound)

        patch = self.g[
            "predict_patch_scores"
        ](
            self.patch_model,
            rgb,
            wound
        )

        combined = (
            0.25 * original
            + 0.25 * focal
            + 0.50 * patch
        )

        expected = (
            int(wound.sum()),
            5
        )

        for p in [
            original,
            focal,
            patch,
            combined
        ]:

            assert p.shape == expected
            assert np.isfinite(p).all()

            assert np.allclose(
                p.sum(axis=1),
                1,
                atol=1e-4
            )

        return original, focal, patch, combined


    def _mask(self, scores, wound):

        mask = np.zeros(
            wound.shape,
            dtype=np.uint8
        )

        mask[wound] = (
            scores.argmax(axis=1) + 1
        )

        assert np.array_equal(mask > 0, wound)

        return mask


    def initialize_patient(
        self,
        patient_id,
        rgb,
        wound_mask,
        tissue_mask
    ):

        with self.lock:

            pid = str(patient_id)

            if pid in self.history:
                raise ValueError(
                    "Patient already initialized"
                )

            rgb, wound = validate_input(
                rgb,
                wound_mask
            )

            tissue = np.asarray(tissue_mask)

            if tissue.shape != wound.shape:
                raise ValueError(
                    "Tissue mask size mismatch"
                )

            if not np.isin(
                tissue,
                [0, 1, 2, 3, 4, 5, 255]
            ).all():
                raise ValueError(
                    "Invalid tissue labels"
                )

            first_mask = np.where(
                wound,
                tissue,
                0
            )

            ratios = calculate_ratios(
                first_mask
            )

            z = self._features(
                rgb,
                wound
            )

            labels = tissue[wound]

            bank = {
                cid: []
                for cid in CLASSES
            }

            for cid in CLASSES:

                eligible = labels == cid
                count = int(eligible.sum())

                if count < self.g["MIN_PIXELS"]:
                    continue

                center = self.g["sample_center"](
                    z[eligible]
                )

                item = self.g["new_memory"](
                    pid,
                    1,
                    cid,
                    center,
                    count,
                    1.0,
                    "GT"
                )

                bank[cid].append(item)

            self.g["memory"][pid] = bank

            self.history[pid] = {
                "last_visit": 1,
                "visits": {
                    "1": {
                        method: ratios.copy()
                        for method in METHODS
                    }
                }
            }

            return {
                "patient_id": pid,
                "visit": 1,
                "ratios": ratios,
                "initialized_classes": [
                    CLASSES[cid]
                    for cid, items in bank.items()
                    if items
                ]
            }


    def predict_global(self, rgb, wound_mask):

        with self.lock:

            rgb, wound = validate_input(
                rgb,
                wound_mask
            )

            _, _, _, combined = self._probabilities(
                rgb,
                wound
            )

            mask = self._mask(
                combined,
                wound
            )

            return {
                "mask": mask,
                "ratios": calculate_ratios(mask)
            }


    def predict(
        self,
        patient_id,
        visit,
        rgb,
        wound_mask
    ):

        with self.lock:

            pid = str(patient_id)
            visit = int(visit)

            if pid not in self.history:
                raise ValueError(
                    "Initialize first visit first"
                )

            history = self.history[pid]

            if visit <= history["last_visit"]:
                raise ValueError(
                    "Visits must be processed in chronological order"
                )

            rgb, wound = validate_input(
                rgb,
                wound_mask
            )

            z = self._features(
                rgb,
                wound
            )

            original, focal, patch, combined = (
                self._probabilities(rgb, wound)
            )

            self.g["memory_log"].clear()
            self.g["selection_log"].clear()
            self.g["update_log"].clear()

            result = {}

            result["Global_MTS"] = {
                "mask": self._mask(
                    combined,
                    wound
                )
            }

            for method in METHODS[1:]:

                centers, alpha = self.g[
                    "select_prototypes"
                ](
                    pid,
                    visit,
                    z,
                    combined,
                    method
                )

                prototype = self.g[
                    "prototype_prob"
                ](
                    z,
                    centers
                )

                scores = self.g["fuse"](
                    combined,
                    prototype,
                    alpha
                )

                result[method] = {
                    "mask": self._mask(
                        scores,
                        wound
                    ),
                    "alpha": {
                        name: float(alpha[cid - 1])
                        for cid, name in CLASSES.items()
                    }
                }

                del prototype
                del scores

            previous_visit = str(
                history["last_visit"]
            )

            first = history["visits"]["1"]

            previous = history["visits"][
                previous_visit
            ]

            current_ratios = {}

            for method, values in result.items():

                ratios = calculate_ratios(
                    values["mask"]
                )

                values["ratios"] = ratios

                values["change_from_previous_pp"] = (
                    calculate_changes(
                        previous[method],
                        ratios
                    )
                )

                values["change_from_first_pp"] = (
                    calculate_changes(
                        first[method],
                        ratios
                    )
                )

                current_ratios[method] = ratios.copy()

            bank_before = copy.deepcopy(
                self.g["memory"][pid]
            )

            rng_before = copy.deepcopy(
                self.g["rng"].bit_generator.state
            )

            try:

                self.g["update_memory"](
                    pid,
                    visit,
                    z,
                    original,
                    focal,
                    combined,
                    patch
                )

            except Exception:

                self.g["memory"][pid] = bank_before

                self.g["rng"].bit_generator.state = (
                    rng_before
                )

                raise

            history["visits"][
                str(visit)
            ] = current_ratios

            history["last_visit"] = visit

            return {
                "patient_id": pid,
                "visit": visit,
                "previous_visit": int(previous_visit),
                "methods": result,

                "memory_updates": copy.deepcopy(
                    self.g["update_log"]
                ),

                "memory_selection": copy.deepcopy(
                    self.g["selection_log"]
                )
            }


    def save_state(self, path):

        with self.lock:

            path = Path(path)

            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            payload = {
                "version": "B-MTS-STMF-1.0",
                "memory": self.g["memory"],
                "history": self.history,

                "rng_state":
                    self.g["rng"].bit_generator.state
            }

            temp = path.with_suffix(
                path.suffix + ".tmp"
            )

            temp.write_text(
                json.dumps(
                    encode(payload),
                    ensure_ascii=False,
                    allow_nan=False,
                    indent=2
                )
            )

            temp.replace(path)


    def load_state(self, path):

        with self.lock:

            payload = decode(
                json.loads(
                    Path(path).read_text()
                )
            )

            assert payload["version"] == (
                "B-MTS-STMF-1.0"
            )

            memory = {
                pid: {
                    int(cid): items
                    for cid, items in bank.items()
                }
                for pid, bank in payload["memory"].items()
            }

            assert set(memory) == set(payload["history"])

            self.g["memory"] = memory

            self.history = payload["history"]

            self.g["rng"].bit_generator.state = (
                payload["rng_state"]
            )


    def get_history(self, patient_id):

        with self.lock:

            return copy.deepcopy(
                self.history[str(patient_id)]
            )
