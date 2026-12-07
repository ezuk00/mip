from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image

from tissue_inference import (
    TissueInference,
    colorize_mask,
    overlay_mask
)


def read_rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def read_mask(path):
    with Image.open(path) as im:
        return np.array(im)


def save_result(rgb, result, out):

    out.mkdir(parents=True, exist_ok=True)

    mask = result["mask"]

    Image.fromarray(mask).save(
        out / "tissue_mask.png"
    )

    Image.fromarray(
        colorize_mask(mask)
    ).save(
        out / "tissue_color.png"
    )

    Image.fromarray(
        overlay_mask(rgb, mask)
    ).save(
        out / "tissue_overlay.png"
    )

    summary = {
        key: value
        for key, value in result.items()
        if key != "mask"
    }

    (out / "result.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        )
    )

    print(json.dumps(summary, indent=2))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--device", default=None)

    parser.add_argument(
        "--mode",
        required=True,
        choices=["global", "initialize", "predict"]
    )

    parser.add_argument(
        "--patient",
        default="Patient_1"
    )

    parser.add_argument(
        "--visit",
        type=int,
        default=2
    )

    parser.add_argument("--image", required=True)
    parser.add_argument("--wound", required=True)
    parser.add_argument("--tissue")

    parser.add_argument(
        "--state",
        default="patient_memory.json"
    )

    parser.add_argument(
        "--output",
        default="example_output"
    )

    args = parser.parse_args()

    engine = TissueInference(
        device=args.device,
        seed=42
    )

    rgb = read_rgb(args.image)
    wound = read_mask(args.wound)

    state_path = Path(args.state)
    out = Path(args.output)

    if args.mode == "global":

        result = engine.predict_global(rgb, wound)

        save_result(
            rgb,
            result,
            out / "Global_MTS"
        )

        return

    if state_path.exists():
        engine.load_state(state_path)

    if args.mode == "initialize":

        if args.tissue is None:
            raise ValueError("--tissue is required")

        tissue = read_mask(args.tissue)

        info = engine.initialize_patient(
            patient_id=args.patient,
            rgb=rgb,
            wound_mask=wound,
            tissue_mask=tissue
        )

        engine.save_state(state_path)

        print(info)

        return

    if args.mode == "predict":

        result = engine.predict(
            patient_id=args.patient,
            visit=args.visit,
            rgb=rgb,
            wound_mask=wound
        )

        for method, values in result["methods"].items():

            save_result(
                rgb,
                values,
                out / method
            )

        engine.save_state(state_path)

        print("Memory saved:", state_path)


if __name__ == "__main__":
    main()
