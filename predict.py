"""CLI script for single-image or directory bronchoscopic inference with Grad-CAM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config
from src.data import IMAGE_EXTENSIONS
from src.inference import BronchoscopyPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on bronchoscopic image(s).")
    parser.add_argument("input", type=str, help="Path to an image file or directory of images.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained checkpoint (.pt).")
    parser.add_argument("--output-dir", type=str, default="predictions", help="Directory for Grad-CAM overlays and JSON.")
    parser.add_argument("--no-gradcam", action="store_true", help="Skip saving Grad-CAM overlay images.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()
    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(cfg["output"]["checkpoint_path"])

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input path not found: {in_path}")

    if in_path.is_dir():
        files = sorted(p for p in in_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        files = [in_path]

    if not files:
        raise ValueError(f"No supported image files found in {in_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = BronchoscopyPredictor(ckpt_path)
    results: list[dict[str, object]] = []
    try:
        for img_path in files:
            res = predictor.predict_file(img_path)
            overlay = res.pop("overlay_image")
            if not args.no_gradcam:
                overlay_path = out_dir / f"{img_path.stem}_gradcam.png"
                overlay.save(overlay_path)
                res["gradcam_overlay"] = str(overlay_path.resolve())
            results.append(res)
            print(
                f"{img_path.name}: {res['predicted_class']} ({res['confidence']:.1%}) | "
                + ", ".join(f"{k}={v:.3f}" for k, v in res["probabilities"].items())
            )
    finally:
        predictor.close()

    summary_path = out_dir / "predictions.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved predictions to {summary_path.resolve()}")


if __name__ == "__main__":
    main()
