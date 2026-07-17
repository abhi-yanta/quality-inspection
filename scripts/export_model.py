#!/usr/bin/env python3
"""
Export a trained YOLOv8 model to ONNX for edge deployment.

Prerequisites:
    pip install ultralytics

Usage:
    python scripts/export_model.py --weights path/to/best.pt
    python scripts/export_model.py --weights best.pt --imgsz 640
"""

from __future__ import annotations

import argparse
from pathlib import Path


def export_yolo_to_onnx(weights: Path, output: Path, imgsz: int) -> None:
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit(
            "ultralytics not installed. Run: pip install ultralytics"
        ) from e

    model = YOLO(str(weights))
    model.export(format="onnx", imgsz=imgsz, simplify=True)
    exported = weights.with_suffix(".onnx")
    if exported != output:
        exported.rename(output)
    print(f"Exported ONNX model to {output}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX")
    parser.add_argument("--weights", required=True, help="Path to .pt weights")
    parser.add_argument("--output", default=None, help="Output ONNX path")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    weights = Path(args.weights)
    output = Path(args.output) if args.output else root / "models" / "defect_detector.onnx"
    output.parent.mkdir(parents=True, exist_ok=True)
    export_yolo_to_onnx(weights, output, args.imgsz)


if __name__ == "__main__":
    main()
