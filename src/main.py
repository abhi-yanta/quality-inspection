#!/usr/bin/env python3
"""Edge-AI Quality Inspection — main entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import uvicorn

from src.api.server import create_app
from src.config import load_config
from src.inspection.pipeline import InspectionPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("quality-inspection")


def cmd_serve(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    app = create_app(config)
    logger.info(
        "Starting server at http://%s:%d", config.server.host, config.server.port
    )
    uvicorn.run(app, host=config.server.host, port=config.server.port, log_level="info")


def cmd_inspect(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    pipeline = InspectionPipeline(config)
    result = pipeline.inspect_file(args.image)
    status = "PASS" if result["passed"] else "REJECT"
    print(f"\n{status} — Quality Score: {result['quality_score']:.2%}")
    print(f"Defects: {result['defect_count']} | Latency: {result['processing_ms']:.1f} ms")
    if result["defects"]:
        for d in result["defects"]:
            print(f"  - {d['label']}: {d['confidence']:.0%} ({d['source']})")
    if result.get("image_path"):
        print(f"Saved: {result['image_path']}")


def cmd_camera_scan(args: argparse.Namespace) -> None:
    from scripts.camera_setup import cmd_scan

    cmd_scan(max_index=args.max, backend=args.backend)


def cmd_camera_test(args: argparse.Namespace) -> None:
    from scripts.camera_setup import cmd_test

    cmd_test(args.config, save=not args.no_save)


def cmd_camera_preview(args: argparse.Namespace) -> None:
    from scripts.camera_setup import cmd_preview

    cmd_preview(args.config, seconds=args.seconds)


def cmd_demo(args: argparse.Namespace) -> None:
    """Generate synthetic sample images and run inspection."""
    from scripts.generate_samples import generate_samples

    config = load_config(args.config)
    sample_dir = config.resolve_path("data/samples")
    generate_samples(sample_dir, count=args.count)

    pipeline = InspectionPipeline(config)
    images = sorted(sample_dir.glob("*.jpg"))
    print(f"\nRunning demo on {len(images)} sample images...\n")

    for img_path in images:
        result = pipeline.inspect_file(img_path)
        status = "PASS" if result["passed"] else "REJECT"
        print(f"  {img_path.name}: {status} (score={result['quality_score']:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Edge-AI Quality Inspection for MSME Manufacturing"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start web dashboard and API")
    serve_p.set_defaults(func=cmd_serve)

    inspect_p = sub.add_parser("inspect", help="Inspect a single image (CLI)")
    inspect_p.add_argument("image", type=str, help="Path to image file")
    inspect_p.set_defaults(func=cmd_inspect)

    demo_p = sub.add_parser("demo", help="Generate samples and run demo inspection")
    demo_p.add_argument("--count", type=int, default=6, help="Number of sample images")
    demo_p.set_defaults(func=cmd_demo)

    scan_p = sub.add_parser("camera-scan", help="Find available USB/web cameras")
    scan_p.add_argument("--max", type=int, default=5, help="Highest index to probe")
    scan_p.add_argument("--backend", default="auto", choices=["auto", "dshow", "msmf", "v4l2"])
    scan_p.set_defaults(func=cmd_camera_scan)

    cam_test_p = sub.add_parser("camera-test", help="Capture one test frame from configured camera")
    cam_test_p.add_argument("--no-save", action="store_true")
    cam_test_p.set_defaults(func=cmd_camera_test)

    cam_prev_p = sub.add_parser("camera-preview", help="Live camera preview window")
    cam_prev_p.add_argument("--seconds", type=int, default=10)
    cam_prev_p.set_defaults(func=cmd_camera_preview)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
