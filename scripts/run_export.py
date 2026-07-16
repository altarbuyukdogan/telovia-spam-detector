#!/usr/bin/env python3
"""
Export entry point.

Exports the trained model to ONNX (primary) and optionally TFLite (secondary).

Usage:
    python scripts/run_export.py                          # dynamic INT8 ONNX
    python scripts/run_export.py --quantization none      # float32 ONNX
    python scripts/run_export.py --tflite                 # also convert to TFLite
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.export import export_onnx, export_tflite_via_onnx, export_tokenizer_artifacts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Export Telovia classifier to ONNX / TFLite")
    parser.add_argument(
        "--quantization",
        type=str,
        default="dynamic_range",
        choices=["none", "dynamic_range"],
        help="ONNX quantization (default: dynamic_range)",
    )
    parser.add_argument(
        "--tflite",
        action="store_true",
        help="Also convert to TFLite via ONNX to TF (requires: pip install onnx-tf)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = Config()
    cfg.resolve_paths(base_dir=project_root)

    os.makedirs(cfg.paths.export_dir, exist_ok=True)

    logger.info("=== Telovia Spam Classifier - Export ===")
    logger.info("Quantization: %s", args.quantization)

    # ── Step 1: ONNX export ───────────────────────────────────────────────────
    onnx_path = export_onnx(cfg, quantization=args.quantization)
    logger.info("ONNX export complete: %s", onnx_path)

    # Step 2: TFLite (optional)
    tflite_path = None
    if args.tflite:
        logger.info("Converting ONNX to TFLite...")
        float32_onnx = os.path.join(cfg.paths.export_dir, "spam_classifier_float32.onnx")
        tflite_path = export_tflite_via_onnx(cfg, float32_onnx)
        if tflite_path:
            logger.info("TFLite export complete: %s", tflite_path)
        else:
            logger.warning("TFLite conversion failed. Install onnx-tf and retry with --tflite.")

    # ── Summary ───────────────────────────────────────────────────────────────
    export_tokenizer_artifacts(cfg)

    logger.info("\n=== Export Summary ===")
    logger.info("ONNX model:  %s", onnx_path)
    if tflite_path:
        logger.info("TFLite model: %s", tflite_path)
    logger.info("Tokenizer:   %s", cfg.paths.tokenizer_save_dir)


if __name__ == "__main__":
    main()
