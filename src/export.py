"""
Export trained model for mobile deployment.

Two output formats are produced:

  1. ONNX  (primary, recommended)
     PyTorch -> ONNX via torch.onnx.export with fixed seq_len.
     Use ONNX Runtime Mobile on Android / iOS - better transformer
     support than TFLite and officially supported by Hugging Face.

  2. TFLite  (secondary, via ONNX -> TF -> TFLite)
     Converts the ONNX model through onnx-tf -> TF SavedModel -> TFLite.
     Install onnx-tf if you need this path:  pip install onnx-tf

Quantization options for ONNX (via onnxruntime tools):
  - none          : float32, largest file, best accuracy
  - dynamic_range : per-channel weight quantization INT8, no calibration data
  - static_int8   : full INT8 weights + activations, needs calibration dataset

Mobile integration notes:
  - Android: use ONNX Runtime for Android (com.microsoft.onnxruntime:onnxruntime-android)
  - iOS: use ONNX Runtime for iOS (onnxruntime-objc via CocoaPods)
  - The tokenizer (vocab.txt) must be bundled separately - tokenization
    happens in native code or via a companion ONNX tokenizer model.
"""

import logging
import os
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.config import Config

logger = logging.getLogger(__name__)


# ── ONNX export ───────────────────────────────────────────────────────────────

def export_onnx(cfg: Config, quantization: str = "dynamic_range") -> str:
    """
    Export the trained PyTorch model to ONNX format.

    Args:
        cfg: Config
        quantization: "none" | "dynamic_range" | "static_int8"

    Returns:
        Path to the written .onnx file.
    """
    model_dir = cfg.paths.model_save_dir
    output_dir = cfg.paths.export_dir
    os.makedirs(output_dir, exist_ok=True)

    max_len = cfg.model.max_seq_len
    device = "cpu"   # export always on CPU for portability

    float32_path = os.path.join(output_dir, "spam_classifier_float32.onnx")

    # Optimum handles transformer-specific tracing quirks correctly.
    logger.info("Exporting model to ONNX via Hugging Face Optimum...")
    from optimum.exporters.onnx import main_export

    onnx_export_dir = os.path.join(output_dir, "onnx_float32")
    main_export(
        model_name_or_path=model_dir,
        output=onnx_export_dir,
        task="text-classification",
        opset=17,
        device="cpu",
        no_post_process=False,
    )
    # Optimum writes model.onnx inside the output directory
    src_path = os.path.join(onnx_export_dir, "model.onnx")
    import shutil
    shutil.copy(src_path, float32_path)
    logger.info("Copied model.onnx -> %s", float32_path)

    size_mb = os.path.getsize(float32_path) / (1024 * 1024)
    logger.info("Float32 ONNX saved: %s (%.1f MB)", float32_path, size_mb)

    # ── Verify ONNX graph ─────────────────────────────────────────────────────
    dummy_ids  = np.zeros((1, max_len), dtype=np.int64)
    dummy_mask = np.ones((1, max_len),  dtype=np.int64)
    _verify_onnx(float32_path, dummy_ids, dummy_mask)

    # ── Quantization ──────────────────────────────────────────────────────────
    output_path = float32_path
    if quantization == "none":
        logger.info("Quantization: NONE - using float32 model.")

    elif quantization == "dynamic_range":
        output_path = _quantize_dynamic(float32_path, output_dir)

    elif quantization == "static_int8":
        logger.warning(
            "static_int8 for ONNX requires a calibration dataset. "
            "Use run_export.py --quantization static_int8 --calibration_data <path>."
        )
        output_path = _quantize_dynamic(float32_path, output_dir)

    return output_path


def _quantize_dynamic(float32_path: str, output_dir: str) -> str:
    """
    Apply dynamic range quantization to the ONNX model.

    Weights are stored as INT8; activations remain float32 at runtime.
    ~4x file size reduction, <1% accuracy loss, no calibration data needed.
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        logger.error("onnxruntime not installed. Run: pip install onnxruntime")
        return float32_path

    output_path = os.path.join(output_dir, "spam_classifier_dynamic_int8.onnx")
    logger.info("Applying dynamic range quantization...")

    quantize_dynamic(
        model_input=float32_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
    )

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    logger.info("INT8 dynamic ONNX saved: %s (%.1f MB)", output_path, size_mb)
    return output_path


def _verify_onnx(onnx_path: str, dummy_ids: np.ndarray, dummy_mask: np.ndarray) -> None:
    """Verify the ONNX graph is valid and runs a forward pass correctly."""
    import onnx
    import onnxruntime as ort

    # Graph check
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)

    # Runtime check
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    outputs = sess.run(None, {
        "input_ids":      dummy_ids.astype(np.int64),
        "attention_mask": dummy_mask.astype(np.int64),
    })
    logits = outputs[0]   # shape: [1, 2]
    probs  = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    spam_prob = float(probs[0, 1])

    logger.info("ONNX verification passed. Dummy spam_prob=%.4f (untrained classifier output)", spam_prob)


# TFLite path (via ONNX -> TF).

def export_tflite_via_onnx(cfg: Config, onnx_path: str) -> Optional[str]:
    """
    Convert ONNX model to TFLite.

    Requires: pip install onnx-tf tensorflow==2.13.0
    onnx-tf converts ONNX -> TF SavedModel -> TFLite.

    This is a best-effort conversion. Some ONNX ops (especially attention
    patterns in transformers) may not map cleanly to TFLite ops.
    If this fails, use ONNX Runtime Mobile instead.

    Returns path to .tflite file, or None if conversion failed.
    """
    try:
        import onnx
        import onnx_tf
    except ImportError:
        logger.error(
            "onnx-tf not installed. Run: pip install onnx-tf\n"
            "Alternatively, use the ONNX model directly with ONNX Runtime Mobile."
        )
        return None

    import tensorflow as tf

    output_dir = cfg.paths.export_dir
    tf_saved_model_path = os.path.join(output_dir, "tf_from_onnx")
    tflite_path = os.path.join(output_dir, "spam_classifier_dynamic_range.tflite")

    logger.info("Step 1/2: ONNX -> TF SavedModel...")
    onnx_model = onnx.load(onnx_path)
    tf_rep = onnx_tf.backend.prepare(onnx_model)
    tf_rep.export_graph(tf_saved_model_path)
    logger.info("TF SavedModel written to %s", tf_saved_model_path)

    logger.info("Step 2/2: TF SavedModel -> TFLite...")
    converter = tf.lite.TFLiteConverter.from_saved_model(tf_saved_model_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    size_mb = os.path.getsize(tflite_path) / (1024 * 1024)
    logger.info("TFLite model saved: %s (%.1f MB)", tflite_path, size_mb)
    return tflite_path


# ── Tokenizer artifact summary ────────────────────────────────────────────────

def export_tokenizer_artifacts(cfg: Config) -> None:
    """
    Summarise the tokenizer files that must be bundled with the model
    in the mobile app.
    """
    artifacts = [
        ("vocab.txt",               "WordPiece vocabulary - needed for tokenization"),
        ("tokenizer_config.json",   "lowercase/cased settings"),
        ("special_tokens_map.json", "[CLS], [SEP], [PAD] token IDs"),
    ]
    tok_dir   = cfg.paths.tokenizer_save_dir
    export_dir = cfg.paths.export_dir

    logger.info("\n" + "=" * 60)
    logger.info("MOBILE DEPLOYMENT CHECKLIST")
    logger.info("=" * 60)
    logger.info("Bundle these files in your mobile app:")
    logger.info("")
    logger.info("  Model (pick one):")
    logger.info("    %s/spam_classifier_dynamic_int8.onnx  [recommended]", export_dir)
    logger.info("    %s/spam_classifier_float32.onnx       [larger, higher accuracy]", export_dir)
    logger.info("")
    logger.info("  Tokenizer artifacts:")
    for fname, desc in artifacts:
        path = os.path.join(tok_dir, fname)
        status = "OK" if os.path.exists(path) else "MISSING"
        logger.info("    [%s] %s/%s  - %s", status, tok_dir, fname, desc)
    logger.info("")
    logger.info("  Rules config:")
    logger.info("    src/rules/rules_config.json  - rule-based scorer patterns")
    logger.info("")
    logger.info("Android integration:")
    logger.info("  implementation 'com.microsoft.onnxruntime:onnxruntime-android:latest.release'")
    logger.info("  Use OrtSession with input_ids + attention_mask (int64, shape [1, %d])", cfg.model.max_seq_len)
    logger.info("")
    logger.info("iOS integration:")
    logger.info("  pod 'onnxruntime-objc'  or  use onnxruntime Swift package")
    logger.info("=" * 60)
