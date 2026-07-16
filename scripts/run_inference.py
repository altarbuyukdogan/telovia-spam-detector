#!/usr/bin/env python3
"""
Local inference demo.

Demonstrates the full pipeline: raw text -> hybrid spam score -> label.

Usage:
    # Single text via CLI arg
    python scripts/run_inference.py --text "Tebrikler! iPhone kazandınız. bit.ly/abc123"

    # Interactive mode
    python scripts/run_inference.py --interactive

    # From ONNX model (default)
    python scripts/run_inference.py --mode onnx --text "Hello, are you free tomorrow?"

    # From the Hugging Face model directory
    python scripts/run_inference.py --mode savedmodel --text "Send money now!"
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.inference.pipeline import SpamPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Telovia spam inference demo")
    parser.add_argument("--text", type=str, default=None,
                        help="Text to classify")
    parser.add_argument("--language", type=str, default=None,
                        help="Language hint: tr, en, mixed (optional)")
    parser.add_argument("--mode", type=str, default="onnx",
                        choices=["onnx", "savedmodel"],
                        help="Inference backend (default: onnx)")
    parser.add_argument("--quantization", type=str, default="dynamic_range",
                        choices=["none", "dynamic_range", "float16", "full_int8"],
                        help="Which exported ONNX model to use (default: dynamic_range)")
    parser.add_argument("--interactive", action="store_true",
                        help="Run in interactive REPL mode")
    return parser.parse_args()


def build_pipeline(cfg: Config, mode: str, quantization: str) -> SpamPipeline:
    if mode == "onnx":
        logger.info("Loading ONNX pipeline (quantization=%s)...", quantization)
        return SpamPipeline.from_onnx(cfg, quantization=quantization)
    else:
        logger.info("Loading Hugging Face model pipeline...")
        return SpamPipeline.from_saved_model(cfg)


def print_result(result: dict) -> None:
    """Pretty-print the inference result."""
    label = result["label"].upper()
    score = result["hybrid_score"]
    model_s = result["model_score"]
    rule_s = result["rule_score"]
    rules = result["matched_rules"]

    # Colour codes for terminal output
    colours = {"SAFE": "\033[92m", "SUSPICIOUS": "\033[93m", "SPAM": "\033[91m"}
    reset = "\033[0m"
    colour = colours.get(label, "")

    print(f"\n{'='*60}")
    print(f"  Label:        {colour}{label}{reset}")
    print(f"  Confidence:   {score:.2%}")
    print(f"  +- ML score:  {model_s:.4f}")
    print(f"  +- Rule score:{rule_s:.4f}")
    if rules:
        print(f"  Rules hit:    {', '.join(rules)}")
    else:
        print(f"  Rules hit:    (none)")
    print(f"{'='*60}\n")


def run_batch_examples(pipeline: SpamPipeline) -> None:
    """Run a set of hardcoded examples to demonstrate the pipeline."""
    examples = [
        # (text, language, expected_label)
        ("Merhaba, yarın toplantı saat 14:00'de.", "tr", "safe"),
        ("Tebrikler! iPhone 15 kazandınız! Hediyenizi almak için hemen tıklayın: bit.ly/xyz123", "tr", "spam"),
        ("Hi, are you available for a call this afternoon?", "en", "safe"),
        ("URGENT: Your account has been compromised. Verify now: http://secure-bank-login.tk/verify", "en", "spam"),
        ("Merhaba, western union ile 5000 TL göndermenizi istiyoruz. TC kimliğinizi paylaşın.", "tr", "spam"),
        ("The heating isn't working again, need to call the landlord.", "en", "safe"),
        ("Büyük fırsat kaçırma! Ücretsiz tatil kazanmak için şimdi kaydol!", "tr", "spam"),
        ("Can you send me the report by end of day?", "en", "safe"),
        ("4free iPhone!!!! Click HERE NOW!!!! limited time OFFER!!!!", "en", "spam"),
        ("Merhaba, bu mesajın amacı nedir?", "tr", "safe"),
    ]

    print("\n" + "=" * 60)
    print(" BATCH INFERENCE DEMO")
    print("=" * 60)
    for text, lang, expected in examples:
        result = pipeline.predict(text, language=lang)
        status = "OK" if result["label"] == expected else "!!"
        print(f"\n[{status}] Expected: {expected.upper():12s} | Got: {result['label'].upper():12s} | "
              f"Score: {result['hybrid_score']:.3f}")
        print(f"    Text: {text[:70]}{'...' if len(text) > 70 else ''}")
        if result["matched_rules"]:
            print(f"    Rules: {', '.join(result['matched_rules'])}")


def main():
    args = parse_args()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = Config()
    cfg.resolve_paths(base_dir=project_root)

    # Build pipeline
    pipeline = build_pipeline(cfg, args.mode, args.quantization)

    if args.text:
        # Single prediction from CLI
        result = pipeline.predict(args.text, language=args.language)
        print_result(result)
        print(json.dumps(result, indent=2, ensure_ascii=False))

    elif args.interactive:
        # REPL mode
        print("\nTelovia Spam Detector - Interactive Mode")
        print("Type 'quit' or Ctrl+C to exit.\n")
        while True:
            try:
                text = input("Enter text: ").strip()
                if text.lower() in ("quit", "exit", "q"):
                    break
                if not text:
                    continue
                lang = input("Language (tr/en/mixed, or press Enter to skip): ").strip() or None
                result = pipeline.predict(text, language=lang)
                print_result(result)
            except KeyboardInterrupt:
                print("\nExiting.")
                break

    else:
        # Default: run demo examples
        run_batch_examples(pipeline)


if __name__ == "__main__":
    main()
