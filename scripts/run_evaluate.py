#!/usr/bin/env python3
"""
Evaluation entry point.

Loads the trained Hugging Face model, runs the full evaluation suite on the test set,
and writes results to the results/ directory.

Usage:
    python scripts/run_evaluate.py
    python scripts/run_evaluate.py --threshold 0.40 --output_dir results/eval_run1
    python scripts/run_evaluate.py --with_hybrid   # include rule-based comparison
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.config import Config
from src.dataset import load_dataframe, split_dataframe
from src.rules.rule_scorer import RuleScorer
from src.inference.pipeline import HybridScorer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Telovia spam classifier")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Fixed decision threshold (if None, auto-optimise)")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory to write evaluation artifacts")
    parser.add_argument("--with_hybrid", action="store_true",
                        help="Also evaluate hybrid model and compare")
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = Config()
    cfg.resolve_paths(base_dir=project_root)

    output_dir = os.path.join(project_root, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Load tokenizer and data
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.paths.tokenizer_save_dir)

    logger.info("Preparing test dataset...")
    df = load_dataframe(cfg)
    _, _, test_df = split_dataframe(df, cfg)
    test_df = test_df.reset_index(drop=True)

    # Load PyTorch model for evaluation
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading PyTorch model from %s (device=%s)...", cfg.paths.model_save_dir, device)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.paths.model_save_dir)
    model = model.to(device)
    model.eval()

    # Run inference
    import datasets as hf_datasets

    def tokenize_fn(batch):
        return tokenizer(
            batch[cfg.data.text_col],
            max_length=cfg.model.max_seq_len,
            padding="max_length",
            truncation=True,
        )

    test_hf = hf_datasets.Dataset.from_dict({
        cfg.data.text_col: test_df[cfg.data.text_col].tolist(),
        "label": test_df[cfg.data.label_col].tolist(),
    }).map(tokenize_fn, batched=True)
    test_hf.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    logger.info("Running inference on %d test samples...", len(test_df))
    all_probs, all_labels = [], []
    batch_size = cfg.model.batch_size * 2
    with torch.no_grad():
        for i in range(0, len(test_hf), batch_size):
            batch = test_hf[i: i + batch_size]
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            all_probs.extend(probs[:, 1].tolist())
            all_labels.extend(batch["label"].numpy().tolist())

    y_true = np.array(all_labels)
    model_probs = np.array(all_probs)

    # Optional hybrid scorer
    hybrid_scorer_obj = None
    if args.with_hybrid:
        rule_scorer = RuleScorer(cfg.paths.rules_config_path)
        hybrid_scorer_cfg = HybridScorer(cfg)

        class _HybridScorerForEval:
            def score(self, text, model_p):
                rule_p, _ = rule_scorer.score(text)
                combined, _ = hybrid_scorer_cfg.combine(model_p, rule_p)
                return combined

        hybrid_scorer_obj = _HybridScorerForEval()
        logger.info("Hybrid scoring enabled (alpha=%.2f, beta=%.2f)",
                    cfg.hybrid.alpha, cfg.hybrid.beta)

    # Run full evaluation
    from src.evaluate import (
        threshold_analysis, compute_metrics, print_metrics,
        evaluate_slices, compare_model_vs_hybrid, plot_roc_curve
    )
    import pandas as pd

    # Threshold
    if args.threshold is not None:
        threshold = args.threshold
        logger.info("Using fixed threshold: %.2f", threshold)
    else:
        threshold = threshold_analysis(y_true, model_probs, output_dir)

    metrics = compute_metrics(y_true, model_probs, threshold=threshold)
    print_metrics(metrics, title="Model-Only Evaluation")

    plot_roc_curve(y_true, model_probs, label="DistilBERT", output_dir=output_dir)

    # Per-language (test_df was already reset_index'd above)
    if cfg.data.language_col and cfg.data.language_col in test_df.columns:
        lang_df = evaluate_slices(
            y_true, model_probs, test_df,
            slice_col=cfg.data.language_col,
            threshold=threshold,
        )
        lang_df.to_csv(os.path.join(output_dir, "eval_by_language.csv"), index=False)

    # Per-noise-type
    if cfg.data.noise_type_col and cfg.data.noise_type_col in test_df.columns:
        noise_df = evaluate_slices(
            y_true, model_probs, test_df,
            slice_col=cfg.data.noise_type_col,
            threshold=threshold,
        )
        noise_df.to_csv(os.path.join(output_dir, "eval_by_noise.csv"), index=False)

    # Hybrid comparison
    if hybrid_scorer_obj is not None:
        texts = test_df[cfg.data.text_col].tolist()
        hybrid_probs = np.array([
            hybrid_scorer_obj.score(t, p)
            for t, p in zip(texts, model_probs)
        ])
        # Hybrid scores have a different distribution (scaled by alpha=0.7),
        # so we find its own optimal threshold independently.
        logger.info("Finding optimal threshold for hybrid scores...")
        hybrid_threshold = threshold_analysis(
            y_true, hybrid_probs,
            output_dir=os.path.join(output_dir, "hybrid_threshold"),
        )
        compare_model_vs_hybrid(
            y_true, model_probs, hybrid_probs,
            model_threshold=threshold,
            hybrid_threshold=hybrid_threshold,
            output_dir=output_dir,
        )

    # Save metrics
    row = {k: v for k, v in metrics.items() if k != "confusion_matrix"}
    pd.DataFrame([row]).to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    logger.info("Evaluation complete. Results in %s", output_dir)


if __name__ == "__main__":
    main()
