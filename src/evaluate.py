"""
Evaluation: full metrics suite for the trained model.

Computes:
  - Accuracy, Precision, Recall, F1 (macro + per-class)
  - Confusion matrix
  - ROC-AUC
  - Threshold analysis (F1 curve over decision thresholds)
  - Per-language breakdown (TR / EN / mixed)
  - Per-noise-type breakdown (none / asr_like / typo / obfuscation)
  - Model-only vs hybrid score comparison
"""

import logging
import os
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from src.config import Config

logger = logging.getLogger(__name__)


# Core prediction helper

def get_predictions(
    model,
    dataset,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run the model over a tf.data.Dataset and return
    (true_labels, spam_probabilities).
    """
    import tensorflow as tf

    all_labels, all_probs = [], []

    for batch_inputs, batch_labels in dataset:
        logits = model(batch_inputs, training=False)
        probs = tf.nn.softmax(logits, axis=-1).numpy()
        all_probs.extend(probs[:, 1].tolist())   # P(spam)
        all_labels.extend(batch_labels.numpy().tolist())

    return np.array(all_labels), np.array(all_probs)


# Core metrics

def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    label_names: Tuple[str, str] = ("ham", "spam"),
) -> Dict:
    """
    Compute the full evaluation suite at a given decision threshold.

    Returns a dict with all scalar metrics.
    """
    y_pred = (y_prob >= threshold).astype(int)

    report = classification_report(
        y_true, y_pred,
        labels=[0, 1],
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )

    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")

    metrics = {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": auc,
        "precision_spam": report[label_names[1]]["precision"],
        "recall_spam": report[label_names[1]]["recall"],
        "f1_spam": report[label_names[1]]["f1-score"],
        "precision_ham": report[label_names[0]]["precision"],
        "recall_ham": report[label_names[0]]["recall"],
        "f1_ham": report[label_names[0]]["f1-score"],
        "f1_macro": report["macro avg"]["f1-score"],
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
    return metrics


def print_metrics(metrics: Dict, title: str = "Evaluation") -> None:
    logger.info("\n" + "=" * 60)
    logger.info(title)
    logger.info("=" * 60)
    logger.info("Threshold:       %.2f", metrics["threshold"])
    logger.info("Accuracy:        %.4f", metrics["accuracy"])
    logger.info("ROC-AUC:         %.4f", metrics["roc_auc"])
    logger.info("--- SPAM class ---")
    logger.info("  Precision:     %.4f", metrics["precision_spam"])
    logger.info("  Recall:        %.4f", metrics["recall_spam"])
    logger.info("  F1:            %.4f", metrics["f1_spam"])
    logger.info("--- HAM class ---")
    logger.info("  Precision:     %.4f", metrics["precision_ham"])
    logger.info("  Recall:        %.4f", metrics["recall_ham"])
    logger.info("  F1:            %.4f", metrics["f1_ham"])
    logger.info("Macro F1:        %.4f", metrics["f1_macro"])
    cm = metrics["confusion_matrix"]
    logger.info("\nConfusion Matrix (rows=true, cols=pred):")
    logger.info("         ham   spam")
    logger.info("  ham    %4d  %4d", cm[0, 0], cm[0, 1])
    logger.info("  spam   %4d  %4d", cm[1, 0], cm[1, 1])


# Threshold sweep

def threshold_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_dir: Optional[str] = None,
) -> float:
    """
    Sweep decision thresholds from 0.1 to 0.9 and find the one that
    maximises F1 for the spam class.

    Plots Precision/Recall/F1 vs threshold and saves to output_dir.
    Returns the optimal threshold.
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    precisions, recalls, f1s = [], [], []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        # Avoid division by zero in edge cases
        p = f1_score(y_true, y_pred, zero_division=0, pos_label=1,
                     average="binary")
        precisions.append(
            np.sum(y_pred[y_true == 1]) / max(np.sum(y_pred), 1)
        )
        recalls.append(
            np.sum(y_pred[y_true == 1]) / max(np.sum(y_true), 1)
        )
        f1s.append(p)

    best_idx = int(np.argmax(f1s))
    best_threshold = float(thresholds[best_idx])
    logger.info(
        "Optimal threshold: %.2f (F1=%.4f)", best_threshold, f1s[best_idx]
    )

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(thresholds, precisions, label="Precision (spam)")
        ax.plot(thresholds, recalls, label="Recall (spam)")
        ax.plot(thresholds, f1s, label="F1 (spam)", linewidth=2)
        ax.axvline(best_threshold, linestyle="--", color="red",
                   label=f"Best threshold={best_threshold:.2f}")
        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("Score")
        ax.set_title("Threshold Analysis - Spam Class")
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = os.path.join(output_dir, "threshold_analysis.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Threshold plot saved to %s", path)

    return best_threshold


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str = "Model",
    output_dir: Optional[str] = None,
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"roc_{label.replace(' ', '_')}.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("ROC curve saved to %s", path)


# Slice evaluation (per-language, per-noise-type)

def evaluate_slices(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metadata_df: pd.DataFrame,
    slice_col: str,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Break down performance by a categorical metadata column
    (e.g., 'language' or 'noise_type').

    Returns a DataFrame with one row per slice.
    """
    rows = []
    for value in sorted(metadata_df[slice_col].dropna().unique()):
        mask = metadata_df[slice_col] == value
        idx = metadata_df.index[mask]

        # metadata_df may have a reset index; use positional alignment
        pos = np.where(mask.values)[0]
        yt = y_true[pos]
        yp = y_prob[pos]

        if len(yt) == 0 or yt.sum() == 0:
            continue  # skip slices with no positive examples

        m = compute_metrics(yt, yp, threshold=threshold)
        rows.append({
            slice_col: value,
            "n_samples": len(yt),
            "n_spam": int(yt.sum()),
            "accuracy": m["accuracy"],
            "recall_spam": m["recall_spam"],
            "f1_spam": m["f1_spam"],
            "roc_auc": m["roc_auc"],
        })

    df = pd.DataFrame(rows)
    logger.info("\nSlice evaluation by '%s':\n%s", slice_col, df.to_string(index=False))
    return df


# ── Hybrid vs model-only comparison ───────────────────────────────────────────

def compare_model_vs_hybrid(
    y_true: np.ndarray,
    model_probs: np.ndarray,
    hybrid_probs: np.ndarray,
    model_threshold: float = 0.5,
    hybrid_threshold: float = 0.5,
    output_dir: Optional[str] = None,
) -> None:
    """
    Print side-by-side comparison of model-only vs hybrid scoring.
    Optionally saves a bar chart.
    """
    m_model = compute_metrics(y_true, model_probs, threshold=model_threshold)
    m_hybrid = compute_metrics(y_true, hybrid_probs, threshold=hybrid_threshold)

    keys = ["accuracy", "recall_spam", "precision_spam", "f1_spam", "roc_auc"]
    logger.info("\n%s", "=" * 60)
    logger.info("Model-Only vs Hybrid Comparison")
    logger.info("%-20s %12s %12s", "Metric", "Model-only", "Hybrid")
    logger.info("-" * 46)
    for k in keys:
        logger.info("%-20s %12.4f %12.4f", k, m_model[k], m_hybrid[k])

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(keys))
        width = 0.35
        bars1 = ax.bar(x - width / 2, [m_model[k] for k in keys],
                       width, label="Model-only", alpha=0.8)
        bars2 = ax.bar(x + width / 2, [m_hybrid[k] for k in keys],
                       width, label="Hybrid", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Model-Only vs Hybrid Scoring")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        path = os.path.join(output_dir, "model_vs_hybrid.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        logger.info("Comparison chart saved to %s", path)


# ── Full evaluation run ────────────────────────────────────────────────────────

def full_evaluation(
    model,
    test_ds,
    test_df: pd.DataFrame,
    cfg: Config,
    hybrid_scorer=None,   # optional: HybridScorer instance
    output_dir: str = "results",
) -> Dict:
    """
    Run the full evaluation suite and return all results.

    Args:
        model: trained SpamClassifier
        test_ds: tf.data test dataset
        test_df: raw test DataFrame (for metadata slicing)
        cfg: Config
        hybrid_scorer: optional HybridScorer for comparison
        output_dir: directory to save charts and reports

    Returns:
        dict with all computed metrics
    """
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Running inference on test set...")
    y_true, model_probs = get_predictions(model, test_ds)

    # Find optimal threshold via sweep
    optimal_threshold = threshold_analysis(y_true, model_probs, output_dir)

    # Core metrics at optimal threshold
    metrics = compute_metrics(y_true, model_probs, threshold=optimal_threshold)
    print_metrics(metrics, title="Model-Only Results (optimal threshold)")

    # Also evaluate at default 0.5 for reference
    metrics_05 = compute_metrics(y_true, model_probs, threshold=0.5)
    print_metrics(metrics_05, title="Model-Only Results (threshold=0.5)")

    # ROC curve
    plot_roc_curve(y_true, model_probs, label="DistilBERT", output_dir=output_dir)

    # Per-language breakdown
    if cfg.data.language_col and cfg.data.language_col in test_df.columns:
        # Reset index so positional indexing aligns with y_true / model_probs
        test_df_reset = test_df.reset_index(drop=True)
        evaluate_slices(
            y_true, model_probs, test_df_reset,
            slice_col=cfg.data.language_col,
            threshold=optimal_threshold,
        )

    # Per-noise-type breakdown
    if cfg.data.noise_type_col and cfg.data.noise_type_col in test_df.columns:
        test_df_reset = test_df.reset_index(drop=True)
        evaluate_slices(
            y_true, model_probs, test_df_reset,
            slice_col=cfg.data.noise_type_col,
            threshold=optimal_threshold,
        )

    # Hybrid comparison
    if hybrid_scorer is not None:
        logger.info("Computing hybrid scores for test set...")
        texts = test_df[cfg.data.text_col].tolist()
        hybrid_probs = np.array([
            hybrid_scorer.score(text, model_p)
            for text, model_p in zip(texts, model_probs)
        ])
        compare_model_vs_hybrid(
            y_true, model_probs, hybrid_probs,
            model_threshold=optimal_threshold,
            hybrid_threshold=optimal_threshold,
            output_dir=output_dir,
        )

    # Save metrics to CSV
    results_row = {k: v for k, v in metrics.items() if k != "confusion_matrix"}
    pd.DataFrame([results_row]).to_csv(
        os.path.join(output_dir, "metrics.csv"), index=False
    )
    logger.info("Metrics CSV saved to %s/metrics.csv", output_dir)

    return metrics
