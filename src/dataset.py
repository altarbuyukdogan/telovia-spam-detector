"""
Dataset loading, preprocessing, and tf.data pipeline.

Responsibilities:
  - Load CSV, validate columns, encode labels
  - Stratified 80/10/10 split
  - Tokenise with Hugging Face tokenizer
  - Build tf.data.Dataset objects ready for model.fit()
  - Compute class weights for imbalance handling
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoTokenizer

from src.config import Config

logger = logging.getLogger(__name__)


# ── 1. Raw data loading ───────────────────────────────────────────────────────

def load_dataframe(cfg: Config) -> pd.DataFrame:
    """
    Load the CSV, validate required columns, and do minimal cleaning.

    Returns a DataFrame with at least ['text', 'label'] columns
    (using the names from cfg.data).
    """
    df = pd.read_csv(cfg.data.data_path)
    logger.info("Loaded %d rows from %s", len(df), cfg.data.data_path)

    # Validate required columns
    required = [cfg.data.text_col, cfg.data.label_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Required columns not found in CSV: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    # Drop rows with missing text or label
    before = len(df)
    df = df.dropna(subset=required)
    if len(df) < before:
        logger.warning("Dropped %d rows with null text/label", before - len(df))

    # Ensure label is integer (handles 'spam'/'ham' strings too)
    label_col = cfg.data.label_col
    if df[label_col].dtype == object:
        # Map string labels to integers
        unique = df[label_col].unique()
        if set(unique) <= {"spam", "ham"}:
            df[label_col] = df[label_col].map({"spam": 1, "ham": 0})
        else:
            raise ValueError(
                f"Unexpected string labels in column '{label_col}': {unique}. "
                "Expected 'spam'/'ham' or 0/1."
            )
    df[label_col] = df[label_col].astype(int)

    # Normalise text: strip leading/trailing whitespace
    df[cfg.data.text_col] = df[cfg.data.text_col].astype(str).str.strip()

    label_counts = df[label_col].value_counts()
    logger.info("Label distribution:\n%s", label_counts.to_string())

    return df


# ── 2. Train / val / test split ────────────────────────────────────────────────

def split_dataframe(
    df: pd.DataFrame,
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified split preserving spam/ham ratio in every partition.

    Returns (train_df, val_df, test_df).
    """
    label_col = cfg.data.label_col
    seed = cfg.data.random_seed
    val_size = cfg.data.val_size
    test_size = cfg.data.test_size

    # First carve out test set
    holdout_ratio = val_size + test_size
    train_df, holdout_df = train_test_split(
        df,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=df[label_col],
    )

    # Split holdout into val / test with equal sizes
    relative_test_size = test_size / holdout_ratio
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=relative_test_size,
        random_state=seed,
        stratify=holdout_df[label_col],
    )

    logger.info(
        "Split sizes - train: %d | val: %d | test: %d",
        len(train_df), len(val_df), len(test_df),
    )
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        counts = part[label_col].value_counts().to_dict()
        logger.info("  %s spam/ham: %s", name, counts)

    return train_df, val_df, test_df


# ── 3. Tokenisation ────────────────────────────────────────────────────────────

def load_tokenizer(cfg: Config) -> AutoTokenizer:
    """Load (and optionally cache) the Hugging Face tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_name)
    logger.info("Tokenizer loaded: %s", cfg.model.model_name)
    return tokenizer


def tokenize_texts(
    texts: List[str],
    tokenizer: AutoTokenizer,
    max_len: int,
) -> Dict[str, np.ndarray]:
    """
    import tensorflow as tf

    Tokenise a list of texts and return numpy arrays.

    Returns dict with 'input_ids' and 'attention_mask'.
    """
    encoding = tokenizer(
        texts,
        max_length=max_len,
        padding="max_length",   # pad all sequences to max_len
        truncation=True,        # truncate sequences longer than max_len
        return_tensors="np",
        return_token_type_ids=False,  # DistilBERT doesn't use token_type_ids
    )
    return {
        "input_ids": encoding["input_ids"].astype(np.int32),
        "attention_mask": encoding["attention_mask"].astype(np.int32),
    }


# ── 4. tf.data pipeline ────────────────────────────────────────────────────────

def build_tf_dataset(
    encodings: Dict[str, np.ndarray],
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """
    Wrap tokenised data + labels into a tf.data.Dataset.

    The dataset yields ({"input_ids": ..., "attention_mask": ...}, label)
    pairs, which is what Keras's model.fit() expects when inputs are dicts.
    """
    dataset = tf.data.Dataset.from_tensor_slices((
        {
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
        },
        labels,
    ))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(labels), seed=seed)

    dataset = (
        dataset
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)  # overlap data loading with GPU computation
    )
    return dataset


# ── 5. Class weight computation ────────────────────────────────────────────────

def compute_class_weights(labels: np.ndarray) -> Dict[int, float]:
    """
    Compute sklearn balanced class weights.

    With a 4.3:1 ham/spam ratio, this gives spam ~4.3x more importance.
    Weights are passed to model.fit(class_weight=...) so the loss function
    penalises missed spams more heavily than false alarms.
    """
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    weight_dict = dict(zip(classes.tolist(), weights.tolist()))
    logger.info("Class weights: %s", weight_dict)
    return weight_dict


# ── 6. Full data preparation helper ───────────────────────────────────────────

def prepare_datasets(
    cfg: Config,
    tokenizer: Optional[AutoTokenizer] = None,
) -> Tuple[
    tf.data.Dataset,
    tf.data.Dataset,
    tf.data.Dataset,
    Dict[int, float],
    pd.DataFrame,  # test_df (kept for per-language eval)
]:
    """
    End-to-end: load CSV -> split -> tokenise -> build tf.data.

    Returns (train_ds, val_ds, test_ds, class_weights, test_df).
    test_df is returned so callers can slice by language/noise_type later.
    """
    df = load_dataframe(cfg)
    train_df, val_df, test_df = split_dataframe(df, cfg)

    if tokenizer is None:
        tokenizer = load_tokenizer(cfg)

    text_col = cfg.data.text_col
    label_col = cfg.data.label_col
    max_len = cfg.model.max_seq_len
    batch_size = cfg.model.batch_size

    logger.info("Tokenising train set (%d samples)...", len(train_df))
    train_enc = tokenize_texts(train_df[text_col].tolist(), tokenizer, max_len)

    logger.info("Tokenising val set (%d samples)...", len(val_df))
    val_enc = tokenize_texts(val_df[text_col].tolist(), tokenizer, max_len)

    logger.info("Tokenising test set (%d samples)...", len(test_df))
    test_enc = tokenize_texts(test_df[text_col].tolist(), tokenizer, max_len)

    y_train = train_df[label_col].values.astype(np.int32)
    y_val = val_df[label_col].values.astype(np.int32)
    y_test = test_df[label_col].values.astype(np.int32)

    train_ds = build_tf_dataset(train_enc, y_train, batch_size, shuffle=True)
    val_ds = build_tf_dataset(val_enc, y_val, batch_size, shuffle=False)
    test_ds = build_tf_dataset(test_enc, y_test, batch_size, shuffle=False)

    class_weights = {}
    if cfg.model.use_class_weights:
        class_weights = compute_class_weights(y_train)

    return train_ds, val_ds, test_ds, class_weights, test_df
