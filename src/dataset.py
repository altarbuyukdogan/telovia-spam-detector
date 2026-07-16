"""
Dataset loading and splitting utilities.

Responsibilities:
  - Load CSV files
  - Validate required columns
  - Encode labels
  - Normalize text whitespace
  - Drop duplicate messages before splitting
  - Create stratified train/validation/test splits
"""

from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import Config

logger = logging.getLogger(__name__)


def load_dataframe(cfg: Config) -> pd.DataFrame:
    """
    Load the CSV, validate required columns, clean labels/text, and remove
    duplicate messages before any train/test split is created.

    Returns a DataFrame with at least the configured text and label columns.
    """
    df = pd.read_csv(cfg.data.data_path)
    logger.info("Loaded %d rows from %s", len(df), cfg.data.data_path)

    required = [cfg.data.text_col, cfg.data.label_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Required columns not found in CSV: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    before = len(df)
    df = df.dropna(subset=required)
    if len(df) < before:
        logger.warning("Dropped %d rows with null text/label", before - len(df))

    label_col = cfg.data.label_col
    if df[label_col].dtype == object:
        unique = set(df[label_col].dropna().unique())
        if unique <= {"spam", "ham"}:
            df[label_col] = df[label_col].map({"spam": 1, "ham": 0})
        else:
            raise ValueError(
                f"Unexpected string labels in column '{label_col}': {sorted(unique)}. "
                "Expected 'spam'/'ham' or 0/1."
            )
    df[label_col] = df[label_col].astype(int)

    text_col = cfg.data.text_col
    df[text_col] = df[text_col].astype(str).str.strip()

    before = len(df)
    normalized_text = (
        df[text_col]
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df = (
        df.assign(_normalized_text=normalized_text)
        .drop_duplicates(subset="_normalized_text", keep="first")
        .drop(columns="_normalized_text")
    )
    if len(df) < before:
        logger.info("Dropped %d duplicate text rows before splitting", before - len(df))

    label_counts = df[label_col].value_counts()
    logger.info("Label distribution:\n%s", label_counts.to_string())

    return df.reset_index(drop=True)


def split_dataframe(
    df: pd.DataFrame,
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create a stratified train/validation/test split.

    Returns (train_df, val_df, test_df).
    """
    label_col = cfg.data.label_col
    seed = cfg.data.random_seed
    val_size = cfg.data.val_size
    test_size = cfg.data.test_size

    holdout_ratio = val_size + test_size
    train_df, holdout_df = train_test_split(
        df,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=df[label_col],
    )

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

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
