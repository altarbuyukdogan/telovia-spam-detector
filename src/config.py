"""
Central configuration for the Telovia spam detection pipeline.

All hyperparameters, paths, and column names live here.
Change values here rather than hunting through training scripts.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataConfig:
    # ── CSV column names ────────────────────────────────────────────────────
    # Adapt these if your CSV has different names.
    text_col: str = "text"
    label_col: str = "label"
    spam_value: int = 1          # value that means spam in the label column
    ham_value: int = 0

    # Optional metadata columns (set to None if absent in your CSV)
    language_col: Optional[str] = "language"
    source_col: Optional[str] = "source"
    noise_type_col: Optional[str] = "noise_type"

    # ── Split ratios ─────────────────────────────────────────────────────────
    # 80 / 10 / 10 is standard; stratified on label to preserve spam ratio.
    val_size: float = 0.10
    test_size: float = 0.10
    random_seed: int = 42

    # ── File paths ───────────────────────────────────────────────────────────
    data_path: str = "data/sample_dataset.csv"


@dataclass
class ModelConfig:
    # distilbert-base-multilingual-cased supports TR + EN out of the box.
    # It is ~66M params - roughly half of full multilingual BERT.
    model_name: str = "distilbert-base-multilingual-cased"
    num_labels: int = 2

    # 256 covers both short SMS messages (~5-30 tokens) and ASR call
    # transcripts (~50-200 tokens) without over-truncating.
    # Costs ~2x memory vs 128, still practical on device with INT8 quant.
    max_seq_len: int = 256

    # ── Training hyperparameters ──────────────────────────────────────────────
    batch_size: int = 32
    num_epochs: int = 10
    learning_rate: float = 2e-5     # sweet spot for fine-tuning BERT-family
    warmup_ratio: float = 0.1       # fraction of total steps used for LR warmup
    weight_decay: float = 0.01      # L2 regularisation via AdamW
    dropout_rate: float = 0.1       # applied on top of DistilBERT's own dropout

    # Early stopping: halt if val_loss hasn't improved for this many epochs.
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 1e-4

    # Use class weights to counter 4.3:1 ham/spam imbalance.
    # 'balanced' computes weights automatically from label frequency.
    use_class_weights: bool = True


@dataclass
class PathConfig:
    model_save_dir: str = "models/saved_model"
    export_dir: str = "models/exports"
    tokenizer_save_dir: str = "models/tokenizer"
    checkpoints_dir: str = "models/checkpoints"
    rules_config_path: str = "src/rules/rules_config.json"
    results_dir: str = "results"


@dataclass
class HybridConfig:
    # final_score = alpha * model_score + beta * rule_score
    # alpha + beta should sum to 1.0 for a clean probability interpretation.
    alpha: float = 0.70   # model contribution
    beta: float = 0.30    # rule-based contribution

    # Three-tier output labels
    threshold_safe: float = 0.30        # below -> "safe"
    threshold_suspicious: float = 0.60  # between -> "suspicious", above -> "spam"

    # If the rule score alone exceeds this value, override to "spam"
    # regardless of the model score (hard override for high-confidence rules).
    rule_override_threshold: float = 0.85


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)

    def resolve_paths(self, base_dir: str = ".") -> "Config":
        """Prepend base_dir to all relative paths. Call this from scripts."""
        for attr in vars(self.paths):
            val = getattr(self.paths, attr)
            if val and not os.path.isabs(val):
                setattr(self.paths, attr, os.path.join(base_dir, val))
        if not os.path.isabs(self.data.data_path):
            self.data.data_path = os.path.join(base_dir, self.data.data_path)
        if not os.path.isabs(self.paths.rules_config_path):
            self.paths.rules_config_path = os.path.join(
                base_dir, self.paths.rules_config_path
            )
        return self


# Singleton for convenience: `from src.config import CFG`
CFG = Config()
