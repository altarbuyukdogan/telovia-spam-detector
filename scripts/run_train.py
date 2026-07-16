#!/usr/bin/env python3
"""
Training entry point - PyTorch backend with Hugging Face Trainer.

Trains with PyTorch and saves the model in Hugging Face format. Export to
ONNX is handled separately by scripts/run_export.py.

Usage:
    python scripts/run_train.py
    python scripts/run_train.py --epochs 5 --batch_size 32
    python scripts/run_train.py --data data/dataset.csv --lr 3e-5
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
import datasets as hf_datasets

from src.config import Config
from src.dataset import load_dataframe, split_dataframe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training.log"),
    ],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Telovia spam classifier (PyTorch + GPU)")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--no_class_weights", action="store_true")
    return parser.parse_args()


# Metric computation

def make_compute_metrics():
    from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        preds = np.argmax(logits, axis=-1)
        spam_probs = probs[:, 1]
        return {
            "accuracy":  accuracy_score(labels, preds),
            "f1_spam":   f1_score(labels, preds, pos_label=1, average="binary", zero_division=0),
            "f1_macro":  f1_score(labels, preds, average="macro", zero_division=0),
            "roc_auc":   roc_auc_score(labels, spam_probs),
        }
    return compute_metrics


# Weighted loss trainer

class WeightedLossTrainer(Trainer):
    """
    Subclass of Trainer that applies class weights to the cross-entropy loss.

    This is the cleanest way to handle class imbalance (4.3:1 ham/spam)
    in the Hugging Face Trainer API.
    """

    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_fn = torch.nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device)
        )
        loss = loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss


# Main

def main():
    args = parse_args()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = Config()
    cfg.resolve_paths(base_dir=project_root)

    # CLI overrides
    if args.data:        cfg.data.data_path = args.data
    if args.epochs:      cfg.model.num_epochs = args.epochs
    if args.batch_size:  cfg.model.batch_size = args.batch_size
    if args.lr:          cfg.model.learning_rate = args.lr
    if args.max_seq_len: cfg.model.max_seq_len = args.max_seq_len
    if args.model_name:  cfg.model.model_name = args.model_name

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        logger.info("GPU: %s (%.1f GB VRAM)",
                    torch.cuda.get_device_name(0),
                    torch.cuda.get_device_properties(0).total_memory / 1e9)
    else:
        logger.warning("No GPU found - training on CPU (slow).")

    logger.info("Model:       %s", cfg.model.model_name)
    logger.info("Max seq len: %d", cfg.model.max_seq_len)
    logger.info("Batch size:  %d", cfg.model.batch_size)
    logger.info("Epochs:      %d", cfg.model.num_epochs)
    logger.info("LR:          %.2e", cfg.model.learning_rate)

    # Data
    df = load_dataframe(cfg)
    train_df, val_df, test_df = split_dataframe(df, cfg)

    text_col  = cfg.data.text_col
    label_col = cfg.data.label_col

    # Tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_name)

    # Save tokenizer immediately so export.py can use it
    os.makedirs(cfg.paths.tokenizer_save_dir, exist_ok=True)
    tokenizer.save_pretrained(cfg.paths.tokenizer_save_dir)
    logger.info("Tokenizer saved to %s", cfg.paths.tokenizer_save_dir)

    # Hugging Face Dataset
    def to_hf_dataset(df_):
        return hf_datasets.Dataset.from_dict({
            "text":  df_[text_col].tolist(),
            "label": df_[label_col].tolist(),
        })

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            max_length=cfg.model.max_seq_len,
            padding="max_length",
            truncation=True,
        )

    logger.info("Tokenising datasets...")
    train_hf = to_hf_dataset(train_df).map(tokenize_fn, batched=True)
    val_hf   = to_hf_dataset(val_df).map(tokenize_fn, batched=True)
    test_hf  = to_hf_dataset(test_df).map(tokenize_fn, batched=True)

    train_hf.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    val_hf.set_format("torch",   columns=["input_ids", "attention_mask", "label"])
    test_hf.set_format("torch",  columns=["input_ids", "attention_mask", "label"])

    # Class weights
    class_weights = None
    if not args.no_class_weights:
        y_train = train_df[label_col].values
        raw_weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
        class_weights = torch.tensor(raw_weights, dtype=torch.float32)
        logger.info("Class weights: ham=%.3f, spam=%.3f", class_weights[0], class_weights[1])
    else:
        logger.info("Class weights disabled.")

    # Model
    logger.info("Loading pre-trained model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model.model_name,
        num_labels=2,
        id2label={0: "ham", 1: "spam"},
        label2id={"ham": 0, "spam": 1},
    )

    # Training arguments
    # Effective batch size = per_device_batch * gradient_accumulation_steps
    # With a single RTX 3080 (10GB), batch_size=32, seq_len=256: ~6GB VRAM.
    # Use gradient accumulation to simulate larger batches if needed.
    grad_accum = max(1, 32 // cfg.model.batch_size)  # keep effective batch ~32

    warmup_steps = int(
        (len(train_hf) / cfg.model.batch_size) * cfg.model.num_epochs * cfg.model.warmup_ratio
    )

    training_args = TrainingArguments(
        output_dir=cfg.paths.checkpoints_dir,
        num_train_epochs=cfg.model.num_epochs,
        per_device_train_batch_size=cfg.model.batch_size,
        per_device_eval_batch_size=cfg.model.batch_size * 2,
        gradient_accumulation_steps=grad_accum,
        learning_rate=cfg.model.learning_rate,
        weight_decay=cfg.model.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",

        # Evaluation and saving
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_spam",
        greater_is_better=True,

        # Logging
        logging_steps=50,
        report_to="none",       # set "tensorboard" if you want live charts

        # Performance
        fp16=torch.cuda.is_available(),   # mixed precision on GPU
        dataloader_num_workers=0,         # safe default on Windows
        seed=cfg.data.random_seed,

        # Output
        save_total_limit=2,               # keep only best + latest checkpoint
    )

    logger.info("Warmup steps: %d", warmup_steps)
    logger.info("Gradient accumulation: %dx (effective batch: %d)",
                grad_accum, cfg.model.batch_size * grad_accum)
    logger.info("FP16 mixed precision: %s", training_args.fp16)

    # Trainer
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_hf,
        eval_dataset=val_hf,
        tokenizer=tokenizer,
        compute_metrics=make_compute_metrics(),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=cfg.model.early_stopping_patience,
                early_stopping_threshold=cfg.model.early_stopping_min_delta,
            )
        ],
    )
    if class_weights is not None:
        trainer = WeightedLossTrainer(class_weights=class_weights, **trainer_kwargs)
    else:
        trainer = Trainer(**trainer_kwargs)

    # Train
    logger.info("Starting training...")
    trainer.train()

    # Evaluate on test set
    logger.info("Evaluating on held-out test set...")
    test_results = trainer.evaluate(test_hf)
    logger.info("Test results: %s", test_results)

    # Save best model in Hugging Face format.
    # This saves config, model weights, and tokenizer files.
    # run_export.py loads this directory and exports ONNX.
    os.makedirs(cfg.paths.model_save_dir, exist_ok=True)
    trainer.save_model(cfg.paths.model_save_dir)
    tokenizer.save_pretrained(cfg.paths.model_save_dir)
    logger.info("Model saved to %s", cfg.paths.model_save_dir)
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
