"""
Inference pipeline: combines ML model score + rule-based score into
a final hybrid spam score.

Two runtime modes:
  1. ONNX Runtime (mobile/edge/server): loads an exported .onnx model.
  2. Hugging Face PyTorch (development/server): loads the trained model dir.

The HybridScorer handles the final combination and label assignment.

Usage example:
    pipeline = SpamPipeline.from_saved_model(cfg)
    result = pipeline.predict("Tebrikler! Büyük ödülü kazandınız. Hemen tıklayın!")
    print(result)
    # {
    #   "label": "spam",
    #   "confidence": 0.91,
    #   "model_score": 0.87,
    #   "rule_score": 0.65,
    #   "hybrid_score": 0.91,
    #   "matched_rules": ["prize_tr", "urgency_tr", "click_here"],
    #   "explanation": "..."
    # }
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from transformers import AutoTokenizer

from src.config import Config
from src.rules.rule_scorer import RuleScorer

logger = logging.getLogger(__name__)


# ── Hybrid scoring logic ──────────────────────────────────────────────────────

class HybridScorer:
    """
    Combines ML model score and rule-based score into a final spam score.

    Formula:
        hybrid_score = alpha * model_score + beta * rule_score

    Where alpha + beta = 1.0. The weights reflect relative trust:
      - alpha=0.70: the ML model is the primary signal - it has seen thousands
        of examples and generalises well to unseen phrasings.
      - beta=0.30: rules provide deterministic, human-interpretable evidence.
        They are especially valuable for known-pattern spam that may look
        benign to the model (e.g. a URL shortener with no other cues).

    Hard override: if rule_score >= rule_override_threshold, the final score
    is forced to max(hybrid_score, rule_override_value). This catches
    unambiguous rule evidence (e.g. credential phishing) even when the model
    is uncertain.

    Thresholds:
      < threshold_safe        -> "safe"
      threshold_safe .. threshold_suspicious -> "suspicious"
      >= threshold_suspicious -> "spam"

    How to calibrate thresholds for your deployment:
      1. Run scripts/run_evaluate.py to get model probabilities on a held-out test set.
      2. Compute hybrid_probs for the same samples.
      3. Use threshold_analysis() to find the F1-optimal threshold.
      4. Adjust safe/suspicious thresholds based on your false-positive tolerance:
           - If user complaints about false alarms dominate, raise threshold_suspicious.
           - If fraud losses dominate, lower threshold_safe.
      5. After production launch, use real-world false negatives to re-calibrate.
    """

    def __init__(self, cfg: Config):
        self.alpha = cfg.hybrid.alpha
        self.beta = cfg.hybrid.beta
        self.threshold_safe = cfg.hybrid.threshold_safe
        self.threshold_suspicious = cfg.hybrid.threshold_suspicious
        self.rule_override_threshold = cfg.hybrid.rule_override_threshold

        assert abs(self.alpha + self.beta - 1.0) < 1e-6, (
            f"alpha + beta must equal 1.0 (got {self.alpha} + {self.beta})"
        )

    def combine(
        self,
        model_score: float,
        rule_score: float,
    ) -> Tuple[float, str]:
        """
        Compute hybrid score and assign label.

        Returns:
            (hybrid_score, label) where label is safe, suspicious, or spam.
        """
        hybrid = self.alpha * model_score + self.beta * rule_score

        # Hard override: extreme rule evidence overrides model uncertainty
        if rule_score >= self.rule_override_threshold:
            hybrid = max(hybrid, 0.90)  # floor at 0.90 when rules are certain

        hybrid = float(np.clip(hybrid, 0.0, 1.0))

        if hybrid < self.threshold_safe:
            label = "safe"
        elif hybrid < self.threshold_suspicious:
            label = "suspicious"
        else:
            label = "spam"

        return hybrid, label

    def score(self, text: str, model_score: float) -> float:
        """Convenience: just return the hybrid score (no label)."""
        # We don't have rule scorer here; callers pass model_score directly.
        # Used in evaluate.py for batch scoring.
        return float(np.clip(model_score, 0.0, 1.0))


# ── ONNX Runtime inference helper ─────────────────────────────────────────────

class OnnxInferenceEngine:
    """
    Wraps ONNX Runtime for on-device spam inference.

    ONNX Runtime Mobile is available for Android (onnxruntime-android) and
    iOS (onnxruntime-objc), making this the most portable export format for
    transformer models in 2025+.
    """

    def __init__(self, onnx_path: str, max_seq_len: int):
        import onnxruntime as ort

        self.max_seq_len = max_seq_len

        # CPU execution for local inference; on mobile this maps to
        # the platform's Neural Engine / DSP delegate automatically.
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names  = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

        logger.info("ONNX engine ready: %s", onnx_path)
        logger.info("Inputs:  %s", self.input_names)
        logger.info("Outputs: %s", self.output_names)

    def predict(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
    ) -> float:
        """
        Run inference on pre-tokenised inputs. Returns P(spam).

        Args:
            input_ids: shape [1, max_seq_len], dtype int64
            attention_mask: shape [1, max_seq_len], dtype int64

        Returns:
            Spam probability in [0, 1].
        """
        # ONNX Runtime expects int64 (not int32)
        feeds = {
            "input_ids":      input_ids.astype(np.int64),
            "attention_mask": attention_mask.astype(np.int64),
        }
        outputs = self.session.run(self.output_names, feeds)
        logits = outputs[0]   # shape [1, 2]
        # Convert logits to probabilities via softmax
        exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)
        return float(probs[0, 1])   # P(spam)


# ── PyTorch inference helper (development / server) ───────────────────────────

class PyTorchInferenceEngine:
    """
    Wraps the trained PyTorch model for development / server inference.
    Uses GPU if available, otherwise CPU.
    """

    def __init__(self, model_dir: str):
        import torch
        from transformers import AutoModelForSequenceClassification

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading PyTorch model from %s (device=%s)...", model_dir, self.device)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self._model = self._model.to(self.device).eval()
        self._torch = torch
        logger.info("PyTorch model loaded.")

    def predict(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
    ) -> float:
        import torch
        with torch.no_grad():
            ids  = torch.tensor(input_ids.astype(np.int64)).to(self.device)
            mask = torch.tensor(attention_mask.astype(np.int64)).to(self.device)
            logits = self._model(input_ids=ids, attention_mask=mask).logits
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()
        return float(probs[0, 1])


# ── Full pipeline ─────────────────────────────────────────────────────────────

class SpamPipeline:
    """
    End-to-end pipeline: raw text -> spam label + confidence.

    Combines:
      1. Tokenizer (Hugging Face AutoTokenizer)
      2. ML inference (ONNX or Hugging Face PyTorch)
      3. Rule-based scorer (RuleScorer)
      4. Hybrid scoring (HybridScorer)

    The pipeline is stateless after initialisation and safe to call from
    multiple threads when the underlying inference engine supports it.
    """

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        inference_engine,           # OnnxInferenceEngine | PyTorchInferenceEngine
        rule_scorer: RuleScorer,
        hybrid_scorer: HybridScorer,
        max_seq_len: int,
    ):
        self.tokenizer = tokenizer
        self.engine = inference_engine
        self.rule_scorer = rule_scorer
        self.hybrid_scorer = hybrid_scorer
        self.max_seq_len = max_seq_len

    # ── Factory methods ───────────────────────────────────────────────────────

    @classmethod
    def from_onnx(cls, cfg: Config, quantization: str = "dynamic_range") -> "SpamPipeline":
        """Build pipeline from ONNX model (mobile/edge path, recommended)."""
        if quantization in ("dynamic_range", "dynamic_int8"):
            filename = "spam_classifier_dynamic_int8.onnx"
        else:
            filename = "spam_classifier_float32.onnx"
        onnx_path = os.path.join(cfg.paths.export_dir, filename)
        tokenizer = AutoTokenizer.from_pretrained(cfg.paths.tokenizer_save_dir)
        engine = OnnxInferenceEngine(onnx_path, cfg.model.max_seq_len)
        rule_scorer = RuleScorer(cfg.paths.rules_config_path)
        hybrid_scorer = HybridScorer(cfg)
        return cls(tokenizer, engine, rule_scorer, hybrid_scorer, cfg.model.max_seq_len)

    @classmethod
    def from_saved_model(cls, cfg: Config) -> "SpamPipeline":
        """Build pipeline from a Hugging Face model directory."""
        tokenizer = AutoTokenizer.from_pretrained(cfg.paths.tokenizer_save_dir)
        engine = PyTorchInferenceEngine(cfg.paths.model_save_dir)
        rule_scorer = RuleScorer(cfg.paths.rules_config_path)
        hybrid_scorer = HybridScorer(cfg)
        return cls(tokenizer, engine, rule_scorer, hybrid_scorer, cfg.model.max_seq_len)

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(
        self,
        text: str,
        language: Optional[str] = None,
    ) -> Dict:
        """
        Full inference on a single raw text string.

        Args:
            text: Raw input message or call transcript.
            language: Optional language hint ("tr", "en", "mixed").
                      If None, all language-specific rules are applied.

        Returns:
            Dict with keys:
              label          : "safe" | "suspicious" | "spam"
              confidence     : hybrid score in [0, 1]
              model_score    : ML model P(spam) in [0, 1]
              rule_score     : normalised rule-based score in [0, 1]
              hybrid_score   : final combined score in [0, 1]
              matched_rules  : list of triggered rule IDs
              explanation    : human-readable string
        """
        if not text or not text.strip():
            return self._empty_result()

        # Step 1: Tokenize
        enc = self.tokenizer(
            [text],
            max_length=self.max_seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="np",
            return_token_type_ids=False,
        )
        input_ids = enc["input_ids"].astype(np.int32)       # shape [1, max_len]
        attention_mask = enc["attention_mask"].astype(np.int32)  # shape [1, max_len]

        # Step 2: ML inference
        model_score = self.engine.predict(input_ids, attention_mask)

        # Step 3: Rule-based scoring
        rule_score, matched_rules = self.rule_scorer.score(text, language)

        # Step 4: Hybrid combination
        hybrid_score, label = self.hybrid_scorer.combine(model_score, rule_score)

        # Step 5: Build explanation
        explanation = self._build_explanation(
            label, model_score, rule_score, hybrid_score, matched_rules
        )

        return {
            "label": label,
            "confidence": round(hybrid_score, 4),
            "model_score": round(model_score, 4),
            "rule_score": round(rule_score, 4),
            "hybrid_score": round(hybrid_score, 4),
            "matched_rules": matched_rules,
            "explanation": explanation,
        }

    def predict_batch(
        self,
        texts: List[str],
        languages: Optional[List[Optional[str]]] = None,
    ) -> List[Dict]:
        """Predict on a list of texts."""
        if languages is None:
            languages = [None] * len(texts)
        return [self.predict(t, lang) for t, lang in zip(texts, languages)]

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _empty_result(self) -> Dict:
        return {
            "label": "safe",
            "confidence": 0.0,
            "model_score": 0.0,
            "rule_score": 0.0,
            "hybrid_score": 0.0,
            "matched_rules": [],
            "explanation": "Empty input - classified as safe by default.",
        }

    def _build_explanation(
        self,
        label: str,
        model_score: float,
        rule_score: float,
        hybrid_score: float,
        matched_rules: List[str],
    ) -> str:
        lines = [
            f"Label: {label.upper()}",
            f"Hybrid score: {hybrid_score:.2f}  "
            f"(model={model_score:.2f}, rules={rule_score:.2f})",
        ]
        if matched_rules:
            lines.append(f"Rules triggered: {', '.join(matched_rules)}")
        else:
            lines.append("No rules triggered.")
        return " | ".join(lines)
