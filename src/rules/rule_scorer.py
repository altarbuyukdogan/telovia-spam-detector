"""
Rule-based spam scorer.

Loads rules from rules_config.json and applies them to raw text.
Returns a normalised score in [0.0, 1.0].

Design principles:
  - Each rule contributes a fixed weight to a raw accumulator.
  - The accumulator is capped at max_raw_score and then normalised.
  - Rules that don't apply to the detected language are skipped.
  - New rules can be added to the JSON without touching Python code.
  - Special "ratio_check" rules implement non-regex logic.

Usage:
    scorer = RuleScorer("src/rules/rules_config.json")
    score, matched = scorer.score("Win a free iPhone! Click here: bit.ly/xyz")
    # score in [0.0, 1.0], matched = list of triggered rule IDs
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class Rule:
    id: str
    description: str
    weight: float
    enabled: bool = True
    pattern: Optional[str] = None       # compiled regex or None
    regex: Optional[re.Pattern] = None  # compiled form
    rule_type: str = "regex"            # "regex" or "ratio_check"
    # For ratio_check rules:
    check: Optional[str] = None
    threshold: Optional[float] = None
    languages: Optional[List[str]] = None  # None = all languages


# ── RuleScorer ─────────────────────────────────────────────────────────────────

class RuleScorer:
    """
    Lightweight rule-based spam scorer.

    Args:
        config_path: Path to rules_config.json.
    """

    def __init__(self, config_path: str):
        self.config_path = config_path
        self.max_raw_score: float = 10.0
        self.rules: List[Rule] = []
        self._load_config()

    def _load_config(self) -> None:
        with open(self.config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        self.max_raw_score = float(config.get("max_raw_score", 10.0))

        for rule_def in config.get("rules", []):
            if not rule_def.get("enabled", True):
                continue  # skip disabled rules

            rule_type = rule_def.get("type", "regex")
            rule = Rule(
                id=rule_def["id"],
                description=rule_def.get("description", ""),
                weight=float(rule_def["weight"]),
                enabled=rule_def.get("enabled", True),
                pattern=rule_def.get("pattern"),
                rule_type=rule_type,
                check=rule_def.get("check"),
                threshold=rule_def.get("threshold"),
                languages=rule_def.get("languages"),  # None = all
            )

            # Compile regex for speed
            if rule_type == "regex" and rule.pattern:
                flags_str = rule_def.get("flags", "")
                re_flags = re.UNICODE
                if "IGNORECASE" in flags_str:
                    re_flags |= re.IGNORECASE
                if "MULTILINE" in flags_str:
                    re_flags |= re.MULTILINE
                try:
                    rule.regex = re.compile(rule.pattern, re_flags)
                except re.error as exc:
                    logger.warning("Invalid regex in rule '%s': %s", rule.id, exc)
                    continue

            self.rules.append(rule)

        logger.info(
            "Loaded %d active rules from %s (max_raw_score=%.1f)",
            len(self.rules), self.config_path, self.max_raw_score,
        )

    def reload(self) -> None:
        """Reload rules from disk (use after editing rules_config.json)."""
        self.rules = []
        self._load_config()

    # ── Core scoring ─────────────────────────────────────────────────────────

    def score(
        self,
        text: str,
        language: Optional[str] = None,
    ) -> Tuple[float, List[str]]:
        """
        Compute normalised rule-based spam score for a single text.

        Args:
            text: Raw input string.
            language: ISO language code ("tr", "en", "mixed", or None).
                      If None, all rules are applied regardless of language filter.

        Returns:
            (normalised_score, matched_rule_ids)
            normalised_score in [0.0, 1.0]
        """
        raw_score = 0.0
        matched_rules: List[str] = []

        for rule in self.rules:
            # Language filter: skip rules not applicable to this language
            if rule.languages is not None and language is not None:
                if language not in rule.languages:
                    continue

            triggered = False

            if rule.rule_type == "regex":
                if rule.regex and rule.regex.search(text):
                    triggered = True

            elif rule.rule_type == "ratio_check":
                triggered = self._evaluate_ratio_check(text, rule)

            if triggered:
                raw_score += rule.weight
                matched_rules.append(rule.id)

        # Clamp and normalise
        normalised = min(raw_score, self.max_raw_score) / self.max_raw_score
        return normalised, matched_rules

    def _evaluate_ratio_check(self, text: str, rule: Rule) -> bool:
        """
        Non-regex checks that need computed text statistics.

        Currently supported:
          - "uppercase_ratio": fraction of alphabetic chars that are uppercase
        """
        if rule.check == "uppercase_ratio":
            alpha_chars = [c for c in text if c.isalpha()]
            if not alpha_chars:
                return False
            ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
            return ratio >= (rule.threshold or 0.40)

        logger.warning("Unknown ratio_check type: %s", rule.check)
        return False

    # ── Batch scoring ─────────────────────────────────────────────────────────

    def score_batch(
        self,
        texts: List[str],
        languages: Optional[List[Optional[str]]] = None,
    ) -> List[Tuple[float, List[str]]]:
        """
        Score a list of texts. Optionally supply per-text language codes.
        Returns list of (score, matched_rules) tuples.
        """
        if languages is None:
            languages = [None] * len(texts)
        return [
            self.score(text, lang)
            for text, lang in zip(texts, languages)
        ]

    # ── Explanation ───────────────────────────────────────────────────────────

    def explain(self, text: str, language: Optional[str] = None) -> Dict:
        """
        Return a human-readable explanation of the scoring decision.

        Useful for debugging and for surfacing rule matches to mobile UI.
        """
        score, matched = self.score(text, language)
        details = []
        for rule in self.rules:
            if rule.id in matched:
                details.append({
                    "rule_id": rule.id,
                    "description": rule.description,
                    "weight": rule.weight,
                })
        return {
            "rule_score": score,
            "matched_rules": matched,
            "matched_count": len(matched),
            "details": details,
        }
