# Model Card

## Model

Telovia Spam Detector fine-tunes `distilbert-base-multilingual-cased` for binary spam classification.

## Intended Use

Classify short user-generated messages or call transcripts as:

- `safe`
- `suspicious`
- `spam`

The model is designed as a project showcase and prototype for mobile or edge inference.

## Languages

- Turkish
- English
- Mixed Turkish/English text

## Method

The system combines two signals:

- Model score: spam probability from DistilBERT
- Rule score: configurable pattern-based evidence from `src/rules/rules_config.json`

The default hybrid score is:

```text
0.70 * model_score + 0.30 * rule_score
```

## Evaluation Summary

Held-out test split results from the original project dataset. The public loader now drops normalized duplicate texts before splitting, so these metrics should be regenerated on the private/full dataset before production use:

| Metric | Value |
|---|---:|
| Accuracy | 99.26% |
| Spam F1 | 98.01% |
| Spam precision | 98.77% |
| Spam recall | 97.26% |
| ROC-AUC | 99.89% |

## Limitations

- Public repo does not include the full training corpus.
- Original benchmark metrics should be reproduced after duplicate cleanup on the full dataset.
- Spam patterns drift quickly, so thresholds and rules need regular review.
- Synthetic data can overestimate real-world performance.
- The classifier should not be the sole enforcement mechanism for high-stakes fraud decisions.

## Recommended Validation Before Production

- Evaluate on recent, representative traffic.
- Review false positives manually.
- Track performance by language and source.
- Recalibrate thresholds after retraining.
- Add privacy and abuse-review processes before collecting real messages.
