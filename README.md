# Telovia Spam Detector

Hybrid spam detection pipeline for short messages and call transcripts in Turkish, English, and mixed-language text. The project fine-tunes multilingual DistilBERT and combines the model probability with deterministic spam rules for more interpretable decisions.

![Model vs hybrid comparison](results/model_vs_hybrid.png)

## Highlights

- Fine-tuned `distilbert-base-multilingual-cased` for binary ham/spam classification
- Hybrid scoring layer: `0.70 * model_score + 0.30 * rule_score`
- Configurable regex/rule scorer for phishing, prize scams, urgency, payment requests, and credential theft cues
- Threshold analysis, ROC curve, language slices, and noise-type slices
- ONNX export path for mobile or edge inference

## Results

Evaluation was run during the original project on a stratified held-out test split from the 17,494-row project dataset. The public data loader now removes normalized duplicate messages before splitting; rerun training and evaluation on the private/full dataset before treating these numbers as final production metrics.

| Metric | Value |
|---|---:|
| Accuracy | 99.26% |
| Spam F1 | 98.01% |
| Spam precision | 98.77% |
| Spam recall | 97.26% |
| ROC-AUC | 99.89% |
| F1-optimal threshold | 0.74 |

Per-language spam F1:

| Slice | F1 |
|---|---:|
| English | 98.5% |
| Turkish | 96.9% |
| Mixed | 100.0% |

## Architecture

```text
Raw text
  -> WordPiece tokenizer
  -> DistilBERT classifier
  -> P(spam)
  -> RuleScorer
  -> HybridScorer
  -> safe | suspicious | spam
```

Decision labels:

| Hybrid score | Label |
|---:|---|
| `< 0.30` | `safe` |
| `0.30 - 0.60` | `suspicious` |
| `>= 0.60` | `spam` |

## Repository Layout

```text
.
|-- data/
|   `-- sample_dataset.csv
|-- models/
|   `-- tokenizer/
|-- results/
|   |-- metrics.csv
|   |-- roc_DistilBERT.png
|   |-- threshold_analysis.png
|   `-- model_vs_hybrid.png
|-- scripts/
|   |-- run_train.py
|   |-- run_evaluate.py
|   |-- run_export.py
|   `-- run_inference.py
`-- src/
    |-- config.py
    |-- dataset.py
    |-- evaluate.py
    |-- export.py
    |-- inference/
    `-- rules/
```

## Setup

Python 3.10 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install the correct PyTorch build for your CUDA version from the official PyTorch index before installing the rest of the requirements.

## Data

This showcase repo includes only a small sample dataset for format demonstration. The full project dataset is intentionally not bundled by default.

Required columns:

| Column | Description |
|---|---|
| `text` | Message or transcript text |
| `label` | `0` for ham, `1` for spam |
| `language` | Optional: `tr`, `en`, or `mixed` |
| `source` | Optional source label |
| `noise_type` | Optional: `none`, `asr_like`, `typo`, `obfuscation` |

To train on your own data, replace `data/sample_dataset.csv` or pass a path:

```bash
python scripts/run_train.py --data data/your_dataset.csv
```

## Training

```bash
python scripts/run_train.py --epochs 5 --batch_size 16
```

Training saves:

- Hugging Face model files to `models/saved_model/`
- tokenizer files to `models/tokenizer/`
- checkpoints to `models/checkpoints/`

Generated model weights and checkpoints are ignored by Git.

## Evaluation

```bash
python scripts/run_evaluate.py --with_hybrid
```

Artifacts are written to `results/`:

- `metrics.csv`
- `threshold_analysis.png`
- `roc_DistilBERT.png`
- `eval_by_language.csv`
- `eval_by_noise.csv`
- `model_vs_hybrid.png`

## Inference

After training or downloading a compatible exported model:

```bash
python scripts/run_inference.py --mode onnx --text "Tebrikler! iPhone kazandınız, hemen tıklayın."
```

The pipeline returns:

```json
{
  "label": "spam",
  "confidence": 0.82,
  "model_score": 0.91,
  "rule_score": 0.60,
  "hybrid_score": 0.82,
  "matched_rules": ["promo_spam", "high_value_prize", "urgency"]
}
```

## Export

Export a trained Hugging Face model to ONNX:

```bash
python scripts/run_export.py --quantization dynamic_range
```

Recommended mobile deployment path:

- Android: ONNX Runtime Android
- iOS: ONNX Runtime Objective-C or Swift package
- Bundle tokenizer files from `models/tokenizer/`
- Bundle `src/rules/rules_config.json` for hybrid scoring

## Notes

This is a project showcase, not a production fraud prevention system. Before production use, validate on real traffic, add privacy review, monitor false positives, and recalibrate thresholds on fresh data.
