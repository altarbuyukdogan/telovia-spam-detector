# Dataset Notes

The public showcase repo includes `data/sample_dataset.csv` only. It demonstrates the expected schema and lets the scripts be inspected without publishing the full training corpus.

The original project dataset contained 17,494 short text samples across Turkish, English, and mixed-language examples. It included synthetic messages, SMS-like messages, and noisy ASR-style call transcript examples.

Before splitting, the loader lowercases text, collapses repeated whitespace, and drops duplicate normalized messages. This reduces train/test leakage risk when repeated messages are present.

## Schema

| Column | Required | Description |
|---|---:|---|
| `text` | yes | Raw message or call transcript |
| `label` | yes | `0` = ham, `1` = spam |
| `language` | no | `tr`, `en`, or `mixed` |
| `source` | no | Source/category marker |
| `noise_type` | no | `none`, `asr_like`, `typo`, or `obfuscation` |

## Privacy

Do not publish private user messages, phone numbers, account details, or personally identifiable information in this repository. If you train with real-world data, anonymize it before use and keep it outside Git.

## Reproducing Training

Place your own dataset at `data/dataset.csv` or pass it explicitly:

```bash
python scripts/run_train.py --data data/your_dataset.csv
```
