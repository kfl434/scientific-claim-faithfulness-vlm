# Prompt strategies for scientific-claim verification

This CSC6052 D4 project evaluates whether a sentence from a scientific paper is supported by its associated figures or tables. We compare four vision-language models and four prompt strategies on the same 300 Track 1 records from NLPCC 2026 Shared Task 10: 4,800 model–prompt–record combinations, containing 26,160 sentence predictions.

## Research question and headline results

How do model and prompting choices affect evidence-based classification? In the natural group (150 records), Qwen3.6 with direct vs. three-shot prompting achieves sentence macro-F1 0.243 vs. 0.368; in the enriched group (150 records) it achieves 0.331 vs. 0.462. These are within-group comparisons on this dataset, not a claim of universal superiority. The evidence-first condition does not consistently improve scores. Full precision and both sample variants are in `results/summary.csv`.

An all-Supported baseline achieves natural-group paragraph exact match 0.720, highlighting class imbalance. Results include 13 recovered combinations and do not constitute 4,800 identical single-attempt calls. Limitations and provenance are documented below and in `docs/PROVENANCE.md`.

## Conditions

| Prompt | Description |
|---|---|
| A direct | Zero-shot label definitions and JSON output |
| B boundaries | Zero-shot with category-boundary instructions |
| C few-shot | Three labeled multimodal examples included in the prompt |
| D evidence-first | Zero-shot evidence observation followed by labels; this is not a separate retriever |

Models: `deepseek-ai/DeepSeek-V4.1-Flash`, `Qwen/Qwen3.8-27B`, `Qwen/Qwen3.6-35B-A3B`, and `Pro/moonshotai/Kimi-K2.6` as recorded by the experiment. These are API identifiers, not pinned model weights. The study does not include a fine-tuned classifier.

## Repository guide

| Path | Contents |
|---|---|
| `notebooks/` | User-provided executed formal and recovery notebooks, with saved outputs |
| `data/sample_manifest.json` | Record indexes, group membership, few-shot examples and source-dataset hash |
| `results/predictions_4800.csv.gz` | Gzip-compressed model predictions and provenance, without paper text or image data |
| `results/summary.csv`, `results/class_metrics.csv` | Recorded overall and per-class metrics, both full and original-only samples |
| `results/human_audit_summary.csv` | Aggregated comparison to the human-reviewed audit |
| `scripts/verify_results.py` | Offline verification of the existing tables |
| `docs/PROVENANCE.md` | File lineage, recovery and access details |

The notebooks are historical snapshots; their saved outputs are not the complete history. The recovery notebook was saved when 9 of 13 were valid; later local parsing completed the remaining results. Raw logs and data are maintained in the private handoff and are not duplicated here.

## Reproduce the existing metrics without API calls

Requirements: Python 3.9 or newer; the verifier uses only the Python standard library. Obtain `traindev-track-1.jsonl` from the [task organizers' data directory](https://github.com/NLP2CT/NLPCC-2026-Task10-Science/tree/main/data) under their applicable access and usage terms. Run from this repository:

```bash
python scripts/verify_results.py --dataset /path/to/traindev-track-1.jsonl
```

The script verifies the source file's SHA-256 before selecting records from the manifest. Alternatively, obtain the project's private handoff and locate `04_数据与评分器/正式样本_含文本图像路径标注.json`:

```bash
python scripts/verify_results.py --gold /path/to/正式样本_含文本图像路径标注.json
```

On Windows, quote the path if it contains spaces. Expected output:

```text
Verified: 4800 predictions, 64 summary rows, 320 class rows; both sample variants. No API calls.
```

The script checks prediction counts and all saved metrics, including the official scorer's prediction-dependent normalization for multiple acceptable labels. This independently implemented check is not the official evaluation code. For the original scorer, obtain it from the official [NLPCC task repository](https://github.com/NLP2CT/NLPCC-2026-Task10-Science).

## Data and access

The underlying dataset and figure images belong to the task organizers or their sources; they are not included here. Official acquisition instructions and usage terms: [NLPCC Task 10](https://github.com/NLP2CT/NLPCC-2026-Task10-Science). The full local handoff also contains the 300-record gold JSON. Before publishing derived labels, predictions, audit content, model outputs, figures or original data, check the applicable dataset and model-provider terms; this draft has not completed a rights review. No API keys belong in this repository.

## Evaluation and limitations

- Track 1 uses sentence macro-F1 and paragraph exact match (PEM). `with_recovery` includes 150 records per group; `original_only` retains 144 natural and 145 enriched records with original valid predictions for all 16 conditions.
- Natural and enriched groups have different sampling distributions and must be reported separately. A saved 20-record development sample and the three prompt examples do not overlap the 300 target record IDs; other development activities and split-freeze timing have not been fully verified.
- 4,787 combinations were valid in the original workflow; 13 were recovered. Output caps, retries and effective prompt token budgets varied. Per-record bootstrap is not repeated-generation variance.
- The audit comprises 40 records/225 sentences; 56 were judged decidable. The user confirmed human review of the assisted judgments. The reviewer was not blinded and was a single person.
- Four models are separate conditions, not independent seeds of one model. We do not claim independent evidence retrieval, classifier fine-tuning, or Track 2 results.

Course: [Final Project Guide](https://nlp-course-cuhksz.github.io/final-project.html). We use the public data and Track 1 evaluation design from the original NLPCC organizers; please cite the original task when reusing the study.

