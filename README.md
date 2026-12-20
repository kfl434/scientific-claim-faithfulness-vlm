# Scientific Claim Faithfulness: Vision–Language Models and a Fine-Tuned Classifier

**CSC6052 Final Project · D4 · NLPCC 2026 Shared Task 10, Track 1**

Can a system determine whether sentences in a scientific paper are supported by their accompanying figures and tables? This project compares **four vision–language models (VLMs) under four prompting strategies**, then adds a **partially fine-tuned CLIP-based classifier** as a distinct supervised baseline. The comparison uses the same selected evaluation records and Track 1 metrics.

## Reproduce the main findings

With Python 3.12, run these commands at the repository root. The download step obtains the public Task 10 JSONL. The analysis runs offline using saved predictions, without API credentials, training or GPU inference.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_evaluation_data.py --download
python scripts/reproduce.py
python scripts/test_replay.py
```

**Expected result.** Prompt C has the highest four-model mean Macro-F1 (0.304 natural, 0.401 enriched). For Qwen3.6, C reduces enriched false alarms from 335 to 133 while increasing misses from 38 to 72. D averages 407 output tokens per final cell. Read the regenerated tables and SVG charts under `build/`.

[Full instructions and verification boundaries](docs/REPLAY.md) cover local input files, the official scorer, prompt assembly, optional CLIP feature preparation and separate fresh runs.

## Research motivation

Scientific prose can state conclusions that go beyond the evidence presented in a figure or table. Checking each claim against visual evidence is time-consuming. We investigate whether model choice and prompting strategy change judgments on the same scientific examples, and how a supervised classifier compares with prompted VLMs. The results describe this dataset and experiment; they do not establish general-purpose scientific reliability.

## Study at a glance

```mermaid
flowchart TD
    A[Track 1 source records: sentences, figures, captions and labels] --> B[Fixed evaluation manifest: 300 records]
    B --> C[4 VLMs × 4 prompts × 300 records]
    C --> D[4,800 record predictions]
    D --> E[Track 1 metrics and human-reviewed audit]
    A --> F[Separate classifier training and validation split]
    B --> G[Same 300 evaluation records]
    F --> H[CLIP features + trained projections and classification head]
    G --> H
    H --> I[2 seeds: classifier predictions and metrics]
    E --> J[Model and method comparison]
    I --> J
```

### Evaluation data and task

- **300 records:** 150 natural and 150 enriched records, analyzed separately because their sampling distributions differ. The 4,800 combinations contain 26,160 sentence-level predictions across the 16 VLM conditions.
- **Labels:** `Supported`, `Unsupported Causal Mechanistic`, `Unsupported Entity`, `Scope Overgeneralization`, and `Contradiction`.
- **Metrics:** sentence macro-F1 averages class-level F1; paragraph exact match (PEM) requires every sentence label in a record to match the scoring rule. The task supports multiple acceptable labels; see the verification script for normalization details.
- A 40-record, 225-sentence human review included 56 sentences judged decidable. The review was completed by one person, without blinding. Its scope is a quality check, not an independently annotated replacement test set.

### 1. Prompted VLM experiment

Each model receives the same evaluation records and each prompt condition, using the SiliconFlow API. The experiment runs in Google Colab, saves progress to Google Drive, and can resume from persisted records. Exact API model identifiers were recorded; provider-side model weights are not pinned.

| Model identifier | Short name |
|---|---|
| `deepseek-ai/DeepSeek-V4.1-Flash` | DeepSeek |
| `Qwen/Qwen3.8-27B` | Qwen3.8 |
| `Qwen/Qwen3.6-35B-A3B` | Qwen3.6 |
| `Pro/moonshotai/Kimi-K2.6` | Kimi |

| Prompt condition | Main instruction |
|---|---|
| `A_direct` | Zero-shot task and label definitions; return structured predictions. |
| `B_boundaries` | Zero-shot with additional category-boundary guidance. |
| `C_fewshot` | Three labeled multimodal examples before the target. |
| `D_evidence` | Observe the supplied evidence before assigning labels. This is **not** a separate evidence-span retrieval system. |

Of the 4,800 final combinations, 4,787 were valid in the original workflow and 13 were recovered using the documented recovery procedures. Retry, output-budget and fallback differences mean that the final set is not 4,800 identical first-attempt API calls. See [provenance](docs/PROVENANCE.md).

### 2. Fine-tuned classifier baseline

The additional classifier uses `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. CLIP's pretrained text and vision encoders are frozen; the text/vision projection matrices and a new classification layer are trained using the training split. The model uses claim text, captions and paragraph context, plus cached features from the same source figures. The image preprocessing is the original CLIP processing; no OCR, new tiling, or new image handling was introduced by the text fix.

Long text is split into chunks of at most 75 content tokens, encoded and mean-pooled. The saved feature audit records 5,616,296 source tokens and the same number processed, with zero omitted by that preprocessing step. This is token coverage, not proof that all details were understood; pooling also loses cross-chunk attention. Training uses seeds 2026 and 2027, five epochs, batch size 64, learning rate 0.0001, partial-label likelihood, and validation macro-F1 for checkpoint selection. The test records and group membership are aligned with the VLM evaluation; the training/validation split is documented in the classifier split file.

**Input and training differ between the approaches.** This is a comparison of complete systems, not a controlled test of fine-tuning alone. The VLMs process the provided images through their APIs; the classifier uses CLIP image features. Few-shot examples are used only in prompt C. The two classifier seeds are not VLM generation repeats.

## What the results show

| Condition | Natural macro-F1 | Enriched macro-F1 | Interpretation |
|---|---:|---:|---|
| Qwen3.6, A direct | 0.243 | 0.331 | Direct-prompt reference. |
| Qwen3.6, C few-shot | 0.368 | 0.462 | Higher than A for this model in both groups. |
| CLIP classifier, either seed | 0.194 | 0.181 | Both seeds predicted `Supported` for every evaluation sentence. |

**Main findings on this evaluation:**

1. **Prompting matters, but its effect depends on the model.** Qwen3.6 with three examples achieves the highest macro-F1 among the 16 VLM conditions in each group: 0.368 natural and 0.462 enriched, versus 0.243 and 0.331 with direct prompting. The three-example prompt does not improve every model in both groups: DeepSeek's natural score falls from 0.302 to 0.291. The category-boundary prompt exceeds direct prompting in three of four models on the natural group and all four on the enriched group.
2. **Asking for evidence first did not reliably improve classification.** Evidence-first scores were below each model's three-example score in both groups; compared with direct prompting, the direction varied in the enriched group. This condition analyzes supplied evidence and does not independently retrieve evidence spans.
3. **The classifier collapsed to one label.** Both classifier seeds predicted `Supported` for all 1,635 evaluation sentences; they did not distinguish the four unsupported categories. This is a negative result for this classifier configuration, not a finding that fine-tuning cannot work.
4. **A high PEM can hide failure on minority classes.** The all-Supported classifier reaches natural-group PEM **0.720**, but enriched-group PEM **0.000**. Report sentence macro-F1, per-class results and prediction distributions alongside PEM; the two groups were sampled differently and must be interpreted separately.
5. **The best overall condition still misses a category.** Qwen3.6 with three examples has F1 **0.000** for `Scope Overgeneralization` in each group, despite leading both groups on macro-F1. A high aggregate score alone does not establish reliable error detection.
6. **Fewer false alarms can accompany more missed errors.** For Qwen3.6, A → C changes natural-group false alarms from **280 to 116 / 733** and missed errors from **18 to 21 / 42**. In the enriched group, false alarms change from **335 to 133 / 708**, while misses increase from **38 to 72 / 152**. These are descriptive comparisons on the same sentences; the direction varies by model. Binary error detection and correct identification of the error type are distinct outcomes.

The [full results analysis](docs/RESULTS_ANALYSIS.md) explains the study and human-reviewed sample. The [error analysis](docs/ERROR_ANALYSIS.md) defines the false-alarm/miss denominators and provides complete per-condition comparisons; a [Chinese version](docs/ERROR_ANALYSIS_zh.md) contains the full tables. Exact values are available in [binary detection results](results/error_analysis/binary_error_summary.csv), [per-class metrics](results/error_analysis/per_class_official_metrics.csv), [classifier comparison](results/classifier/comparison.csv), and [VLM summary](results/summary.csv).

## File map and traceability

| Path | Role |
|---|---|
| [`notebooks/CSC6052_D4_Final_Evaluation.ipynb`](notebooks/CSC6052_D4_Final_Evaluation.ipynb) | Executed VLM evaluation notebook snapshot, with saved outputs. |
| [`notebooks/CSC6052_D4_13_Incomplete_Recovery.ipynb`](notebooks/CSC6052_D4_13_Incomplete_Recovery.ipynb) | Executed recovery snapshot; later local parsing completed the remaining outcomes. |
| [`notebooks/CSC6052_D4_Classifier_TextFix.ipynb`](notebooks/CSC6052_D4_Classifier_TextFix.ipynb) | User-provided executed classifier notebook snapshot, including the text-coverage fix. |
| [`scripts/classifier/`](scripts/classifier/) | Classifier data/scoring, training and full-text feature code required by the notebook. |
| [`data/sample_manifest.json`](data/sample_manifest.json) | Evaluation IDs, groups, few-shot example IDs and source-dataset hash. |
| [`results/predictions_4800.csv.gz`](results/predictions_4800.csv.gz) | VLM predictions and provenance without source text or images. |
| [`results/summary.csv`](results/summary.csv), [`results/class_metrics.csv`](results/class_metrics.csv) | VLM aggregate and per-class results, including original-only and recovered variants. |
| [`results/human_audit_summary.csv`](results/human_audit_summary.csv) | Aggregate comparison against the human-reviewed sample. |
| [`results/classifier/`](results/classifier/) | Classifier split, config, text coverage, epoch logs, per-record predictions, per-class metrics and comparison. |
| [`results/classifier/weights/`](results/classifier/weights/) | Validation-selected classifier model weights for both seeds. Original optimizer checkpoints remain in the private backup. |
| [`scripts/verify_results.py`](scripts/verify_results.py) | Offline verification of the saved VLM metrics. |
| [`docs/PROVENANCE.md`](docs/PROVENANCE.md) | Data lineage, recovery, classifier prerequisites and access limitations. |
| [`docs/RESULTS_ANALYSIS.md`](docs/RESULTS_ANALYSIS.md) | Prompt-by-prompt comparison, classifier findings, human-review evidence and interpretation. |
| [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md), [`docs/ERROR_ANALYSIS_zh.md`](docs/ERROR_ANALYSIS_zh.md) | Error-detection definitions, complete grouped comparison and limitations; English and Chinese versions. |
| [`results/error_analysis/`](results/error_analysis/) | Binary false-alarm/miss counts, official-convention per-class metrics and prediction distributions for all conditions. |
| [`scripts/analyze_error_taxonomy.py`](scripts/analyze_error_taxonomy.py) | Recomputes the error analysis from the verified original dataset and saved predictions. |

## Reproduce and verify

**Recompute VLM metrics without making API calls:** obtain `traindev-track-1.jsonl` from the [official task data directory](https://github.com/NLP2CT/NLPCC-2026-Task10-Science/tree/main/data), subject to its terms. With Python 3.9+:

```bash
python scripts/verify_results.py --dataset /path/to/traindev-track-1.jsonl
```

The verifier checks the source hash and saved 4,800 predictions, 64 summary rows and 320 class rows. It is an independent implementation, not the official scorer. The original scorer is in the [task repository](https://github.com/NLP2CT/NLPCC-2026-Task10-Science).

To reproduce the false-alarm, miss and class tables without API calls, using the same verified dataset:

```bash
python scripts/analyze_error_taxonomy.py --dataset /path/to/traindev-track-1.jsonl --output-dir /path/to/new-analysis-output
```

**Full input check.** Run `python scripts/prepare_evaluation_data.py --download --full`, then `python scripts/check_inputs.py` and `python scripts/reproduce.py`. This also checks the CLIP inputs, 16 request fingerprints and 36 official scoring rows.

**Fresh execution.** Follow the [replay guide](docs/REPLAY.md). Use the generated VLM notebook and matching package or the classifier CLI. The notebooks under notebooks/ preserve the historical execution outputs. Model calls and training are separate, optional operations.

## Limitations and responsible reuse

- Natural and enriched groups must not be pooled without explaining their distinct sampling. The 300 evaluation IDs do not overlap the saved 20-record development sample and three few-shot examples; the full history of development and split-freeze timing has not been independently established.
- The human review is small, single-reviewer and non-blind; it does not prove correctness across the full dataset.
- VLM recovery altered the execution path for 13 combinations; external APIs and hardware introduce reproducibility constraints.
- Classifier feature coverage is not semantic comprehension; frozen CLIP encoders and image resizing may limit visual reasoning. Two seeds collapsed to one class.
- We do not claim independent evidence retrieval or Track 2 results. Whether partial fine-tuning and the supplied-evidence prompt satisfy a particular course interpretation should be confirmed with the teaching team.
- The source dataset and figures are not redistributed here. Obtain them from the organizers and check their terms; verify permissions before redistributing source materials, derived annotations or model outputs. Never commit API keys.

Project requirements: [CSC6052 final project](https://nlp-course-cuhksz.github.io/final-project.html). Source data and evaluation: [NLPCC 2026 Task 10](https://github.com/NLP2CT/NLPCC-2026-Task10-Science).
