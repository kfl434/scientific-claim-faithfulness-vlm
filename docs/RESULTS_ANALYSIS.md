# Results analysis: prompted VLMs and a fine-tuned classifier

This document explains findings from the completed Track 1 evaluation. Results are relative to the dataset's labels and scoring rules, not an independent determination of scientific truth. The VLM evaluation comprises 300 records, four models and four prompt conditions, yielding 4,800 record-level combinations and 26,160 sentence predictions. Thirteen combinations were recovered after the original workflow; see [provenance](PROVENANCE.md).

For complete false-alarm, missed-error and per-class statistics across the VLM conditions and both classifier seeds, including the A-to-C detection trade-off, see [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).

The 300 records include a **natural group** (150 records, 775 sentences) and an **enriched group** (150 records, 860 sentences). The enriched group was intentionally sampled to include records with non-Supported labels. These groups have different distributions, so their scores should be reported separately and should not be interpreted as estimates of real-world error prevalence.

## Prompted VLM results

Each cell gives **natural / enriched sentence macro-F1**, with all recovered combinations included. The best value in each group is in bold. A is direct prompting, B adds category-boundary guidance, C supplies three labeled multimodal examples, and D asks for evidence observation before labeling.

| Model | A: direct | B: boundaries | C: three examples | D: evidence first |
|---|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash | 0.302 / 0.335 | 0.287 / 0.383 | 0.291 / 0.383 | 0.199 / 0.350 |
| Qwen3.8-27B | 0.185 / 0.261 | 0.218 / 0.330 | 0.233 / 0.336 | 0.162 / 0.301 |
| Qwen3.6-35B-A3B | 0.243 / 0.331 | 0.322 / 0.362 | **0.368 / 0.462** | 0.219 / 0.310 |
| Kimi-K2.6 | 0.295 / 0.414 | 0.318 / 0.434 | 0.324 / 0.426 | 0.208 / 0.357 |

Source: [comparison.csv](../results/classifier/comparison.csv) and [summary.csv](../results/summary.csv), `with_recovery` rows. Numbers above are rounded to three decimals.

- **A provides a baseline.** Additional instruction is not universally beneficial: DeepSeek's natural-group A score of 0.302 exceeds its B and C scores.
- **B helps in most observed comparisons.** It exceeds A for three of four models on natural records and all four on enriched records. This is a descriptive count over these selected models, not evidence of a universal improvement.
- **C gives the strongest overall observed result.** Qwen3.6 + C scores 0.368 and 0.462, versus the same model's direct scores of 0.243 and 0.331. The improvement is not universal: DeepSeek's natural-group C score is below A.
- **D does not consistently improve labeling.** D is below C for every model in both groups. Relative to A, D is lower for all four models in the natural group and higher for two models in the enriched group. D processes supplied evidence; there is no separate evidence-span retrieval stage, and the generated evidence explanations were not independently verified.

The arithmetic mean across the four selected models is 0.256 / 0.335 for A, 0.286 / 0.377 for B, 0.304 / 0.402 for C, and 0.197 / 0.330 for D, respectively, natural / enriched. These means describe the four model conditions in this study; they are not population estimates or repeated-generation trials.

### What the best aggregate result misses

For Qwen3.6 + C, `Scope Overgeneralization` F1 is **0.000 in both groups**. Its `Contradiction` F1 is 0.545 natural and 0.625 enriched, while `Supported` F1 is 0.900 and 0.849. Thus, the highest overall macro-F1 still leaves a specific failure mode: detecting when a claim extends beyond the scope of the supplied evidence. See [class_metrics.csv](../results/class_metrics.csv); the official scoring normalization accounts for multiple acceptable labels, so class supports can depend on predictions.

## CLIP classifier comparison

The classifier is a supervised baseline using pretrained CLIP with frozen text and vision encoders. Projection matrices and a new classification head are trained; long text is encoded in chunks and pooled, and cached CLIP features represent the source images. It is evaluated on the same 300 records as the VLMs, with two training seeds.

| Method | Natural macro-F1 | Natural PEM | Enriched macro-F1 | Enriched PEM |
|---|---:|---:|---:|---:|
| CLIP, seed 2026 | 0.194 | 0.720 | 0.181 | 0.000 |
| CLIP, seed 2027 | 0.194 | 0.720 | 0.181 | 0.000 |
| Qwen3.6 + C | 0.368 | 0.467 | 0.462 | 0.247 |

Both classifier seeds predict `Supported` for **all 1,635 sentences**: 775 natural and 860 enriched. The classifier therefore detects none of the other four classes. The natural group contains many Supported sentences, so predicting Supported everywhere can yield a high natural paragraph exact match (PEM); it does not demonstrate error-detection ability. Its enriched PEM of 0.000 illustrates why PEM, macro-F1, per-class scores and prediction counts should be read together. The full [classifier predictions](../results/classifier/) and [training configuration](../results/classifier/experiment_config.json) substantiate this result.

The comparison is between whole systems. The VLMs and classifier differ in architecture, training, visual preprocessing and input handling; prompt C additionally receives examples. The two classifier seeds are not repeated VLM generations. The result does not isolate fine-tuning as a causal variable, identify the sole cause of classifier collapse, or prove that every fine-tuned classifier would behave the same way.

## Human-reviewed sample and a case

A single reviewer confirmed judgments for a 40-record sample comprising 225 dataset-segmented sentences. Of these, 56 sentences had a decisive review label and 169 were marked undecidable; undecidable sentences are not counted as matches or mismatches. The review was not blinded, and the 56 sentences are not an independently sampled test set. The 56 include 47 Supported, eight Contradiction and one Unsupported Causal Mechanistic labels. The [human-audit summary](../results/human_audit_summary.csv) reports agreement with the reviewed labels, which is different from official-label macro-F1.

| Condition | Matches against review | Supported matches | Contradiction matches |
|---|---:|---:|---:|
| Always predict Supported | 47 / 56 | 47 / 47 | 0 / 8 |
| Qwen3.6 + C | 49 / 56 | 47 / 47 | 2 / 8 |
| Qwen3.8 + D | 43 / 56 | 36 / 47 | 7 / 8 |

The always-Supported row is a calculated comparison for this review sample. Qwen3.6 + C has the most overall matches among the 16 VLM conditions, while Qwen3.8 + D matches more of the eight reviewed contradictions but fewer Supported sentences. The sample illustrates a detection/false-alarm trade-off; eight contradictions are too few to establish a general recall ranking.

**Example: percentage versus percentage points (record 656, sentence 3).** The supplied table reports 84.9 without pretraining and 88.1 with pretraining; the claim says the improvement is 3.7%. The arithmetic difference is 3.2 percentage points; the relative increase over 84.9 is approximately 3.77%. The human review and dataset labels differ for this sentence. Whether 3.7% is explained by the intended convention or unreported precision requires checking the original paper; this case does not establish that either label is wrong. It illustrates why the interpretation of numerical claims and available context matters.

## Interpretation and limits

The study demonstrates measurable differences among selected models and prompts on the selected records, and the three-example setting performs well overall in this experiment. The classifier result is informative because it exposes a failure that PEM alone can conceal. Neither finding establishes reliable scientific fact-checking in general. Model APIs are not weight-pinned; the VLM sample includes recovered requests and no repeated generations; the human review is small and non-blind; and the dataset's source images and original audit materials are not bundled here. Classifier full-token processing does not guarantee comprehension or cross-chunk reasoning.

For the experimental setup and file map see the [README](../README.md); for data lineage, access and recovery see [PROVENANCE.md](PROVENANCE.md).
