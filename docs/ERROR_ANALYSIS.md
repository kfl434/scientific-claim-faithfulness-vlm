# Error detection and per-class analysis

This analysis compares all four VLMs and four prompts, plus both seeds of the partially fine-tuned CLIP classifier. The natural and enriched groups share the same respective 150 evaluation records across conditions. The VLM results include 13 recovered combinations; classifier seeds are separate runs, not additional VLM combinations. This is a descriptive analysis of the existing predictions, with no additional API calls.

## Definitions and denominators

The binary analysis asks whether a sentence is **unsupported in any category**, separately from whether the predicted category is correct. A gold label set containing only `Supported` is a negative; a set with no `Supported` is a positive. A mixed set allowing both Supported and an unsupported label would be excluded as ambiguous; none occurs in these 1,635 evaluation sentences.

| Group | Records | Sentences | Supported only | Unsupported only | Mixed/excluded |
|---|---:|---:|---:|---:|---:|
| Natural | 150 | 775 | 733 | 42 | 0 |
| Enriched | 150 | 860 | 708 | 152 | 0 |

- **False alarm (FP):** Supported-only sentence predicted as any unsupported class. False-alarm rate uses the Supported-only count as its denominator.
- **Missed error (FN):** unsupported-only sentence predicted `Supported`. Miss rate uses the unsupported-only count as its denominator.
- **Detected error (TP):** unsupported-only sentence predicted as any unsupported class. It is further split into a correct type (prediction belongs to the acceptable gold set) and an incorrect type.

The per-class tables use the existing Track 1 scorer's prediction-dependent normalization for multiple acceptable labels: use the predicted label as gold if it is acceptable; otherwise use the first gold label. As a result, per-class gold support may differ between conditions. Per-class FP/FN are not the same as the binary counts above. For compatibility with the saved scorer, undefined per-class precision or recall is recorded as zero; it should not be interpreted as proof that predictions were made when the predicted count is zero.

## Complete results

- [Binary detection summary](../results/error_analysis/binary_error_summary.csv): 36 group-condition rows, with counts, denominators, false-alarm and miss rates, detection recall and precision, and correct versus incorrect error types.
- [Per-class metrics](../results/error_analysis/per_class_official_metrics.csv): 180 rows with per-class TP, FP, FN, precision, recall, F1, support and predicted count. Class metrics follow the official scoring convention above.
- [Prediction distributions](../results/error_analysis/prediction_distributions.csv): the five predicted class counts per group and condition.
- [Full Chinese report](ERROR_ANALYSIS_zh.md): all conditions shown as tables with interpretation and the same definitions.

## Main observations

**Qwen3.6: fewer false alarms, more misses.** For A → C, the natural group changes from 280 to 116 false alarms out of 733 Supported-only sentences, while misses increase from 18 to 21 out of 42 unsupported-only sentences. In the enriched group, false alarms change from 335 to 133 out of 708, while misses increase from 38 to 72 out of 152. The number detected as unsupported decreases from 114 to 80; correct error-type matches decrease from 79 to 68. The higher macro-F1 does not by itself mean more errors were detected.

**Effects vary by model.** In the enriched group, DeepSeek A → C changes false alarms from 318 to 138 and misses from 58 to 96. Kimi A → C changes false alarms from 211 to 188 and misses from 36 to 28. These are descriptive within-group observations; they do not establish a universal prompt effect or its mechanism.

**Low misses may come with many false alarms.** On the enriched group, Qwen3.8 + A misses 8 / 152 unsupported-only sentences but raises false alarms on 556 / 708 Supported-only sentences. Kimi + D misses 12 / 152 while raising 409 / 708 false alarms. Detection rates should be interpreted alongside the burden of false alarms.

**Detecting a problem is not the same as choosing the right type.** Qwen3.8 + A on the enriched group labels 144 / 152 unsupported-only sentences as some unsupported class: 90 match an acceptable error category and 54 do not. The remaining eight are binary misses.

**The classifier's zero false alarms are uninformative alone.** Both CLIP seeds predict Supported for every sentence: 0 / 733 false alarms and 42 / 42 misses in the natural group; 0 / 708 false alarms and 152 / 152 misses in the enriched group. It detects no unsupported-only sentence. This result characterizes this classifier configuration, not fine-tuning in general.

**A high aggregate score leaves category gaps.** Qwen3.6 + C has the highest VLM macro-F1 in both groups, yet `Scope Overgeneralization` F1 is zero in both: zero such predictions in the natural group and one incorrect prediction in the enriched group. Small class counts limit generalization.

## Reproduction and verification

Obtain `traindev-track-1.jsonl` from the [official task data](https://github.com/NLP2CT/NLPCC-2026-Task10-Science/tree/main/data), subject to its usage terms. Run from the repository root with Python 3.9+:

```bash
python scripts/analyze_error_taxonomy.py --dataset /path/to/traindev-track-1.jsonl --output-dir /path/to/new-analysis-output
```

The script verifies the dataset SHA-256 against the sample manifest, checks the 4,800 VLM records and four classifier group/seed files, and reconciles all 180 computed per-class rows against stored results. It produces the three CSV tables and a Chinese report; no API calls are made. Keep the output folder separate from the saved results if comparing files. The original text and image dataset are not redistributed here.

See [study results](RESULTS_ANALYSIS.md) and [provenance](PROVENANCE.md) for the broader design, recovery, human-review scope and limits.
