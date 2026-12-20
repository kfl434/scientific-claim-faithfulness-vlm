# Files and provenance

- `notebooks/CSC6052_D4_Final_Evaluation.ipynb`: user-provided executed notebook with saved outputs. It is a snapshot, not a complete chronological console transcript.
- `notebooks/CSC6052_D4_13_Incomplete_Recovery.ipynb`: executed recovery snapshot; its saved output records 9 valid and 4 unresolved at that moment. Later local parsing completed the remaining items.
- `data/sample_manifest.json`: 300 target record indexes (zero-based), grouping and few-shot example indexes; dataset SHA-256 in this file.
- `results/predictions_4800.csv.gz`: compressed predictions and provenance only; original sentences, figures, captions and labels are deliberately excluded. `sentence_count` and `predicted_labels_json` correspond to the original segmentation.
- `results/summary.csv` and `results/class_metrics.csv`: prior computed results for two sample variants.
- `results/human_audit_summary.csv`: aggregate comparisons against the human-reviewed audit; 40 records/225 sentences, 56 adjudicable, one non-blind reviewer.
- `scripts/verify_results.py`: independent offline metric implementation; uses labels from the local original handoff rather than shipping source text.

The private original handoff preserves the original request events, remediation events, source images, original labels, and the full 26,160-row per-sentence data. The notebooks alone do not document the final state. Request those materials from the project team and check permissions before redistribution. 4,787 original valid combinations plus 13 recovered: five whole-record retries, eight per-sentence fallback; eleven single-sentence outputs locally parsed after the original protocol.

## CLIP classifier, full-text run

The executed `notebooks/CSC6052_D4_Classifier_TextFix.ipynb` was supplied from the completed Colab run. `results/classifier/` contains the accompanying `text_fix_classifier_results_backup.zip`'s split, configuration, token coverage, training logs, comparison, four seed/group prediction files, and the two selected model weights under `weights/`. Optimizer/resumption checkpoints remain in the original private backup. No earlier classifier-run predictions are used here.

Evaluation uses the same 300 target IDs as `data/sample_manifest.json`, split into 150 natural and 150 enriched records; `classifier_split.json` also identifies the separate training and validation records. Prediction JSONs contain per-record labels and aggregate per-class metrics. Seed 2026 and 2027 predictions both collapse to `Supported`. `comparison.csv` embeds the original VLM results for side-by-side inspection; the authoritative original metrics remain in `results/summary.csv`.

The run uses original cached CLIP image features. It changes text preprocessing to 75-content-token chunks followed by mean pooling; no image tiling or OCR was added. The text fix records equal source and processed token counts, but does not imply cross-chunk reasoning. The CLIP encoders are frozen; projection matrices and a new linear classifier are trained. Exact model revision and settings are in `experiment_config.json`. Training logs show validation-based checkpoint selection.

### Classifier notebook prerequisites

The executed notebook expects `MyDrive/CSC6052_D4_Classifier_Baseline/input/` to contain `core.py`, `pipeline.py`, `sample_manifest.json`, `baseline_summary.csv` and `traindev-track-1.jsonl`. Copies of `core.py` and `pipeline.py` are in `scripts/classifier/`; the manifest is in `data/`. Copy `results/summary.csv` into the input directory under the name `baseline_summary.csv`: its SHA-256 matches the hash embedded in the notebook. The source task JSONL must come from the organizers. The notebook also expects the original `feature_cache.pt` in the baseline folder and pinned CLIP weights in its `hf_cache/`; these caches are not supplied by this repository. Use the original private project files, or regenerate equivalent caches using the original preparation workflow before running the TextFix notebook. The [CLI workflow](REPLAY.md) now reconstructs these inputs from the public images and pinned encoder independently of the historical Drive paths. The notebook writes new results under `MyDrive/CSC6052_D4_Classifier_TextFix/`.

The classifier backup is an output artifact, not the source corpus, and does not replace original data or the image-feature cache. Original source images and private event journals remain with the project team. Check applicable rights before redistribution.


## Published replay inputs

See [REPLAY.md](REPLAY.md) for the reduced review and usage traces, source hashes, request checks, and the final 2,000-draw analysis. Recomputed results go to build/ separately from the archived results.
