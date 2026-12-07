# Files and provenance

- `notebooks/CSC6052_D4_Final_Evaluation.ipynb`: user-provided executed notebook with saved outputs. It is a snapshot, not a complete chronological console transcript.
- `notebooks/CSC6052_D4_13_Incomplete_Recovery.ipynb`: executed recovery snapshot; its saved output records 9 valid and 4 unresolved at that moment. Later local parsing completed the remaining items.
- `data/sample_manifest.json`: 300 target record indexes (zero-based), grouping and few-shot example indexes; dataset SHA-256 in this file.
- `results/predictions_4800.csv.gz`: compressed predictions and provenance only; original sentences, figures, captions and labels are deliberately excluded. `sentence_count` and `predicted_labels_json` correspond to the original segmentation.
- `results/summary.csv` and `results/class_metrics.csv`: prior computed results for two sample variants.
- `results/human_audit_summary.csv`: aggregate comparisons against the human-reviewed audit; 40 records/225 sentences, 56 adjudicable, one non-blind reviewer.
- `scripts/verify_results.py`: independent offline metric implementation; uses labels from the local original handoff rather than shipping source text.

The private original handoff preserves the original request events, remediation events, source images, original labels, and the full 26,160-row per-sentence data. The notebooks alone do not document the final state. Request those materials from the project team and check permissions before redistribution. 4,787 original valid combinations plus 13 recovered: five whole-record retries, eight per-sentence fallback; eleven single-sentence outputs locally parsed after the original protocol.
