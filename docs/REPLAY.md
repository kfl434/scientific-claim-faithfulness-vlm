# Reproduction guide

Run commands at the repository root with Python 3.12 in an isolated environment. Keep local/ private. Use a clean checkout with unchanged line endings. Only run notebooks and model caches you trust.

## 1. Select the inputs

Install the analysis dependency with `python -m pip install -r requirements.txt`. The offline checks need only NumPy and the official JSONL. To obtain that file from the organizers, use:

```bash
python scripts/prepare_evaluation_data.py --download
python scripts/reproduce.py
python scripts/test_replay.py
```

For full input validation, including the scorer and the 128 MB figure archive:

```bash
python scripts/prepare_evaluation_data.py --download --full
python scripts/check_inputs.py
python scripts/reproduce.py
python scripts/test_replay.py
```

Only the download step contacts the source host. No model service or GPU is used by these commands. Follow the [organizers' terms](https://github.com/NLP2CT/NLPCC-2026-Task10-Science). If downloads are unavailable, use the [pinned source tree](https://github.com/NLP2CT/NLPCC-2026-Task10-Science/tree/79246231d1d7463424634ac3629c2dc56ae64de8). Copy data/traindev-track-1.jsonl, data/images.zip (actual Git LFS object) and offline_eval/evaluate.py into local/, renaming evaluate.py to official_evaluate.py. Omit --download. The builder verifies all checksums and normalizes scorer line endings to the historical copy. Keep JSONL bytes unchanged.

## 2. Trace a result

| Output under build/ | Input and computation |
|---|---|
| main_table.csv | 32 VLM and four CLIP rows from saved labels. If the pinned scorer is present, compare all 36 rows against it. Separate Macro-F1 and PEM. |
| prompt_means.csv | Average full precision scores across the four models, then round for presentation. C enriched 0.401490 (0.401), D enriched 0.329491 (0.329). |
| bootstrap.csv | For each model, B/C/D minus A. Seed 20261110, NumPy default_rng, natural then enriched in manifest order. Draw 2,000 paired samples of 150 records with replacement per group. Sum per-record confusion counts before computing five-class Macro-F1. Use 2.5 and 97.5 percentiles. |
| binary_error_summary.csv, per_class_official_metrics.csv, prediction_distributions.csv | Rebuilt and checked against the three published CSVs. |
| human_audit_summary.csv | Recompute the 16 reviewer comparisons and compare every field to the published table. |
| operations.csv, cost.json | Reconstruct final-cell tokens, latency, format compliance, truncations, cap counts and estimated cost. |
| heatmap.svg, classes.svg, audit.svg | Regenerated vector comparisons of Macro-F1, Qwen3.6 A/C per-class F1 and audit agreement. Layout differs from presentation artwork. |

For the final Qwen3.6 C minus A contrast expect +0.126 [0.043, 0.194] and +0.131 [0.067, 0.192]. The historical notebook's 200-draw exploratory output predates the final paired analysis. Each group has its own distribution. Do not pool them.

The fixed sample is drawn from public training-development data. It is disjoint from classifier training and validation. Prior exposure during development cannot be ruled out. The 4,787 original cells and 13 recoveries are identified in the compressed predictions. Five recoveries used whole records and eight used individual sentences. The archived recovery notebook predates final local parsing. The released labels are the final analysis input.

## 3. What the public traces contain

- data/review.csv records the 40 reviewed records, zero-based source IDs and one-based sentence positions. Blank means undecidable (169 of 225). Of 56 definite judgments, 47 were Supported, eight Contradiction and one causal. Seven disagree with the official acceptable set. One reviewer confirmed the AI-assisted pass. No free-text notes or source sentences are included.
- data/usage.csv has one row per recorded attempt with usage. P = preflight, F = formal, R = recovery. Key by phase, model, prompt, record, sentence (-1 for whole records, otherwise zero-based) and attempt. keep marks a successful retained response. cap 0 means unavailable. ms is elapsed time rounded to milliseconds. compliant and truncated are recorded flags. The historical cost includes all usage-bearing attempts, including preflight and failed formats. Input/output prices in CNY per million are in reproduce.py. No billing claim is made.
- For each prompt, use 1,200 final cells, exclude preflight, sum successful subcalls per cell and require all retained subcalls to comply. Count truncations across distinct formal and recovery attempts. Expected output tokens A/B/C/D are 130/132/24/407. Estimated total is CNY 42.7477112. These data support reaggregation, not re-parsing private raw model output.
- data/forecast.json stores earlier usage statistics for the notebook budget forecast only. data/protocol.json supplies prompt settings. The original A/C system text is assigned inside the notebook. data/request_checks.json supplies one historical payload digest per model and prompt. check_inputs.py runs only setup cells, validates the complete manifest and compares the assembled requests at the recorded caps.

## 4. Optional fresh VLM run (paid, outside offline verification)

The full builder emits local/Final_Evaluation.ipynb and local/CSC6052_D4_Final_Evaluation_Data.zip as a pair. Open that generated notebook in Colab. Authorize Drive and upload its matching bundle. Use an empty MyDrive/CSC6052_D4_Public_Replay folder for a fresh run. Keep the same folder for resume. The public bundle omits private development audit files and receives its own checksum. Do not mix it with archived notebooks or journals.

Inspect the budget and model availability before enabling ALLOW_PAID_CALLS in the generated copy. Only an explicitly enabled run should receive a SiliconFlow key through the runtime prompt. Model IDs and prices reflect November 9–10, 2026. Remote weights may change. New runs can have different failures, latency and predictions. The recovery snapshot targets specific historical failures and must not be applied to a different study.

## 5. Optional CLIP workflow

With the full inputs above, the following default command validates the split, archive integrity, image names and all 17,102 text inputs without importing Torch or loading models.

```bash
python scripts/classifier/prepare_features.py
```

For actual features, use a separate environment with requirements-clip.txt. Allow access to the pinned openai/clip-vit-base-patch32 revision on first use. The first command caches frozen image features, then processes all text in 75-token chunks. The second evaluates the two saved heads and compares every prediction with the saved labels.

```bash
python -m pip install -r requirements-clip.txt
python scripts/classifier/prepare_features.py --mode features
python scripts/classifier/prepare_features.py --mode evaluate
```

For a separate experiment only, the explicit command `python scripts/classifier/prepare_features.py --mode train` runs the archived training function for both seeds, using validation Macro-F1 selection. Outputs and resume files go under local/clip/training/. Use only locally created caches. Never replace results/ with a fresh run. The CLI bypasses historical Drive paths. The original T4 notebook reported PyTorch 2.14.1+cu130 and Transformers 4.46.3. The optional environment is a proposed compatible setup. GPU execution, exact retraining equality and remote inference have not been validated in this offline pass.

## Verification scope

The reference check used Python 3.12.14, NumPy 2.3.5 and local copies matching the upstream dataset, scorer and image hashes. It covered saved results, official scoring, reviewer summaries, replayed costs, the data preparation path and request assembly. It used no inference or training. New data downloads, GPU computations and external services depend on the execution environment.
