# MS-DRG Hybrid Prediction System

This repository implements a practical, low-cost workflow for MS-DRG prediction where the CMS MS-DRG Grouper remains the source of truth.

The project is intentionally split into two paths:

- Deterministic path: final coded encounter -> CMS Grouper -> final MS-DRG
- Probabilistic path: incomplete encounter -> baseline classifier or optional SLM -> top-k provisional DRG candidates with abstention

## Project layout

- `configs/`: versioning and training configs
- `data/contracts/`: sample schemas
- `docs/`: architecture, execution, and governance notes
- `src/ms_drg_slm/`: implementation

## Quick start

1. Create a virtual environment and install dependencies.
2. Configure `configs/ms_drg_versions.yaml`.
3. Point the Grouper wrapper to the official CMS Grouper binaries.
4. Generate labels with the Grouper.
5. Train the baseline classifier.
6. Evaluate against held-out encounters.
7. Use the hybrid inference path for provisional prediction only.

## Recommended install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Baseline training

```bash
python -m ms_drg_slm.cli generate-labels \
  --input data/contracts/sample_encounters.jsonl \
  --output artifacts/datasets/labeled.jsonl

python -m ms_drg_slm.cli split \
  --input artifacts/datasets/labeled.jsonl \
  --output-dir artifacts/datasets/splits

python -m ms_drg_slm.cli train-baseline \
  --train artifacts/datasets/splits/train.jsonl \
  --valid artifacts/datasets/splits/valid.jsonl \
  --output-dir artifacts/models/baseline

python -m ms_drg_slm.cli evaluate \
  --model artifacts/models/baseline/model.joblib \
  --test artifacts/datasets/splits/test.jsonl \
  --output artifacts/evals/baseline_metrics.json
```

## Optional SLM tuning

```bash
python -m ms_drg_slm.cli export-slm \
  --input artifacts/datasets/labeled.jsonl \
  --output artifacts/datasets/slm_train.jsonl

python -m ms_drg_slm.train_slm \
  --config configs/slm_phi4mini_qlora.yaml
```

## Current status

This scaffold is production-oriented but not self-sufficient until you provide:

- the official CMS Grouper runtime or wrapper command
- real encounter data
- version manifests for your deployed Grouper releases
