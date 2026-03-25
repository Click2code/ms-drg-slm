# Hybrid MS-DRG inference API (mock Grouper + trained baseline).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/artifacts/models/baseline/model.joblib \
    VERSION_CONFIG=/app/configs/ms_drg_versions.yaml

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY data/contracts ./data/contracts

RUN pip install --upgrade pip \
    && pip install -e ".[api]" \
    && mkdir -p artifacts/datasets/splits artifacts/models/baseline \
    && python -m ms_drg_slm.cli generate-labels \
        --input data/contracts/sample_encounters.jsonl \
        --output artifacts/datasets/labeled.jsonl \
    && python -m ms_drg_slm.cli split \
        --input artifacts/datasets/labeled.jsonl \
        --output-dir artifacts/datasets/splits \
    && python -m ms_drg_slm.cli train-baseline \
        --train artifacts/datasets/splits/train.jsonl \
        --valid artifacts/datasets/splits/valid.jsonl \
        --output-dir artifacts/models/baseline

EXPOSE 8000

CMD ["sh", "-c", "exec ms-drg-api"]
