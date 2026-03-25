from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from .features import encounter_to_features
from .io_utils import read_jsonl
from .schemas import EncounterRecord


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("vectorizer", DictVectorizer(sparse=True)),
            ("model", LogisticRegression(max_iter=2000)),
        ]
    )


def load_xy(path: str | Path) -> tuple[list[dict], list[str]]:
    x_rows: list[dict] = []
    y_rows: list[str] = []
    for raw in read_jsonl(path):
        encounter = EncounterRecord.from_dict(raw)
        if not encounter.teacher_ms_drg:
            raise ValueError(f"Missing teacher_ms_drg in {encounter.encounter_id}")
        x_rows.append(encounter_to_features(encounter))
        y_rows.append(encounter.teacher_ms_drg)
    return x_rows, y_rows


def train(train_path: str | Path, valid_path: str | Path, output_dir: str | Path) -> dict:
    x_train, y_train = load_xy(train_path)
    x_valid, y_valid = load_xy(valid_path)
    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_valid)
    accuracy = accuracy_score(y_valid, predictions)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    model_path = output_root / "model.joblib"
    metrics_path = output_root / "metrics.json"
    joblib.dump(pipeline, model_path)
    metrics = {"validation_exact_match_accuracy": accuracy}
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    train(args.train, args.valid, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
