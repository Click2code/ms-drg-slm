from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from .features import encounter_to_features
from .io_utils import read_jsonl
from .schemas import EncounterRecord


def evaluate(model_path: str | Path, test_path: str | Path, output_path: str | Path, top_k: int = 3) -> dict:
    pipeline = joblib.load(model_path)
    rows = read_jsonl(test_path)
    total = 0
    exact = 0
    topk = 0
    per_mdc: dict[str, list[int]] = {}

    for raw in rows:
        encounter = EncounterRecord.from_dict(raw)
        features = encounter_to_features(encounter)
        probs = pipeline.predict_proba([features])[0]
        classes = list(pipeline.classes_)
        ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
        top = ranked[0][0]
        top_candidates = [label for label, _ in ranked[:top_k]]
        total += 1
        exact += int(top == encounter.teacher_ms_drg)
        topk += int(encounter.teacher_ms_drg in top_candidates)
        if encounter.teacher_mdc:
            bucket = per_mdc.setdefault(encounter.teacher_mdc, [0, 0])
            bucket[0] += int(top == encounter.teacher_ms_drg)
            bucket[1] += 1

    metrics = {
        "exact_match_accuracy": exact / total if total else 0.0,
        "top_k_accuracy": topk / total if total else 0.0,
        "num_examples": total,
        "per_mdc_accuracy": {mdc: hit / count for mdc, (hit, count) in per_mdc.items()},
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    evaluate(args.model, args.test, args.output, args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
