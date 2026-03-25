from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .dataset import generate_teacher_labels
from .evaluate import evaluate
from .export_slm import export_for_slm
from .inference import HybridInferenceEngine
from .schemas import EncounterRecord
from .split import time_order_split
from .train_baseline import train


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate-labels")
    generate.add_argument("--input", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--version-config", default="configs/ms_drg_versions.yaml")

    split_cmd = subparsers.add_parser("split")
    split_cmd.add_argument("--input", required=True)
    split_cmd.add_argument("--output-dir", required=True)

    train_cmd = subparsers.add_parser("train-baseline")
    train_cmd.add_argument("--train", required=True)
    train_cmd.add_argument("--valid", required=True)
    train_cmd.add_argument("--output-dir", required=True)

    eval_cmd = subparsers.add_parser("evaluate")
    eval_cmd.add_argument("--model", required=True)
    eval_cmd.add_argument("--test", required=True)
    eval_cmd.add_argument("--output", required=True)
    eval_cmd.add_argument("--top-k", type=int, default=3)

    export_cmd = subparsers.add_parser("export-slm")
    export_cmd.add_argument("--input", required=True)
    export_cmd.add_argument("--output", required=True)

    infer_cmd = subparsers.add_parser("infer")
    infer_cmd.add_argument("--model", required=True)
    infer_cmd.add_argument("--version-config", default="configs/ms_drg_versions.yaml")
    infer_cmd.add_argument("--encounter-json", required=True)

    args = parser.parse_args()

    if args.command == "generate-labels":
        generate_teacher_labels(args.input, args.output, args.version_config)
    elif args.command == "split":
        time_order_split(args.input, args.output_dir)
    elif args.command == "train-baseline":
        train(args.train, args.valid, args.output_dir)
    elif args.command == "evaluate":
        evaluate(args.model, args.test, args.output, args.top_k)
    elif args.command == "export-slm":
        export_for_slm(args.input, args.output)
    elif args.command == "infer":
        encounter = EncounterRecord.from_dict(json.loads(args.encounter_json))
        engine = HybridInferenceEngine(args.version_config, args.model)
        print(json.dumps(asdict(engine.infer(encounter)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
