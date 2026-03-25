from __future__ import annotations

from pathlib import Path

from .io_utils import read_jsonl, write_jsonl


def time_order_split(
    input_path: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.7,
    valid_ratio: float = 0.15,
) -> None:
    rows = sorted(read_jsonl(input_path), key=lambda row: (row["discharge_date"], row["encounter_id"]))
    total = len(rows)
    if total < 3:
        raise ValueError("Need at least 3 rows to create train, validation, and test splits")
    train_end = max(1, int(total * train_ratio))
    valid_count = max(1, int(total * valid_ratio))
    if train_end + valid_count >= total:
        valid_count = 1
        train_end = total - 2
    valid_end = train_end + valid_count
    output_root = Path(output_dir)
    write_jsonl(output_root / "train.jsonl", rows[:train_end])
    write_jsonl(output_root / "valid.jsonl", rows[train_end:valid_end])
    write_jsonl(output_root / "test.jsonl", rows[valid_end:])
