from __future__ import annotations

from pathlib import Path

from .grouper import CmsGrouperClient
from .io_utils import read_jsonl, write_jsonl
from .schemas import EncounterRecord


def generate_teacher_labels(
    input_path: str | Path,
    output_path: str | Path,
    version_config: str | Path,
) -> None:
    client = CmsGrouperClient(version_config)
    rows = []
    for raw in read_jsonl(input_path):
        encounter = EncounterRecord.from_dict(raw)
        grouped = client.group(encounter)
        encounter.ms_drg_version = grouped["version"]
        encounter.teacher_mdc = grouped["mdc"]
        encounter.teacher_ms_drg = grouped["ms_drg"]
        encounter.cms_mce_return_code = grouped["return_code"]
        rows.append(encounter.to_dict())
    write_jsonl(output_path, rows)
