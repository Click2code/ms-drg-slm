from __future__ import annotations

from pathlib import Path

from .io_utils import read_jsonl, write_jsonl
from .schemas import EncounterRecord


def build_prompt(encounter: EncounterRecord) -> str:
    return (
        "Predict the most likely CMS MS-DRG for this incomplete inpatient encounter. "
        "Return strict JSON with keys mdc, ms_drg, confidence, and rationale_short.\n"
        f"age={encounter.patient_age}, sex={encounter.sex}, discharge_status={encounter.discharge_status}, "
        f"principal_diagnosis={encounter.principal_diagnosis}, secondary_diagnoses={encounter.secondary_diagnoses}, "
        f"principal_procedure={encounter.principal_procedure}, secondary_procedures={encounter.secondary_procedures}, "
        f"version={encounter.ms_drg_version}"
    )


def export_for_slm(input_path: str | Path, output_path: str | Path) -> None:
    rows = []
    for raw in read_jsonl(input_path):
        encounter = EncounterRecord.from_dict(raw)
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": "You predict provisional MS-DRG values from structured encounter inputs."},
                    {"role": "user", "content": build_prompt(encounter)},
                    {
                        "role": "assistant",
                        "content": (
                            f'{{"mdc":"{encounter.teacher_mdc}","ms_drg":"{encounter.teacher_ms_drg}",'
                            '"confidence":1.0,"rationale_short":"Teacher label generated from CMS Grouper."}'
                        ),
                    },
                ]
            }
        )
    write_jsonl(output_path, rows)
