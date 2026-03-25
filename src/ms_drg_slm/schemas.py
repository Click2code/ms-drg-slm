from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EncounterRecord:
    encounter_id: str
    patient_age: int
    sex: str
    discharge_status: str
    admit_date: str
    discharge_date: str
    principal_diagnosis: str
    secondary_diagnoses: list[str] = field(default_factory=list)
    principal_procedure: str = ""
    secondary_procedures: list[str] = field(default_factory=list)
    poa_flags: list[str] = field(default_factory=list)
    hospital_id: str = ""
    coder_status: str = "final"
    ms_drg_version: str | None = None
    teacher_mdc: str | None = None
    teacher_ms_drg: str | None = None
    cms_mce_return_code: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EncounterRecord":
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
