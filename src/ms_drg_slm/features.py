from __future__ import annotations

from .schemas import EncounterRecord


def encounter_to_features(encounter: EncounterRecord) -> dict[str, str | int]:
    features: dict[str, str | int] = {
        "age_bucket": _bucket_age(encounter.patient_age),
        "sex": encounter.sex,
        "discharge_status": encounter.discharge_status,
        "coder_status": encounter.coder_status,
        "principal_diagnosis": encounter.principal_diagnosis or "MISSING",
        "principal_procedure": encounter.principal_procedure or "NONE",
        "num_secondary_diagnoses": len(encounter.secondary_diagnoses),
        "num_secondary_procedures": len(encounter.secondary_procedures),
        "ms_drg_version": encounter.ms_drg_version or "UNKNOWN",
    }
    for code in encounter.secondary_diagnoses:
        features[f"dx:{code}"] = 1
    for code in encounter.secondary_procedures:
        features[f"px:{code}"] = 1
    return features


def _bucket_age(age: int) -> str:
    if age < 1:
        return "infant"
    if age < 18:
        return "child"
    if age < 45:
        return "adult_young"
    if age < 65:
        return "adult_mid"
    return "adult_old"
