from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib

from .features import encounter_to_features
from .grouper import CmsGrouperClient
from .schemas import EncounterRecord


@dataclass
class InferenceDecision:
    mode: str
    predictions: list[dict]
    reason: str


class HybridInferenceEngine:
    def __init__(
        self,
        version_config: str | Path,
        model_path: str | Path,
        min_confidence_to_emit: float = 0.60,
        top_k: int = 3,
    ) -> None:
        self.grouper = CmsGrouperClient(version_config)
        self.model = joblib.load(model_path)
        self.min_confidence_to_emit = min_confidence_to_emit
        self.top_k = top_k

    def infer(self, encounter: EncounterRecord) -> InferenceDecision:
        if _is_complete_for_grouping(encounter):
            grouped = self.grouper.group(encounter)
            return InferenceDecision(
                mode="grouper_final",
                predictions=[{"ms_drg": grouped["ms_drg"], "confidence": 1.0, "mdc": grouped["mdc"]}],
                reason="Complete coded encounter routed to CMS Grouper",
            )

        probs = self.model.predict_proba([encounter_to_features(encounter)])[0]
        classes = list(self.model.classes_)
        ranked = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)[: self.top_k]
        if not ranked or ranked[0][1] < self.min_confidence_to_emit:
            return InferenceDecision(mode="abstain", predictions=[], reason="Low confidence or incomplete core inputs")
        return InferenceDecision(
            mode="model_provisional",
            predictions=[{"ms_drg": label, "confidence": float(score)} for label, score in ranked],
            reason="Incomplete encounter routed to provisional model",
        )


def _is_complete_for_grouping(encounter: EncounterRecord) -> bool:
    return bool(
        encounter.coder_status == "final"
        and encounter.principal_diagnosis
        and encounter.discharge_status
        and encounter.discharge_date
    )
