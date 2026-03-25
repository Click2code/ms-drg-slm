from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .inference import HybridInferenceEngine
from .schemas import EncounterRecord

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class EncounterBody(BaseModel):
    encounter_id: str
    patient_age: int
    sex: str
    discharge_status: str
    admit_date: str
    discharge_date: str
    principal_diagnosis: str
    secondary_diagnoses: list[str] = Field(default_factory=list)
    principal_procedure: str = ""
    secondary_procedures: list[str] = Field(default_factory=list)
    poa_flags: list[str] = Field(default_factory=list)
    hospital_id: str = ""
    coder_status: str = "final"
    ms_drg_version: str | None = None
    teacher_mdc: str | None = None
    teacher_ms_drg: str | None = None
    cms_mce_return_code: str | None = None

    def to_record(self) -> EncounterRecord:
        return EncounterRecord(**self.model_dump())


def _load_engine() -> HybridInferenceEngine:
    root = Path(__file__).resolve().parents[2]
    model_path = os.environ.get("MODEL_PATH", str(root / "artifacts/models/baseline/model.joblib"))
    version_config = os.environ.get("VERSION_CONFIG", str(root / "configs/ms_drg_versions.yaml"))
    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"Baseline model not found at {model_path}. Set MODEL_PATH or train with "
            "`python -m ms_drg_slm.cli train-baseline`."
        )
    return HybridInferenceEngine(version_config, model_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.engine = _load_engine()
    except FileNotFoundError as exc:
        app.state.engine = None
        app.state.engine_error = str(exc)
    else:
        app.state.engine_error = None
    yield


app = FastAPI(title="MS-DRG hybrid inference", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(_STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/health")
def health():
    if getattr(app.state, "engine", None) is None:
        return {"status": "degraded", "detail": getattr(app.state, "engine_error", "engine not loaded")}
    return {"status": "ok"}


@app.post("/infer")
def infer(body: EncounterBody):
    engine = getattr(app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail=getattr(app.state, "engine_error", "Inference engine unavailable"),
        )
    encounter = body.to_record()
    decision = engine.infer(encounter)
    return asdict(decision)


def run() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("ms_drg_slm.api:app", host="0.0.0.0", port=port)


if __name__ == "__main__":
    run()
