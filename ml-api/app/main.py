from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.errors import InputTidakValid, daftarkan_penangan_error
from app.gen import generator
from app.ml import cancel_risk, intent
from app.schemas import (
    IntentRequest,
    IntentResponse,
    JanjiRequest,
    KonfirmasiRequest,
    KonfirmasiResponse,
    RisikoResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    intent.load_model()
    cancel_risk.load_model()
    yield


app = FastAPI(title="Dentalife ML API", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
daftarkan_penangan_error(app)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "intent_model": intent.is_loaded(),
        "cancel_risk_model": cancel_risk.is_loaded(),
    }


@app.post("/predict-intent", response_model=IntentResponse)
def predict_intent_endpoint(payload: IntentRequest) -> dict[str, Any]:
    try:
        return intent.predict_intent(payload.text)
    except ValueError as exc:
        raise InputTidakValid(str(exc), "text") from exc


@app.post("/predict-cancel-risk", response_model=RisikoResponse)
def predict_cancel_risk_endpoint(payload: JanjiRequest) -> dict[str, Any]:
    try:
        return cancel_risk.predict_risk(payload.model_dump())
    except ValueError as exc:
        raise InputTidakValid(str(exc)) from exc


@app.post("/generate-confirmation", response_model=KonfirmasiResponse)
def generate_confirmation_endpoint(payload: KonfirmasiRequest) -> dict[str, Any]:
    return generator.generate_draft(payload.model_dump())