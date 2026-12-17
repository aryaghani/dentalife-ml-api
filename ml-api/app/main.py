from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config, entity_extractor as booking_extractor
from app.errors import InputTidakValid, daftarkan_penangan_error
from app.gen import generator
from app.ml import cancel_risk, intent
from app.schemas import (
    ExtractRequest,
    IntentRequest,
    IntentResponse,
    JanjiRequest,
    KonfirmasiRequest,
    KonfirmasiResponse,
    RisikoResponse,
)

logger = logging.getLogger(__name__)
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
_booking_extractor: booking_extractor.DentalifeExtractor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _booking_extractor
    intent.load_model()
    cancel_risk.load_model()
    _booking_extractor = booking_extractor.DentalifeExtractor(
        model_dir=str(MODEL_DIR),
        intent_path=str(MODEL_DIR / "dentalife_intent_model.joblib"),
    )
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
        "entity_extractor": _booking_extractor is not None,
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


@app.post(
    "/generate-confirmation",
    response_model=KonfirmasiResponse,
    summary="Buat draf konfirmasi untuk ditinjau admin",
    description="Menghasilkan draf di backend untuk ditampilkan di website. Endpoint ini tidak mengirim pesan.",
)
def generate_confirmation_endpoint(payload: KonfirmasiRequest) -> dict[str, Any]:
    return generator.generate_draft(payload.model_dump())


@app.post(
    "/api/v1/extract-booking",
    summary="Ekstrak data janji untuk form website",
    description="Menganalisis teks pada website dan mengembalikan saran autofill; bukan kanal pesan atau pengiriman.",
)
def extract_booking(payload: ExtractRequest) -> dict[str, Any]:
    try:
        if _booking_extractor is None:
            raise RuntimeError("Ekstraktor belum dimuat")
        message_datetime = payload.message_datetime.isoformat() if payload.message_datetime else None
        return _booking_extractor.extract(payload.text, message_datetime)
    except ValueError as exc:
        raise InputTidakValid(str(exc), "text") from exc
    except Exception:
        logger.exception("Ekstraksi data janji gagal")
        raise
