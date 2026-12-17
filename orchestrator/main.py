from typing import Any
import os

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ml_client import ML_API_BASE_URL, generate_confirmation, predict_cancel_risk

_cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]

app = FastAPI(title="Dentalife Backend Orchestrator")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class EvaluasiJanjiRequest(BaseModel):
    id_janji: str | None = None
    id_pasien: str | None = None
    nama_pasien: str = Field(..., min_length=1)
    tanggal: str = Field(..., min_length=10)
    hari: str = Field(..., min_length=1)
    jam_mulai: str = Field(..., min_length=5)
    nama_dokter: str = Field(..., min_length=1)
    keperluan: str = Field(..., min_length=1)
    pasien_baru: Any = False
    lead_time_hari: Any = None          # tanpa nilai bawaan: risiko hanya dihitung bila diberikan
    include_confirmation: bool = True


def _penanganan_error(exc: Exception) -> None:
    """Terjemahkan kegagalan ML API menjadi pesan yang jelas tanpa membocorkan detail internal."""
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail=f"Data input tidak valid: {exc}") from exc
    if isinstance(exc, httpx.HTTPStatusError):
        kode = exc.response.status_code
        if kode == 422:  # input ditolak ML API: teruskan pesan Indonesia bila tersedia
            try:
                pesan = exc.response.json().get("pesan")
            except Exception:
                pesan = None
            raise HTTPException(status_code=422, detail=pesan or "Data tidak diterima oleh layanan ML.") from exc
        raise HTTPException(status_code=502, detail="Layanan ML sedang bermasalah. Coba lagi beberapa saat lagi.") from exc
    if isinstance(exc, httpx.TimeoutException):
        raise HTTPException(status_code=504, detail="Layanan ML terlalu lama merespons. Coba lagi beberapa saat lagi.") from exc
    if isinstance(exc, httpx.RequestError):
        raise HTTPException(status_code=503, detail=f"Layanan ML tidak dapat dihubungi ({ML_API_BASE_URL}).") from exc
    raise exc


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "ml_api_base_url": ML_API_BASE_URL}


@app.post("/api/janji/evaluasi", deprecated=True, include_in_schema=False)
@app.post(
    "/api/website/appointments/evaluate",
    summary="Evaluasi janji dan siapkan draf untuk website",
    description="Mengembalikan skor risiko opsional dan draf konfirmasi. Tidak ada pesan yang dikirim otomatis.",
)
def evaluasi_janji(payload: EvaluasiJanjiRequest) -> dict[str, Any]:
    row = payload.model_dump()
    try:
        risiko = None if str(row.get("lead_time_hari") or "").strip() == "" else predict_cancel_risk(row)
        konfirmasi = generate_confirmation(row) if payload.include_confirmation else None
        if konfirmasi is not None:
            konfirmasi["pengiriman"] = "manual"
            konfirmasi["pesan_dikirim"] = False
        return {
            "id_janji": payload.id_janji,
            "id_pasien": payload.id_pasien,
            "risiko": risiko,
            "konfirmasi": konfirmasi,
            "pesan_dikirim": False,
            "tindakan_admin": "Tinjau dan salin draf, lalu kirim manual melalui WhatsApp.",
        }
    except Exception as exc:
        _penanganan_error(exc)
