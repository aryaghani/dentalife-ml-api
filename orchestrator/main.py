import os
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ml_client import (
    ML_API_BASE_URL,
    format_tanggal_id,
    generate_confirmation,
    predict_cancel_risk,
    predict_intent_remote,
)

app = FastAPI(title="Dentalife Backend Orchestrator")

KLINIK_NAMA = os.getenv("KLINIK_NAMA", "Klinik Dentalife")
# SEMENTARA: di bawah angka ini intent tidak dipercaya, pesan langsung diteruskan ke admin.
# Kalibrasi ulang setelah model intent direvisi.
AMBANG_KEYAKINAN = float(os.getenv("AMBANG_KEYAKINAN_INTENT", "0.30"))

# Intent -> alur. Nama intent harus sama dengan daftar label pada model intent.
ALUR = {
    "buat_janji": "booking",
    "ubah_jadwal": "booking",
    "batal_janji": "booking",
    "tanya_ketersediaan": "jadwal",
    "tanya_info": "info",
    "lainnya": "lainnya",
}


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


class PesanMasukRequest(BaseModel):
    pengirim: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1, max_length=1000)
    data_janji: dict[str, Any] | None = None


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


def _sapaan(dj: dict | None) -> str:
    nama = str((dj or {}).get("nama_pasien") or "").strip()
    return f"Halo {nama}," if nama else "Halo,"


def _ringkas_janji(dj: dict | None) -> str:
    """'janji bersama drg. X pada Jumat, 18 Desember 2026 pukul 10:00 WIB' dari data yang ADA saja."""
    dj = dj or {}
    teks = "janji Anda"
    dokter = str(dj.get("nama_dokter") or "").strip()
    if dokter:
        teks += f" bersama {dokter}"
    try:
        if dj.get("tanggal"):
            teks += f" pada {format_tanggal_id(str(dj['tanggal']))}"
    except ValueError:
        pass
    if dj.get("jam_mulai"):
        teks += f" pukul {dj['jam_mulai']} WIB"
    return teks


def susun_balasan(intent: str, keyakinan: float, dj: dict | None) -> tuple[str, str, bool]:
    """Mengembalikan (alur, teks balasan, perlu_admin). Tidak mengarang data janji."""
    sapa, janji = _sapaan(dj), _ringkas_janji(dj)

    if keyakinan < AMBANG_KEYAKINAN or intent not in ALUR:
        terkait = f" terkait {janji}" if janji != "janji Anda" else ""
        return ("admin",
                f"{sapa} terima kasih sudah menghubungi {KLINIK_NAMA}. Pesan Anda{terkait} sudah kami "
                f"terima dan akan dibantu oleh admin kami.", True)

    alur = ALUR[intent]
    if intent == "batal_janji":
        return alur, (f"{sapa} permintaan pembatalan {janji} sudah kami terima dan kami teruskan ke admin. "
                      f"Mohon tunggu konfirmasi dari kami."), True
    if intent == "ubah_jadwal":
        return alur, (f"{sapa} permintaan perubahan jadwal untuk {janji} sudah kami terima dan kami "
                      f"teruskan ke admin. Mohon tunggu konfirmasi dari kami."), True
    if intent == "buat_janji":
        return alur, (f"{sapa} permintaan pembuatan janji Anda sudah kami terima. "
                      f"Admin kami akan memeriksa ketersediaan jadwal dan segera mengonfirmasi."), True
    if intent == "tanya_ketersediaan":
        return alur, (f"{sapa} terima kasih. Kami cek dulu ketersediaan jadwalnya, "
                      f"admin kami akan segera menginformasikan."), True
    if intent == "tanya_info":
        return alur, (f"{sapa} terima kasih atas pertanyaannya. Admin kami akan membantu "
                      f"menjawab informasi yang Anda butuhkan."), True
    return ("lainnya",
            f"{sapa} terima kasih sudah menghubungi {KLINIK_NAMA}. Pesan Anda sudah kami terima.", False)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "ml_api_base_url": ML_API_BASE_URL}


@app.post("/api/janji/evaluasi")
def evaluasi_janji(payload: EvaluasiJanjiRequest) -> dict[str, Any]:
    row = payload.model_dump()
    try:
        risiko = None if str(row.get("lead_time_hari") or "").strip() == "" else predict_cancel_risk(row)
        konfirmasi = generate_confirmation(row) if payload.include_confirmation else None
        return {
            "id_janji": payload.id_janji,
            "id_pasien": payload.id_pasien,
            "risiko": risiko,
            "konfirmasi": konfirmasi,
        }
    except Exception as exc:
        _penanganan_error(exc)


@app.post("/api/whatsapp/webhook")
def webhook_whatsapp(payload: PesanMasukRequest) -> dict[str, Any]:
    """Adaptor sederhana (BUKAN format webhook Meta). Menghasilkan balasan siap kirim untuk ditinjau admin."""
    try:
        intent_result = predict_intent_remote(payload.text)
        intent_label = str(intent_result.get("intent", ""))
        keyakinan = float(intent_result.get("confidence", 0.0))

        alur, balasan, perlu_admin = susun_balasan(intent_label, keyakinan, payload.data_janji)
        return {
            "tujuan_wa": payload.pengirim,
            "intent": intent_result,
            "alur": alur,
            "perlu_admin": perlu_admin,
            "balasan_siap_kirim": balasan,
        }
    except Exception as exc:
        _penanganan_error(exc)
