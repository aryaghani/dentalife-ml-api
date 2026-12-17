import re
from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

KategoriRisiko = Literal["Tinggi", "Sedang", "Rendah"]
KodePeringatan = Literal["kuota_habis", "timeout", "layanan_error", "tidak_dikonfigurasi", "draf_tidak_valid"]


def _strip(v):
    return v.strip() if isinstance(v, str) else v


class IntentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)

    @field_validator("text", mode="before")
    @classmethod
    def _bersihkan(cls, v):
        return _strip(v)


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    message_datetime: Optional[datetime] = None

    @field_validator("text", mode="before")
    @classmethod
    def _bersihkan(cls, v):
        return _strip(v)


class IntentResponse(BaseModel):
    intent: str
    confidence: float
    input_bersih: str
    model_name: str


class JanjiRequest(BaseModel):
    # Model risiko v2 hanya memakai pasien_baru dan lead_time_hari.
    # jam_mulai, hari, dan keperluan tetap diterima agar kontrak lama tidak berubah.
    pasien_baru: bool
    lead_time_hari: int = Field(..., ge=0, le=365)
    jam_mulai: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    hari: Literal["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu"]
    keperluan: str = Field(..., min_length=1)

    @field_validator("keperluan", mode="before")
    @classmethod
    def _bersihkan(cls, v):
        return _strip(v)


class RisikoResponse(BaseModel):
    skor: float
    kategori: KategoriRisiko


class KonfirmasiRequest(BaseModel):
    nama_pasien: str = Field(..., min_length=1, max_length=60, pattern=r"^[A-Za-z .'\-]+$")
    tanggal: date
    jam_mulai: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    nama_dokter: str = Field(..., min_length=1, max_length=60, pattern=r"^[A-Za-z0-9 .,'\-]+$")
    keperluan: str = Field(..., min_length=1, max_length=60, pattern=r"^[A-Za-z0-9 .,'\-]+$")
    pasien_baru: bool = False
    lead_time_hari: Optional[int] = Field(None, ge=0, le=365)

    @field_validator("nama_pasien", "nama_dokter", "keperluan", mode="before")
    @classmethod
    def _bersihkan(cls, v):
        return _strip(v)

    @field_validator("nama_pasien", "nama_dokter", "keperluan")
    @classmethod
    def _harus_memuat_huruf(cls, v):
        if not re.search(r"[A-Za-z]", v):
            raise ValueError("harus memuat huruf")
        return v


class KonfirmasiResponse(BaseModel):
    draft: str
    sumber: Literal["llm", "template"]
    pengiriman: Literal["manual"] = "manual"
    pesan_dikirim: bool = False
    skor_risiko: Optional[float] = None
    kategori_risiko: Optional[KategoriRisiko] = None
    kode_peringatan: Optional[KodePeringatan] = None
    peringatan: Optional[str] = None