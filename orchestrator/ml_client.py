import os
import re
from datetime import date
from typing import Any

import httpx

ML_API_BASE_URL = os.getenv("ML_API_BASE_URL", "http://127.0.0.1:8000")
# Harus LEBIH BESAR daripada LLM_TIMEOUT_MS di ML API (8 detik), agar ML API sempat
# membalas dengan templat saat layanan AI lambat.
TIMEOUT_SECONDS = float(os.getenv("ML_API_TIMEOUT", "15.0"))

HARI_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BULAN_ID = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
            "Agustus", "September", "Oktober", "November", "Desember"]


def parse_pasien_baru(value: Any) -> bool:
    """Mengubah 'ya'/'tidak', string boolean, atau bool menjadi boolean."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"ya", "yes", "true", "1", "y"}
    return False


def format_jam_mulai(value: Any) -> str:
    """Memastikan format jam selalu HH:MM (contoh: '9:30' -> '09:30')."""
    raw = str(value or "").strip()
    match = re.match(r"^(\d{1,2}):(\d{2})(?::\d{2})?$", raw)
    if not match:
        raise ValueError(f"Format jam_mulai tidak valid: '{raw}' (harus HH:MM)")
    jam, menit = int(match.group(1)), int(match.group(2))
    if not (0 <= jam <= 23 and 0 <= menit <= 59):
        raise ValueError(f"Nilai jam_mulai di luar rentang: '{raw}'")
    return f"{jam:02d}:{menit:02d}"


def format_tanggal_id(iso: str) -> str:
    """'2026-12-18' -> 'Jumat, 18 Desember 2026'."""
    d = date.fromisoformat(iso)
    return f"{HARI_ID[d.weekday()]}, {d.day} {BULAN_ID[d.month - 1]} {d.year}"


def clamp_lead_time(value: Any) -> int:
    """Membatasi lead_time_hari ke integer pada rentang [0, 365]."""
    return max(0, min(365, int(float(value))))


def _kosong(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def sanitize_text(value: Any, pattern: str, nama_field: str, max_len: int = 60) -> str:
    """Membersihkan karakter di luar pola. TIDAK mengarang isi: bila kosong, dianggap error."""
    cleaned = re.sub(pattern, "", str(value or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not re.search(r"[A-Za-z]", cleaned):
        raise ValueError(f"Field '{nama_field}' wajib diisi dan harus memuat huruf.")
    return cleaned[:max_len]


def build_cancel_risk_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Membentuk payload sesuai skema JanjiRequest."""
    hari = str(row.get("hari") or "").strip()
    keperluan = str(row.get("keperluan") or "").strip()
    if not hari:
        raise ValueError("Field 'hari' wajib diisi.")
    if not keperluan:
        raise ValueError("Field 'keperluan' wajib diisi.")
    if _kosong(row.get("lead_time_hari")):
        raise ValueError("Field 'lead_time_hari' wajib diisi untuk menghitung risiko.")

    return {
        "pasien_baru": parse_pasien_baru(row.get("pasien_baru")),
        "lead_time_hari": clamp_lead_time(row.get("lead_time_hari")),
        "jam_mulai": format_jam_mulai(row.get("jam_mulai")),
        "hari": hari,
        "keperluan": keperluan,
    }


def build_confirmation_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Membentuk payload sesuai skema KonfirmasiRequest."""
    tanggal = str(row.get("tanggal") or "").strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", tanggal):
        raise ValueError(f"Format tanggal tidak valid: '{tanggal}' (harus YYYY-MM-DD)")

    return {
        "nama_pasien": sanitize_text(row.get("nama_pasien"), r"[^A-Za-z .'\-]", "nama_pasien"),
        "tanggal": tanggal,
        "jam_mulai": format_jam_mulai(row.get("jam_mulai")),
        "nama_dokter": sanitize_text(row.get("nama_dokter"), r"[^A-Za-z0-9 .,'\-]", "nama_dokter"),
        "keperluan": sanitize_text(row.get("keperluan"), r"[^A-Za-z0-9 .,'\-]", "keperluan"),
        "pasien_baru": parse_pasien_baru(row.get("pasien_baru")),
        "lead_time_hari": None if _kosong(row.get("lead_time_hari")) else clamp_lead_time(row.get("lead_time_hari")),
    }


def _post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = f"{ML_API_BASE_URL.rstrip('/')}{path}"
    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


def predict_intent_remote(text: str) -> dict[str, Any]:
    """Memanggil POST /predict-intent pada ML API."""
    return _post("/predict-intent", {"text": text})


def predict_cancel_risk(row: dict[str, Any]) -> dict[str, Any]:
    """Memanggil POST /predict-cancel-risk pada ML API."""
    return _post("/predict-cancel-risk", build_cancel_risk_payload(row))


def generate_confirmation(row: dict[str, Any]) -> dict[str, Any]:
    """Memanggil POST /generate-confirmation pada ML API."""
    return _post("/generate-confirmation", build_confirmation_payload(row))