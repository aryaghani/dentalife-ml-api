import os
import re
from typing import Any
import httpx

ML_API_BASE_URL = os.getenv("ML_API_BASE_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = float(os.getenv("ML_API_TIMEOUT", "10.0"))


def parse_pasien_baru(value: Any) -> bool:
    """Mengubah 'ya'/'tidak', string boolean, atau bool menjadi boolean."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        return normalized in {"ya", "yes", "true", "1", "y"}
    return False


def format_jam_mulai(value: Any) -> str:
    """Memastikan format jam selalu HH:MM (contoh: '9:30' -> '09:30')."""
    raw = str(value or "").strip()
    match = re.match(r"^(\d{1,2}):(\d{2})(?::\d{2})?$", raw)
    if not match:
        raise ValueError(f"Format jam_mulai tidak valid: '{raw}' (harus HH:MM)")
    jam = int(match.group(1))
    menit = int(match.group(2))
    if not (0 <= jam <= 23 and 0 <= menit <= 59):
        raise ValueError(f"Nilai jam_mulai di luar rentang: '{raw}'")
    return f"{jam:02d}:{menit:02d}"


def clamp_lead_time(value: Any, default: int = 0) -> int:
    """Membatasi lead_time_hari ke integer pada rentang [0, 365]."""
    if value is None or str(value).strip() == "":
        lead_time = default
    else:
        lead_time = int(float(value))
    return max(0, min(365, lead_time))


def sanitize_text(
    value: Any,
    pattern: str,
    max_len: int = 60,
    fallback: str = "Umum",
) -> str:
    """Membersihkan karakter di luar regex dan membatasi panjang maksimal string."""
    text = str(value or "").strip()
    cleaned = re.sub(pattern, "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_len]


def build_cancel_risk_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Membentuk payload sesuai skema JanjiRequest."""
    hari = str(row.get("hari") or "").strip()
    keperluan = str(row.get("keperluan") or "").strip()

    if not hari:
        raise ValueError("Field 'hari' wajib diisi.")
    if not keperluan:
        raise ValueError("Field 'keperluan' wajib diisi.")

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

    pasien_baru = parse_pasien_baru(row.get("pasien_baru"))
    lead_time_raw = row.get("lead_time_hari")
    lead_time_hari = (
        clamp_lead_time(lead_time_raw)
        if lead_time_raw is not None and str(lead_time_raw).strip() != ""
        else None
    )

    return {
        "nama_pasien": sanitize_text(
            row.get("nama_pasien"),
            pattern=r"[^A-Za-z .'\-]",
            max_len=60,
            fallback="Pasien",
        ),
        "tanggal": tanggal,
        "jam_mulai": format_jam_mulai(row.get("jam_mulai")),
        "nama_dokter": sanitize_text(
            row.get("nama_dokter"),
            pattern=r"[^A-Za-z0-9 .,'-]",
            max_len=60,
            fallback="Dokter",
        ),
        "keperluan": sanitize_text(
            row.get("keperluan"),
            pattern=r"[^A-Za-z0-9 .,'-]",
            max_len=60,
            fallback="Konsultasi",
        ),
        "pasien_baru": pasien_baru,
        "lead_time_hari": lead_time_hari,
    }


def predict_cancel_risk(row: dict[str, Any]) -> dict[str, Any]:
    """Memanggil POST /predict-cancel-risk."""
    payload = build_cancel_risk_payload(row)
    url = f"{ML_API_BASE_URL.rstrip('/')}/predict-cancel-risk"

    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


def generate_confirmation(row: dict[str, Any]) -> dict[str, Any]:
    """Memanggil POST /generate-confirmation."""
    payload = build_confirmation_payload(row)
    url = f"{ML_API_BASE_URL.rstrip('/')}/generate-confirmation"

    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


if __name__ == "__main__":
    sample_row = {
        "id_janji": "J0001",
        "id_pasien": "P0001",
        "nama_pasien": "Indah Syahputra",
        "tanggal": "2026-09-01",
        "hari": "Selasa",
        "jam_mulai": "10:30",
        "nama_dokter": "Dokter 4",
        "keperluan": "Pencabutan gigi",
        "pasien_baru": "ya",
        "lead_time_hari": "1",
    }

    try:
        risk_result = predict_cancel_risk(sample_row)
        confirmation_result = generate_confirmation(sample_row)

        print("Hasil /predict-cancel-risk:", risk_result)
        print("Hasil /generate-confirmation:", confirmation_result)
    except httpx.HTTPStatusError as exc:
        print(f"HTTP error {exc.response.status_code}: {exc.response.text}")
    except httpx.RequestError as exc:
        print(f"Gagal terhubung ke ML API: {exc}")
    except ValueError as exc:
        print(f"Kesalahan data input: {exc}")