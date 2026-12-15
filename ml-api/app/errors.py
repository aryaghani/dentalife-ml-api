"""Format error yang seragam dan berbahasa Indonesia untuk seluruh endpoint."""
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

LABEL_FIELD = {
    "nama_pasien": "Nama pasien",
    "tanggal": "Tanggal",
    "jam_mulai": "Jam mulai",
    "nama_dokter": "Nama dokter",
    "keperluan": "Keperluan",
    "pasien_baru": "Status pasien baru",
    "lead_time_hari": "Lead time (hari)",
    "hari": "Hari",
    "text": "Pesan",
}


class InputTidakValid(Exception):
    """Dilempar dari kode sendiri untuk input yang lolos skema tetapi tidak bisa diproses."""

    def __init__(self, pesan: str, field: str | None = None):
        self.pesan = pesan
        self.field = field


def _pesan_galat(err: dict) -> str:
    tipe = err.get("type", "")
    ctx = err.get("ctx") or {}
    if tipe == "missing":
        return "wajib diisi"
    if tipe == "string_too_short":
        return "tidak boleh kosong"
    if tipe == "string_too_long":
        return f"terlalu panjang (maksimal {ctx.get('max_length')} karakter)"
    if tipe == "string_pattern_mismatch":
        return "mengandung karakter atau format yang tidak diizinkan"
    if tipe.startswith("date"):
        return "harus berformat TTTT-BB-HH, contoh 2026-12-15"
    if tipe == "literal_error":
        pilihan = str(ctx.get("expected", "")).replace(" or ", " atau ")
        return f"tidak dikenal, pilihan yang valid: {pilihan}"
    if tipe in ("int_parsing", "int_type", "int_from_float"):
        return "harus berupa angka bulat"
    if tipe == "greater_than_equal":
        return f"minimal {ctx.get('ge')}"
    if tipe == "less_than_equal":
        return f"maksimal {ctx.get('le')}"
    if tipe in ("bool_parsing", "bool_type"):
        return "harus bernilai true atau false"
    if tipe == "string_type":
        return "harus berupa teks"
    if tipe == "value_error":
        return str(err.get("msg", "")).removeprefix("Value error, ")
    return "tidak valid"


def _respons_input(detail: list[dict]) -> JSONResponse:
    ringkas = "; ".join(f"{d['label']} {d['pesan']}" if d["label"] else d["pesan"] for d in detail)
    return JSONResponse(
        status_code=422,
        content={
            "error": "input_tidak_valid",
            "pesan": f"Data belum valid: {ringkas}.",
            "detail": [{"field": d["field"], "pesan": (f"{d['label']} {d['pesan']}" if d["label"] else d["pesan"])}
                       for d in detail],
        },
    )


def daftarkan_penangan_error(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validasi(request: Request, exc: RequestValidationError):
        detail = []
        for err in exc.errors():
            loc = err.get("loc", ())
            field = loc[1] if len(loc) > 1 and isinstance(loc[1], str) else None
            if err.get("type") == "json_invalid":
                detail.append({"field": None, "label": None, "pesan": "Format data bukan JSON yang valid"})
                continue
            detail.append({"field": field, "label": LABEL_FIELD.get(field, field) if field else None,
                           "pesan": _pesan_galat(err)})
        return _respons_input(detail)

    @app.exception_handler(InputTidakValid)
    async def _input_kustom(request: Request, exc: InputTidakValid):
        return JSONResponse(
            status_code=422,
            content={"error": "input_tidak_valid", "pesan": exc.pesan,
                     "detail": [{"field": exc.field, "pesan": exc.pesan}]},
        )

    @app.exception_handler(Exception)
    async def _tak_terduga(request: Request, exc: Exception):
        logger.error("Kesalahan tak terduga (%s)", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"error": "kesalahan_server",
                     "pesan": "Terjadi kesalahan pada layanan. Silakan coba lagi beberapa saat lagi."},
        )