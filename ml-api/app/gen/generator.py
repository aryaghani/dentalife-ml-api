import logging

from app import config
from app.gen.prompts import GENERATION_CONFIG, SYSTEM_PROMPT, build_user_prompt
from app.ml import cancel_risk

logger = logging.getLogger(__name__)

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]

# Pesan untuk admin saat draf dibuat dengan templat cadangan
PERINGATAN = {
    "kuota_habis": "Kuota layanan AI sedang habis, jadi draf dibuat dengan templat standar. "
                   "Draf tetap dapat disalin dan dikirim; coba lagi nanti untuk versi yang lebih natural.",
    "timeout": "Layanan AI terlalu lama merespons, jadi draf dibuat dengan templat standar. "
               "Draf tetap dapat disalin dan dikirim; coba lagi nanti untuk versi yang lebih natural.",
    "layanan_error": "Layanan AI sedang bermasalah, jadi draf dibuat dengan templat standar. "
                     "Draf tetap dapat disalin dan dikirim.",
    "tidak_dikonfigurasi": "Layanan AI belum dikonfigurasi, jadi draf dibuat dengan templat standar. "
                           "Hubungi pengelola sistem bila ingin memakai versi AI.",
    "draf_tidak_valid": "Draf dari layanan AI tidak sesuai dengan data janji, jadi diganti dengan "
                        "templat standar. Draf tetap dapat disalin dan dikirim.",
}


class LLMGagal(Exception):
    def __init__(self, kode: str):
        super().__init__(kode)
        self.kode = kode


def format_tanggal(d) -> str:
    return f"{HARI[d.weekday()]}, {d.day} {BULAN[d.month - 1]} {d.year}"


def _template(d: dict, tanggal_teks: str, tegas: bool = False) -> str:
    teks = (
        f"Halo {d['nama_pasien']}, kami dari {config.KLINIK_NAMA} ingin mengonfirmasi "
        f"janji {d['keperluan']} Anda bersama {d['nama_dokter']} pada {tanggal_teks} "
        f"pukul {d['jam_mulai']} WIB. Mohon balas pesan ini untuk mengonfirmasi "
        f"kehadiran Anda."
    )
    if tegas:
        teks += " Jika Anda berhalangan hadir, mohon beri tahu kami agar jadwal dapat diatur ulang."
    return teks + " Terima kasih."


def _klasifikasi_error(e: Exception) -> str:
    """Terjemahkan error SDK/jaringan menjadi kode yang mudah dipahami."""
    if getattr(e, "code", None) == 429 or getattr(e, "status", None) == "RESOURCE_EXHAUSTED":
        return "kuota_habis"
    if isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
        return "timeout"
    return "layanan_error"


def _panggil_llm(user_prompt: str) -> str:
    if not config.GEMINI_API_KEY or not config.GEMINI_MODEL:
        raise LLMGagal("tidak_dikonfigurasi")
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=config.GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT_MS),   # milidetik
    )
    resp = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=GENERATION_CONFIG["temperature"],
            max_output_tokens=GENERATION_CONFIG["max_output_tokens"]),
    )
    teks = (resp.text or "").strip()
    if not teks:
        raise LLMGagal("layanan_error")
    return teks


def _hitung_risiko(d: dict):
    """Hasil model risiko, atau None bila data kurang / model gagal (fitur utama tetap jalan)."""
    if d.get("lead_time_hari") is None:
        return None
    try:
        hasil = cancel_risk.predict_risk({
            "pasien_baru": d["pasien_baru"],
            "lead_time_hari": d["lead_time_hari"],
            "jam_mulai": d["jam_mulai"],
            "hari": HARI[d["tanggal"].weekday()],
            "keperluan": d["keperluan"],
        })
        kategori = str(hasil["kategori"]).strip().capitalize()
        if kategori not in ("Tinggi", "Sedang", "Rendah"):
            logger.warning("Kategori risiko tak dikenal, diabaikan")
            return None
        return {"skor": hasil["skor"], "kategori": kategori}
    except Exception as e:
        logger.warning("Hitung risiko gagal (%s), memakai nada normal", type(e).__name__)
        return None


def generate_draft(d: dict) -> dict:
    tanggal_teks = format_tanggal(d["tanggal"])
    fakta = [tanggal_teks, d["jam_mulai"], d["nama_dokter"]]

    risiko = _hitung_risiko(d)
    tegas = bool(risiko and risiko["kategori"] == "Tinggi")

    hasil, kode = None, None
    try:
        teks = _panggil_llm(build_user_prompt(d, tanggal_teks, tegas))
        if all(f in teks for f in fakta):
            hasil = {"draft": teks, "sumber": "llm"}
        else:
            kode = "draf_tidak_valid"
    except LLMGagal as e:
        kode = e.kode
    except Exception as e:
        kode = _klasifikasi_error(e)
        logger.warning("Layanan AI gagal (%s: %s)", type(e).__name__, kode)   # tanpa data pasien

    if hasil is None:
        hasil = {"draft": _template(d, tanggal_teks, tegas), "sumber": "template"}

    hasil["skor_risiko"] = risiko["skor"] if risiko else None
    hasil["kategori_risiko"] = risiko["kategori"] if risiko else None
    hasil["kode_peringatan"] = kode
    hasil["peringatan"] = PERINGATAN[kode] if kode else None
    return hasil