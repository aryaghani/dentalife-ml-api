import os

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")
KLINIK_NAMA = os.getenv("KLINIK_NAMA", "Klinik Dentalife")

# Batas tunggu layanan AI (milidetik). HARUS lebih kecil daripada ML_API_TIMEOUT di orchestrator
# (detik), supaya ML API sempat membalas dengan templat sebelum orchestrator menyerah.
LLM_TIMEOUT_MS = int(os.getenv("LLM_TIMEOUT_MS", "8000"))

# Alamat situs yang boleh memanggil API dari browser (pisahkan dengan koma)
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]