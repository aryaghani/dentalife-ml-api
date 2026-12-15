import os
import httpx
import pytest

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
ENDPOINT = "/api/whatsapp/webhook"


@pytest.fixture
def sample_data_janji() -> dict:
    return {
        "id_janji": "JN-20261218-001",
        "id_pasien": "PS-0042",
        "nama_pasien": "Budi Santoso",
        "tanggal": "2026-12-18",
        "hari": "Jumat",
        "jam_mulai": "10:00",
        "nama_dokter": "drg. Siti Rahmawati",
    }


def test_whatsapp_webhook_memverifikasi_field_utama(sample_data_janji: dict):
    payload = {
        "pengirim": "6281234567890",
        "text": "Halo dok, apakah saya bisa membatalkan jadwal janji hari Jumat jam 10:00?",
        "data_janji": sample_data_janji,
    }

    with httpx.Client(base_url=BASE_URL, timeout=15.0) as client:
        response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200, f"Respons tidak diharapkan: {response.text}"
    body = response.json()

    # 1. Verifikasi tujuan_wa
    assert "tujuan_wa" in body
    assert body["tujuan_wa"] == payload["pengirim"]

    # 2. Verifikasi intent
    assert "intent" in body
    intent_data = body["intent"]
    assert isinstance(intent_data, dict)
    assert isinstance(intent_data.get("intent"), str) and len(intent_data["intent"]) > 0
    assert isinstance(intent_data.get("confidence"), (int, float))
    assert 0.0 <= intent_data["confidence"] <= 1.0
    assert "input_bersih" in intent_data

    # 3. Verifikasi balasan_siap_kirim
    assert "balasan_siap_kirim" in body
    balasan = body["balasan_siap_kirim"]
    assert isinstance(balasan, str) and len(balasan.strip()) > 0
    assert sample_data_janji["nama_pasien"] in balasan
    assert sample_data_janji["nama_dokter"] in balasan


@pytest.mark.parametrize(
    "pesan_teks",
    [
        "Baik dok, saya konfirmasi hadir sesuai jadwal.",
        "Dok, bolehkah saya ubah jadwal ke hari Senin pagi?",
        "Apakah ada persiapan khusus sebelum scaling gigi?",
    ],
)
def test_whatsapp_webhook_berbagai_pesan(sample_data_janji: dict, pesan_teks: str):
    payload = {
        "pengirim": "6289876543210",
        "text": pesan_teks,
        "data_janji": sample_data_janji,
    }

    with httpx.Client(base_url=BASE_URL, timeout=15.0) as client:
        response = client.post(ENDPOINT, json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["tujuan_wa"] == "6289876543210"
    assert isinstance(body["intent"].get("intent"), str)
    assert isinstance(body["balasan_siap_kirim"], str) and len(body["balasan_siap_kirim"]) > 0


def test_whatsapp_webhook_payload_tidak_valid():
    # Hilangkan field wajib 'text'
    payload_invalid = {
        "pengirim": "6281234567890",
        "data_janji": {"id_janji": "JN-20261218-001"},
    }

    with httpx.Client(base_url=BASE_URL, timeout=15.0) as client:
        response = client.post(ENDPOINT, json=payload_invalid)

    assert response.status_code in (400, 422)