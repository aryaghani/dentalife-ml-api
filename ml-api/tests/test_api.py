from fastapi.testclient import TestClient
from app.main import app


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["intent_model"] is True
        assert r.json()["cancel_risk_model"] is True
        assert r.json()["entity_extractor"] is True


def test_extract_booking_mengembalikan_entitas_ternormalisasi():
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/extract-booking",
            json={
                "text": "Nama saya Budi Santoso, saya ingin scaling besok pukul 10 pagi",
                "message_datetime": "2026-12-17T09:00:00+07:00",
            },
        )

    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "buat_janji"
    assert body["entities"]["nama_pasien"] == "Budi Santoso"
    assert body["entities"]["keperluan"] == "scaling"
    assert body["normalisasi"]["tanggal_iso"] == "2026-12-18"
    assert body["normalisasi"]["jam_24"] == "10:00"
    assert body["form"]["tanggal"] == "2026-12-18"
    assert body["form"]["jam"] == "10:00"
    assert body["missing_fields"] == []


def test_extract_booking_tanggal_eksplisit_tanpa_waktu_pesan():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/extract-booking",
            json={"text": "Nama saya Sinta, mau scaling tanggal 22/12/2026 pukul 14.30"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["normalisasi"]["tanggal_iso"] == "2026-12-22"
    assert body["normalisasi"]["jam_24"] == "14:30"
    assert body["form"]["keperluan"] == "Scaling"


def test_extract_booking_memproses_pesan_panjang_per_kalimat():
    text = "Nama saya Budi Santoso. Saya mau scaling besok pukul 10 pagi. " + "Terima kasih. " * 20
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/extract-booking",
            json={"text": text, "message_datetime": "2026-12-17T09:00:00+07:00"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["entities"]["nama_pasien"] == "Budi Santoso"
    assert body["normalisasi"]["tanggal_iso"] == "2026-12-18"
    assert body["normalisasi"]["jam_24"] == "10:00"


def test_extract_booking_batas_3000_karakter():
    with TestClient(app) as client:
        accepted = client.post("/api/v1/extract-booking", json={"text": "a" * 3000})
        rejected = client.post("/api/v1/extract-booking", json={"text": "a" * 3001})

    assert accepted.status_code == 200
    assert rejected.status_code == 422


def test_extract_booking_field_ambigu_tetap_missing():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/extract-booking",
            json={
                "text": "Nama saya Dewi, mau scaling besok jam 2",
                "message_datetime": "2026-12-17T09:00:00+07:00",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["normalisasi"]["jam_24"] is None
    assert "jam" in body["missing_fields"]
    assert any("ambigu" in warning for warning in body["peringatan"])


def test_extract_booking_menolak_pesan_kosong():
    with TestClient(app) as client:
        r = client.post("/api/v1/extract-booking", json={"text": "   "})

    assert r.status_code == 422
    assert r.json()["error"] == "input_tidak_valid"


def test_intent_tanya_ketersediaan():
    with TestClient(app) as client:
        r = client.post(
            "/predict-intent",
            json={"text": "halo min, besok jam 10 pagi masih ada slot kosong buat scaling ga?"},
        )
        assert r.status_code == 200
        assert r.json()["intent"] == "tanya_ketersediaan"


def test_intent_teks_kosong_ditolak():
    with TestClient(app) as client:
        r = client.post("/predict-intent", json={"text": ""})
        assert r.status_code == 422


def test_risiko_tinggi():
    with TestClient(app) as client:
        r = client.post(
            "/predict-cancel-risk",
            json={
                "pasien_baru": True,
                "lead_time_hari": 14,
                "jam_mulai": "09:00",
                "hari": "Senin",
                "keperluan": "Konsultasi",
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert 0.0 <= data["skor"] <= 1.0
        assert data["kategori"] in ["Tinggi", "Sedang", "Rendah"]


def test_risiko_rendah():
    with TestClient(app) as client:
        r = client.post(
            "/predict-cancel-risk",
            json={
                "pasien_baru": False,
                "lead_time_hari": 1,
                "jam_mulai": "14:00",
                "hari": "Selasa",
                "keperluan": "Tambal gigi",
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert 0.0 <= data["skor"] <= 1.0
        assert data["kategori"] in ["Tinggi", "Sedang", "Rendah"]


def test_hari_tidak_valid_ditolak():
    with TestClient(app) as client:
        r = client.post(
            "/predict-cancel-risk",
            json={
                "pasien_baru": True,
                "lead_time_hari": 3,
                "jam_mulai": "09:00",
                "hari": "Minggu",
                "keperluan": "Konsultasi",
            },
        )
        assert r.status_code == 422