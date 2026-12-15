from fastapi.testclient import TestClient
from app.main import app


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["intent_model"] is True
        assert r.json()["cancel_risk_model"] is True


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