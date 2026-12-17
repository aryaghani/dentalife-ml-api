"""Tes alur website: evaluasi janji dan penyusunan draf tanpa pengiriman otomatis."""

import httpx
import pytest
from fastapi.testclient import TestClient

import main
import ml_client

client = TestClient(main.app)
JANJI = {
    "nama_pasien": "Budi Santoso",
    "tanggal": "2026-12-18",
    "hari": "Jumat",
    "jam_mulai": "10:00",
    "nama_dokter": "drg. Siti Rahmawati",
    "keperluan": "Scaling",
}


def test_website_menghasilkan_draf_untuk_dikirim_manual(monkeypatch):
    monkeypatch.setattr(main, "predict_cancel_risk", lambda _: pytest.fail("risiko tidak diminta"))
    monkeypatch.setattr(
        main,
        "generate_confirmation",
        lambda _: {"draft": "Draf konfirmasi", "sumber": "template", "pesan_dikirim": False},
    )

    response = client.post("/api/website/appointments/evaluate", json=JANJI)

    assert response.status_code == 200
    body = response.json()
    assert body["konfirmasi"]["draft"] == "Draf konfirmasi"
    assert body["pesan_dikirim"] is False
    assert "salin" in body["tindakan_admin"].lower()
    assert "manual" in body["tindakan_admin"].lower()


def test_website_tidak_memanggil_generator_jika_draf_dimatikan(monkeypatch):
    monkeypatch.setattr(main, "predict_cancel_risk", lambda _: pytest.fail("risiko tidak diminta"))
    monkeypatch.setattr(
        main,
        "generate_confirmation",
        lambda _: pytest.fail("generator tidak boleh dipanggil"),
    )

    response = client.post(
        "/api/website/appointments/evaluate",
        json={**JANJI, "include_confirmation": False},
    )

    assert response.status_code == 200
    assert response.json()["konfirmasi"] is None
    assert response.json()["pesan_dikirim"] is False


def test_website_mengembalikan_risiko_dan_draf(monkeypatch):
    monkeypatch.setattr(main, "predict_cancel_risk", lambda _: {"skor": 0.3, "kategori": "Tinggi"})
    monkeypatch.setattr(
        main,
        "generate_confirmation",
        lambda _: {"draft": "Draf konfirmasi", "sumber": "llm", "pesan_dikirim": False},
    )

    response = client.post(
        "/api/website/appointments/evaluate",
        json={**JANJI, "lead_time_hari": 14, "pasien_baru": "ya"},
    )

    assert response.status_code == 200
    assert response.json()["risiko"]["kategori"] == "Tinggi"
    assert response.json()["konfirmasi"]["pengiriman"] == "manual"
    assert response.json()["konfirmasi"]["pesan_dikirim"] is False


def test_endpoint_lama_tetap_alias_untuk_kompatibilitas(monkeypatch):
    monkeypatch.setattr(main, "predict_cancel_risk", lambda _: pytest.fail("risiko tidak diminta"))
    monkeypatch.setattr(
        main,
        "generate_confirmation",
        lambda _: {"draft": "Draf", "sumber": "template", "pesan_dikirim": False},
    )

    response = client.post("/api/janji/evaluasi", json=JANJI)

    assert response.status_code == 200
    assert response.json()["pesan_dikirim"] is False


def test_tidak_ada_route_webhook_whatsapp():
    paths = {route.path for route in main.app.routes}
    assert "/api/whatsapp/webhook" not in paths
    assert "/api/website/appointments/evaluate" in paths


def test_konfirmasi_tanpa_dokter_ditolak():
    with pytest.raises(ValueError, match="nama_dokter"):
        ml_client.build_confirmation_payload(
            {"nama_pasien": "Budi", "tanggal": "2026-12-19", "jam_mulai": "10:00", "keperluan": "Scaling"}
        )


def test_konfirmasi_tanpa_keperluan_ditolak():
    with pytest.raises(ValueError, match="keperluan"):
        ml_client.build_confirmation_payload(
            {
                "nama_pasien": "Budi",
                "tanggal": "2026-12-19",
                "jam_mulai": "10:00",
                "nama_dokter": "drg. Siti",
            }
        )


def test_risiko_tanpa_lead_time_ditolak():
    with pytest.raises(ValueError, match="lead_time_hari"):
        ml_client.build_cancel_risk_payload({"hari": "Senin", "keperluan": "Scaling", "jam_mulai": "10:00"})


def test_karakter_tidak_valid_dibersihkan_dan_jam_dinormalisasi():
    payload = ml_client.build_confirmation_payload(
        {
            "nama_pasien": "Budi",
            "tanggal": "2026-12-19",
            "jam_mulai": "9:30",
            "nama_dokter": "drg. A$B",
            "keperluan": "Scaling",
        }
    )
    assert payload["nama_dokter"] == "drg. AB"
    assert payload["jam_mulai"] == "09:30"
    assert payload["lead_time_hari"] is None


def _galat_http(kode, body):
    request = httpx.Request("POST", "http://ml-api")
    response = httpx.Response(kode, json=body, request=request)
    return httpx.HTTPStatusError("error", request=request, response=response)


def test_error_422_ml_api_diterjemahkan(monkeypatch):
    monkeypatch.setattr(
        main,
        "generate_confirmation",
        lambda _: (_ for _ in ()).throw(
            _galat_http(422, {"error": "input_tidak_valid", "pesan": "Data janji tidak valid."})
        ),
    )

    response = client.post("/api/website/appointments/evaluate", json=JANJI)

    assert response.status_code == 422
    assert response.json()["detail"] == "Data janji tidak valid."


def test_error_server_ml_api_tidak_membocorkan_detail(monkeypatch):
    monkeypatch.setattr(
        main,
        "generate_confirmation",
        lambda _: (_ for _ in ()).throw(_galat_http(500, {"secret": "stacktrace"})),
    )

    response = client.post("/api/website/appointments/evaluate", json=JANJI)

    assert response.status_code == 502
    assert "stacktrace" not in response.text


def test_timeout_ml_api_diberi_pesan_retry(monkeypatch):
    monkeypatch.setattr(
        main,
        "generate_confirmation",
        lambda _: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")),
    )

    response = client.post("/api/website/appointments/evaluate", json=JANJI)

    assert response.status_code == 504
    assert "terlalu lama" in response.json()["detail"]