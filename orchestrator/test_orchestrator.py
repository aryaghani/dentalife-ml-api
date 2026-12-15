"""Uji orchestrator tanpa server (ML API disimulasikan). Jalankan dari folder orchestrator: python -m pytest"""
import httpx
import pytest
from fastapi.testclient import TestClient

import ml_client
import main

client = TestClient(main.app)
DJ = {"nama_pasien": "Budi Santoso", "tanggal": "2026-12-18", "hari": "Jumat",
      "jam_mulai": "10:00", "nama_dokter": "drg. Siti Rahmawati"}


def _intent(label, conf=0.7):
    return lambda _t: {"intent": label, "confidence": conf, "input_bersih": "x", "model_name": "stub"}


def _kirim(teks="pesan apa saja", dj=DJ):
    return client.post("/api/whatsapp/webhook", json={"pengirim": "6281", "text": teks, "data_janji": dj})


# ---------- routing ----------
def test_pembatalan_tidak_dibalas_dengan_konfirmasi(monkeypatch):
    monkeypatch.setattr(main, "predict_intent_remote", _intent("batal_janji"))
    monkeypatch.setattr(main, "generate_confirmation",
                        lambda _d: pytest.fail("draf konfirmasi tidak boleh dipakai untuk pembatalan"))
    b = _kirim().json()
    assert b["alur"] == "booking" and b["perlu_admin"] is True
    assert "pembatalan" in b["balasan_siap_kirim"]
    assert "Budi Santoso" in b["balasan_siap_kirim"] and "drg. Siti Rahmawati" in b["balasan_siap_kirim"]
    assert "Jumat, 18 Desember 2026" in b["balasan_siap_kirim"]


@pytest.mark.parametrize("label,kata", [
    ("ubah_jadwal", "perubahan jadwal"), ("buat_janji", "pembuatan janji"),
    ("tanya_ketersediaan", "ketersediaan"), ("tanya_info", "pertanyaannya"),
])
def test_balasan_per_intent(monkeypatch, label, kata):
    monkeypatch.setattr(main, "predict_intent_remote", _intent(label))
    assert kata in _kirim().json()["balasan_siap_kirim"]


def test_lainnya_tidak_perlu_admin(monkeypatch):
    monkeypatch.setattr(main, "predict_intent_remote", _intent("lainnya"))
    b = _kirim().json()
    assert b["perlu_admin"] is False and b["alur"] == "lainnya"


def test_keyakinan_rendah_diteruskan_ke_admin(monkeypatch):
    monkeypatch.setattr(main, "predict_intent_remote", _intent("tanya_info", conf=0.1))
    b = _kirim().json()
    assert b["perlu_admin"] is True and b["alur"] == "admin" and "admin" in b["balasan_siap_kirim"]
    assert "drg. Siti Rahmawati" in b["balasan_siap_kirim"]      # tetap menyebut janji yang terkait


def test_intent_tak_dikenal_aman(monkeypatch):
    monkeypatch.setattr(main, "predict_intent_remote", _intent("intent_baru_belum_dikenal"))
    assert _kirim().json()["perlu_admin"] is True


def test_tanpa_data_janji_tidak_mengarang(monkeypatch):
    monkeypatch.setattr(main, "predict_intent_remote", _intent("batal_janji"))
    teks = _kirim(dj=None).json()["balasan_siap_kirim"]
    assert teks.startswith("Halo,") and "janji Anda" in teks
    assert "Konsultasi" not in teks and "Dokter" not in teks


# ---------- payload tidak mengarang data ----------
def test_konfirmasi_tanpa_dokter_ditolak():
    with pytest.raises(ValueError, match="nama_dokter"):
        ml_client.build_confirmation_payload({"nama_pasien": "Budi", "tanggal": "2026-12-19", "jam_mulai": "10:00",
                                              "keperluan": "Scaling"})


def test_konfirmasi_tanpa_keperluan_ditolak():
    with pytest.raises(ValueError, match="keperluan"):
        ml_client.build_confirmation_payload({"nama_pasien": "Budi", "tanggal": "2026-12-19", "jam_mulai": "10:00",
                                              "nama_dokter": "drg. Siti"})


def test_risiko_tanpa_lead_time_ditolak():
    with pytest.raises(ValueError, match="lead_time_hari"):
        ml_client.build_cancel_risk_payload({"hari": "Senin", "keperluan": "Scaling", "jam_mulai": "10:00"})


def test_karakter_dolar_dibersihkan():
    p = ml_client.build_confirmation_payload({"nama_pasien": "Budi", "tanggal": "2026-12-19", "jam_mulai": "9:30",
                                              "nama_dokter": "drg. A$B", "keperluan": "Scaling"})
    assert p["nama_dokter"] == "drg. AB" and p["jam_mulai"] == "09:30" and p["lead_time_hari"] is None


# ---------- error ML API: pesan jelas, tanpa detail internal ----------
def _galat_http(kode, json_body):
    req = httpx.Request("POST", "http://x")
    return httpx.HTTPStatusError("x", request=req, response=httpx.Response(kode, json=json_body, request=req))


def test_422_dari_ml_api_diteruskan_dalam_bahasa_indonesia(monkeypatch):
    def tolak(_t):
        raise _galat_http(422, {"error": "input_tidak_valid", "pesan": "Data belum valid: Pesan tidak boleh kosong."})
    monkeypatch.setattr(main, "predict_intent_remote", tolak)
    r = _kirim()
    assert r.status_code == 422 and "tidak boleh kosong" in r.json()["detail"]


def test_500_dari_ml_api_tidak_membocorkan_isi(monkeypatch):
    def rusak(_t):
        raise _galat_http(500, {"rahasia": "stacktrace internal"})
    monkeypatch.setattr(main, "predict_intent_remote", rusak)
    r = _kirim()
    assert r.status_code == 502 and "rahasia" not in r.text


def test_timeout_ml_api(monkeypatch):
    def lambat(_t):
        raise httpx.ReadTimeout("lambat")
    monkeypatch.setattr(main, "predict_intent_remote", lambat)
    r = _kirim()
    assert r.status_code == 504 and "terlalu lama" in r.json()["detail"]


def test_ml_api_mati(monkeypatch):
    def mati(_t):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(main, "predict_intent_remote", mati)
    assert _kirim().status_code == 503


# ---------- evaluasi janji ----------
def test_evaluasi_tanpa_lead_time_tetap_membuat_konfirmasi(monkeypatch):
    monkeypatch.setattr(main, "predict_cancel_risk", lambda _r: pytest.fail("risiko tidak boleh dihitung tanpa lead time"))
    monkeypatch.setattr(main, "generate_confirmation", lambda _r: {"draft": "ok", "sumber": "template"})
    r = client.post("/api/janji/evaluasi", json={**DJ, "keperluan": "Scaling"})
    assert r.status_code == 200 and r.json()["risiko"] is None and r.json()["konfirmasi"]["draft"] == "ok"


def test_evaluasi_dengan_lead_time(monkeypatch):
    monkeypatch.setattr(main, "predict_cancel_risk", lambda _r: {"skor": 0.3, "kategori": "Tinggi"})
    monkeypatch.setattr(main, "generate_confirmation", lambda _r: {"draft": "ok", "sumber": "llm"})
    r = client.post("/api/janji/evaluasi", json={**DJ, "keperluan": "Scaling", "lead_time_hari": 14, "pasien_baru": "ya"})
    assert r.json()["risiko"]["kategori"] == "Tinggi"