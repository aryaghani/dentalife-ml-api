import json
from pathlib import Path
import joblib
import pandas as pd

BASE = Path(__file__).resolve().parents[2] / "models"
_model = None
_info = None


def load_model():
    global _model, _info
    _model = joblib.load(BASE / "model_prediksi_batal.joblib")
    with open(BASE / "model_prediksi_batal_info.json", encoding="utf-8") as f:
        _info = json.load(f)


def is_loaded() -> bool:
    return _model is not None and _info is not None


def predict_risk(janji: dict) -> dict:
    kolom = _info["kolom_input_dipakai_model"]

    data_str = {
        "pasien_baru": "ya" if janji["pasien_baru"] else "tidak",
        "lead_time_hari": janji["lead_time_hari"],
    }
    try:
        X = pd.DataFrame([data_str])[kolom]
    except (TypeError, ValueError):
        data_bool = {
            "pasien_baru": bool(janji["pasien_baru"]),
            "lead_time_hari": janji["lead_time_hari"],
        }
        X = pd.DataFrame([data_bool])[kolom]

    skor = float(_model.predict_proba(X)[0, 1])
    ambang = {str(k).lower(): float(v) for k, v in _info["ambang_kategori"].items()}
    if skor >= ambang["tinggi"]:
        kategori = "Tinggi"
    elif skor >= ambang["sedang"]:
        kategori = "Sedang"
    else:
        kategori = "Rendah"
    return {"skor": round(skor, 3), "kategori": kategori}