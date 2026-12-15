import re
from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "dentalife_intent_model.joblib"
_artifact = None


def load_model():
    global _artifact
    _artifact = joblib.load(MODEL_PATH)


def is_loaded() -> bool:
    return _artifact is not None


def preprocess_text(text: str, kamus: dict) -> str:
    """Disalin dari notebook tim DS. Jangan diubah agar hasilnya sama dengan saat pelatihan."""
    if not isinstance(text, str):
        return ""

    text = text.lower()

    text = re.sub(r'\ba\.n\.?\b', 'atas nama', text)
    text = re.sub(r'\bga jadi\b', 'tidak jadi', text)
    text = re.sub(r'\bgak jadi\b', 'tidak jadi', text)

    text = re.sub(r'(\d{1,2})\.(\d{2})', r'\1:\2', text)

    text = text.replace('?', ' ? ')
    text = re.sub(r'[^a-z0-9:\?\s]', ' ', text)

    tokens = text.split()
    normalized_tokens = [kamus.get(token, token) for token in tokens]

    cleaned_text = " ".join(normalized_tokens)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    return cleaned_text


def predict_intent(raw_text: str) -> dict:
    cleaned = preprocess_text(raw_text, _artifact["kamus_normalisasi"])
    if not cleaned:
        raise ValueError("Teks pesan tidak mengandung kata yang dapat diproses.")

    pipeline = _artifact["pipeline"]
    label = pipeline.predict([cleaned])[0]

    clf = pipeline.named_steps["clf"]
    vec = pipeline.named_steps["tfidf"].transform([cleaned])
    if hasattr(clf, "predict_proba"):
        confidence = float(np.max(clf.predict_proba(vec)[0]))
    else:
        scores = clf.decision_function(vec)[0]
        e = np.exp(scores - np.max(scores))
        confidence = float((e / e.sum()).max())

    return {
        "intent": str(label),
        "confidence": round(confidence, 4),
        "input_bersih": cleaned,
        "model_name": _artifact["model_name"],
    }