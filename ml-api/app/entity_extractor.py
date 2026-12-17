"""Ekstraksi entitas dari teks website menjadi data untuk Form Tambah Janji."""
import importlib
import json, os, re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import joblib
from app.ml.intent import preprocess_text

LABELS = ["PATIENT_NAME", "DATE", "OLD_DATE", "TIME", "PURPOSE", "DOCTOR"]
FIELD = {"PATIENT_NAME": "nama_pasien", "DATE": "tanggal", "OLD_DATE": "tanggal_lama",
         "TIME": "jam", "PURPOSE": "keperluan", "DOCTOR": "dokter"}
REQUIRED = ["nama_pasien", "tanggal", "jam", "keperluan"]   # dokter bersifat opsional
BOOKING_INTENTS = {"buat_janji", "ubah_jadwal"}
MAX_CHARS = 1000

# Dokter jaga tetap. Ubah daftar ini (atau "doctors" di config.json) jika berganti; tidak perlu melatih ulang.
DOCTORS = ["Nadhifa", "Pradita", "Natasya"]
TITLE = r"(?:dokter|drg|dr|dok)\b\.?"
SPECIALIST_RE = re.compile(rf"\b{TITLE}\s+(?:ortho\w*|spesialis|bedah mulut|gigi anak)", re.I)

def doctor_spans(text, spans, doctors):
    """Nama di daftar dianggap dokter hanya jika didahului gelar, 'sama', atau 'dengan'."""
    if not doctors:
        return spans
    names = "|".join(map(re.escape, doctors))
    pattern = rf"\b(?:sama|dengan|{TITLE})\s+(?:{TITLE}\s+)?({names})\b"
    for m in re.finditer(pattern, text, re.I):
        spans = [x for x in spans if not (x[0] < m.end(1) and m.start(1) < x[1])
                 and not (x[2] == "DOCTOR" and x[0] < m.end() and m.start() < x[1])]
        spans.append((m.start(1), m.end(1), "DOCTOR"))
    return sorted(spans)

TOKEN_RE = re.compile(r"\d+(?:[.:]\d+)?|\w+|[^\w\s]")

def tokenize(text):
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]

def no_overlap(spans):
    out = []
    for s, e, l in sorted(spans, key=lambda x: (x[0] - x[1], x[0])):
        if all(e <= s2 or s >= e2 for s2, e2, _ in out):
            out.append((s, e, l))
    return sorted(out)

# ---------------- Rule-based ----------------
MONTHS = {m: i for i, names in enumerate([
    ["januari", "jan"], ["februari", "feb"], ["maret", "mar"], ["april", "apr"], ["mei"], ["juni", "jun"],
    ["juli", "jul"], ["agustus", "agu", "agt"], ["september", "sep", "sept"], ["oktober", "okt"],
    ["november", "nov"], ["desember", "des"]], 1) for m in names}
MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
DAY_RE = r"(?:senin|selasa|rabu|kamis|jumat|jum'at|sabtu|minggu)"
DATE_RE = re.compile(
    rf"\b(?:(?:tanggal|tgl)\.?\s*\d{{1,2}}(?:\s+(?:{MONTH_RE}))?|\d{{1,2}}\s+(?:{MONTH_RE})|"
    rf"hari ini|besok|lusa|minggu depan|{DAY_RE}(?:\s+(?:depan|ini))?)\b", re.I)
TIME_RE = re.compile(
    r"\b(?:(?:sekitar\s+)?(?:jam|pukul)\s*\d{1,2}(?:[.:]\d{2})?(?:\s+(?:pagi|siang|sore|malam))?|pagi|siang|sore|malam)\b", re.I)
NAME_RE = re.compile(r"\b(?:nama saya|atas nama|a\.n\.?|saya)\s+([A-Za-z']+(?:\s+[A-Za-z']+)?)", re.I)
NOT_NAME = set("mau ingin ga gak tidak bisa batalin batal ada sudah udah jadi pengen boleh minta ganti ubah geser "
               "reschedule daftar booking periksa konsul janji pasien juga lagi belum mohon tanya".split())
DOCTOR_RE = re.compile(r"\b(?:dokter|drg\.?|dr\.?)\s+(?:gigi anak|bedah mulut|ortho|\d+|(?!gigi\b)[A-Z][a-z]+)")
CHANGE_RE = re.compile(r"ubah|ganti|geser|reschedule|majuin|dimajuin|mundur|pindah", re.I)

def rule_spans(text, purposes):
    spans = []
    for p in purposes:
        spans += [(*m.span(), "PURPOSE") for m in re.finditer(rf"(?<!\w){re.escape(p)}(?!\w)", text, re.I)]
    spans += [(*m.span(), "DOCTOR") for m in DOCTOR_RE.finditer(text)]
    for m in NAME_RE.finditer(text):
        words = []
        for w in m.group(1).split():
            if w.lower() in NOT_NAME:
                break
            words.append(w)
        if words:
            spans.append((m.start(1), m.start(1) + len(" ".join(words)), "PATIENT_NAME"))
    dates = [m.span() for m in DATE_RE.finditer(text)]
    change = bool(CHANGE_RE.search(text))
    for i, (s, e) in enumerate(dates):
        spans.append((s, e, "OLD_DATE" if change and len(dates) > 1 and i == 0 else "DATE"))
    for m in TIME_RE.finditer(text):
        greeting = re.search(r"selamat\s+$", text[:m.start()], re.I) or re.match(r"\s+(dok|kak|ka|min)\b", text[m.end():], re.I)
        if not (greeting and m.group().lower() in {"pagi", "siang", "sore", "malam"}):
            spans.append((*m.span(), "TIME"))
    return no_overlap(spans)

# ---------------- CRF ----------------
def crf_features(tokens, text):
    words = [t[0] for t in tokens]
    low = [w.lower() for w in words]
    change = bool(CHANGE_RE.search(text))
    feats = []
    for i, w in enumerate(words):
        f = {"bias": 1.0, "w": low[i], "pre3": low[i][:3], "suf3": low[i][-3:], "title": w.istitle(),
             "digit": w[0].isdigit(), "change": change, "pos0": i == 0,
             "to_before": any(x in ("jadi", "ke") for x in low[:i]),
             "to_after": any(x in ("jadi", "ke") for x in low[i + 1:])}
        for off in (-3, -2, -1, 1, 2, 3):
            j = i + off
            f[f"w{off}"] = low[j] if 0 <= j < len(low) else "<pad>"
        feats.append(f)
    return feats

def bio_to_spans(tokens, tags):
    spans, cur = [], None
    for (_, s, e), tag in zip(tokens, tags):
        if tag.startswith("I-") and cur and cur[2] == tag[2:]:
            cur[1] = e
            continue
        if cur:
            spans.append(tuple(cur))
        cur = None if tag == "O" else [s, e, tag[2:]]
    if cur:
        spans.append(tuple(cur))
    return spans

# ---------------- Normalisasi ----------------
WEEKDAY = {"senin": 0, "selasa": 1, "rabu": 2, "kamis": 3, "jumat": 4, "jum'at": 4, "sabtu": 5, "minggu": 6}

def clean_value(label, value):
    value = value.strip(" .,;:!?")
    if label in ("DATE", "OLD_DATE") and value.lower() != "hari ini":
        value = re.sub(r"^hari\s+", "", value, flags=re.I)
    if label == "TIME":
        value = re.sub(r"^(sekitar\s+)?(jam|pukul)\s*", "", value, flags=re.I)
    return value or None

def normalize_date(expr, ref):
    """Kembalikan (tanggal ISO atau None, peringatan atau None)."""
    if not expr:
        return None, None
    if ref is None:
        return None, f"'{expr}' belum dikonversi: waktu pesan tidak diberikan"
    t = " ".join(expr.lower().split())
    relative = {"hari ini": 0, "besok": 1, "lusa": 2}
    if t in relative:
        return (ref + timedelta(days=relative[t])).isoformat(), None
    m = re.fullmatch(rf"({DAY_RE})(?: (depan|ini))?", t)
    if m and t != "minggu depan":
        target, mod = WEEKDAY[m.group(1)], m.group(2)
        diff = target - ref.weekday()
        if mod == "depan":
            return (ref + timedelta(days=diff + 7)).isoformat(), f"'{expr}' diartikan hari itu di pekan berikutnya, mohon dicek"
        if mod == "ini" and diff >= 0:
            return (ref + timedelta(days=diff)).isoformat(), None
        if mod is None and diff != 0:
            return (ref + timedelta(days=diff % 7)).isoformat(), f"'{expr}' diartikan hari terdekat, mohon dicek"
        return None, f"'{expr}' ambigu terhadap tanggal pesan"
    m = re.fullmatch(rf"(?:(?:tanggal|tgl)\.?\s*)?(\d{{1,2}})(?: ({MONTH_RE}))?", t)
    if m:
        day, month = int(m.group(1)), MONTHS.get(m.group(2))
        for k in range(13):
            y, mo = (ref.year + k, month) if month else (ref.year + (ref.month - 1 + k) // 12, (ref.month - 1 + k) % 12 + 1)
            try:
                d = date(y, mo, day)
            except ValueError:
                continue
            if d >= ref:
                return d.isoformat(), f"'{expr}' diartikan {d.isoformat()}, mohon dicek"
    return None, f"'{expr}' tidak dapat dipastikan tanggalnya"

def normalize_time(expr):
    if not expr:
        return None, None
    m = re.fullmatch(r"(?:(?:sekitar\s+)?(?:jam|pukul)\s*)?(\d{1,2})(?:[.:](\d{2}))?(?:\s+(pagi|siang|sore|malam))?", expr.lower().strip())
    if not m:
        return None, f"'{expr}' bukan jam pasti"
    h, mm, period = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if period in ("sore", "malam") and h < 12:
        h += 12
    elif period == "siang" and h <= 5:
        h += 12
    elif period is None and 1 <= h <= 7:
        return None, f"'{expr}' ambigu (pagi atau sore)"
    if h > 23 or mm > 59:
        return None, f"'{expr}' bukan jam yang valid"
    return f"{h:02d}:{mm:02d}", None

# ---------------- Model intent ----------------
def normalize_for_intent(text, kamus):
    """Gunakan preprocessing intent yang sama dengan endpoint klasifikasi intent."""
    return preprocess_text(text, kamus)

# ---------------- Pipeline ----------------
class DentalifeExtractor:
    def __init__(self, model_dir, intent_path=None, timezone="Asia/Jakarta"):
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.tz = ZoneInfo(timezone)
        backend = self.cfg["backend"]
        if backend == "spacy":
            try:
                spacy = importlib.import_module("spacy")
            except ImportError as exc:
                raise RuntimeError("Backend spaCy dipilih, tetapi paket spacy belum terpasang") from exc
            self.model = spacy.load(os.path.join(model_dir, "spacy_ner_model"))
        elif backend == "crf":
            self.model = joblib.load(os.path.join(model_dir, "crf_model.joblib"))
        self.intent_model, self.intent_kamus = None, {}
        if intent_path and os.path.exists(intent_path):
            loaded = joblib.load(intent_path)
            if isinstance(loaded, dict):          # format: {"pipeline", "kamus_normalisasi", ...}
                self.intent_kamus = loaded.get("kamus_normalisasi", {})
                loaded = loaded.get("pipeline")
            if not hasattr(loaded, "predict"):
                raise TypeError("File intent tidak berisi pipeline yang punya .predict()")
            self.intent_model = loaded

    def spans(self, text):
        backend = self.cfg["backend"]
        if backend == "spacy":
            predicted = [(x.start_char, x.end_char, x.label_) for x in self.model(text).ents]
        elif backend == "crf":
            tokens = tokenize(text)
            predicted = bio_to_spans(tokens, self.model.predict([crf_features(tokens, text)])[0]) if tokens else []
        else:
            predicted = []

        # Aturan berbasis pola menjadi sumber tepercaya untuk entitas yang eksplisit;
        # model tetap mengisi entitas yang tidak tertangkap aturan.
        rules = rule_spans(text, self.cfg["purpose_map"])
        predicted = [
            span for span in predicted
            if not any(span[0] < rule[1] and rule[0] < span[1] for rule in rules)
        ]
        return no_overlap([*predicted, *rules])

    def extract(self, text, message_datetime=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Teks pesan kosong")
        if len(text) > MAX_CHARS:
            raise ValueError(f"Teks melebihi {MAX_CHARS} karakter")
        ref = None
        if message_datetime:
            dt = datetime.fromisoformat(str(message_datetime).replace("Z", "+00:00"))
            ref = (dt.astimezone(self.tz) if dt.tzinfo else dt).date()

        intent = None
        if self.intent_model is not None:
            prepared = normalize_for_intent(text, self.intent_kamus)
            intent = str(self.intent_model.predict([prepared])[0])
        found = {}
        doctors = self.cfg.get("doctors", DOCTORS)
        listed = {d.lower(): d for d in doctors}
        for s, e, label in doctor_spans(text, sorted(self.spans(text)), doctors):
            value = clean_value(label, text[s:e])
            # pengaman: nama dokter wajib diawali dokter/drg/dr agar nama pasien tidak masuk kolom dokter
            if label == "DOCTOR" and value and value.lower() not in listed and not re.match(TITLE, value, re.I):
                continue
            if label == "DOCTOR" and value:          # selalu ditulis "dokter <nama>"
                name = re.sub(rf"^{TITLE}\s*", "", value, flags=re.I)
                value = "dokter " + listed.get(name.lower(), name)
            if value:
                found.setdefault(label, []).append(value)

        warnings_ = []
        if intent is None:
            warnings_.append("Model intent belum dimuat")
        entities = {}
        for label, field in FIELD.items():
            values = found.get(label, [])
            entities[field] = (values[-1] if label == "DATE" else values[0]) if values else None
            if len(set(v.lower() for v in values)) > 1:
                warnings_.append(f"Lebih dari satu {field}: {values}")

        tanggal_iso, w1 = normalize_date(entities["tanggal"], ref)
        lama_iso, w2 = normalize_date(entities["tanggal_lama"], ref)
        jam_24, w3 = normalize_time(entities["jam"])
        warnings_ += [w for w in (w1, w2, w3) if w]
        keperluan = (entities["keperluan"] or "").lower()
        dokter = (entities["dokter"] or "").lower()

        terdaftar = next((f"dokter {d}" for d in doctors if dokter == f"dokter {d}".lower()), None)
        if SPECIALIST_RE.search(text):
            warnings_.append("Permintaan dokter ortho/spesialis: perlu jadwal khusus, diatur admin")
        elif dokter and not terdaftar:
            warnings_.append(f"'{entities['dokter']}' tidak ada di daftar dokter jaga, admin yang menentukan")

        autofill = intent is None or intent in BOOKING_INTENTS
        required_values = {
            "nama_pasien": entities["nama_pasien"],
            "tanggal": tanggal_iso,
            "jam": jam_24,
            "keperluan": entities["keperluan"],
        }
        return {
            "intent": intent,
            "entities": entities,
            "normalisasi": {
                "tanggal_iso": tanggal_iso, "tanggal_lama_iso": lama_iso, "jam_24": jam_24,
                "keperluan_kanonik": self.cfg["purpose_map"].get(keperluan),
                "dokter_terdaftar": terdaftar,
            },
            "missing_fields": [field for field in REQUIRED if required_values[field] is None] if autofill else [],
            "isi_form_otomatis": autofill,
            "status": "menunggu_konfirmasi_admin",
            "peringatan": warnings_,
        }
