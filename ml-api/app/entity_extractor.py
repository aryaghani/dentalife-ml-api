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
MAX_CHARS = 3000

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

# ---------------- Postprocessing: validasi hasil model ----------------
PERIOD = r"(?:pagi|siang|sore|malam)"
DATE_FULL = re.compile(
    rf"\b(?:(?:tanggal|tgl)\.?\s*\d{{1,2}}[/-]\d{{1,2}}(?:[/-]\d{{4}})?|\d{{1,2}}/\d{{1,2}}(?:/\d{{4}})?|\d{{1,2}}-\d{{1,2}}-\d{{4}}|"
    rf"(?:(?:tanggal|tgl)\.?\s*)?\d{{1,2}}\s+(?:{MONTH_RE})(?:\s+\d{{4}})?|(?:tanggal|tgl)\.?\s*\d{{1,2}}|"
    rf"hari ini|besok|besuk|bsk|lusa|minggu depan|{DAY_RE}(?:\s+(?:depan|ini))?)\b", re.I)
HOUR = r"(?:\d{1,2}(?:[.:]\d{2})?|setengah\s+\w+|dua belas|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas)"
TIME_FULL = re.compile(
    rf"\b(?:(?:sekitar\s+)?(?:(?:jam|pukul)\s*{HOUR}(?!\w|[.:]\d)(?:\s+{PERIOD})?|\d{{1,2}}[.:]\d{{2}}(?!\w|[.:]\d)(?:\s+{PERIOD})?|"
    rf"(?<!tgl )(?<!tgl\. )(?<!tanggal )\d{{1,2}}\s+{PERIOD})|{PERIOD})\b", re.I)
STOP = set("""yang yg untuk di ke dari dan atau sama dengan saja aja bisa boleh ada apa apakah jadwal nya ya ga gak tidak dong kak ka min
hari jam pukul besok lusa senin selasa rabu kamis jumat sabtu minggu praktek praktik jaga itu ini kalau kalo mau ingin pengen minta
daftar booking sebelumnya saya aku bebas siapa mana lain juga sudah udah namun tapi tolong maaf izin permisi selamat terima makasih
gigi periksa diperiksa kontrol konsul scaling cabut tambal pasang lepas bersedia datang pakai menggunakan perlu sedang lagi belum
mohon tanya pasien jadi ada batal batalin ganti ubah geser reschedule dokter dok""".split())
DOC_FULL = re.compile(
    rf"\b(?P<title>{TITLE})\s*(?P<name>gigi anak|bedah mulut|ortho\w*|spesialis(?:\s+(?:ortho\w*|anak|bedah mulut))?|\d+|"
    rf"[A-Za-z']+(?-i:(?:[ \t]+[A-Z][a-z']+)?))", re.I)
DOC_FULL = re.compile(DOC_FULL.pattern.replace(r"ortho\w*|spesialis", r"ortho\w*|orto\w*|prostodonsi|sp\.?\s*(?:ort|pros)\w*|spesialis"), re.I)
SPECIALTY = re.compile(r"gigi anak|bedah mulut|orto|prostodonsi|sp\b|spesialis", re.I)
REQUEST_CUE = re.compile(r"\b(?:sama|dengan|ke|oleh|yaitu|mau|ingin|pilih|minta|dari)\s+$", re.I)
NAME_CUE = re.compile(r"\b(?:nama saya|nama|saya bernama|atas nama|a\.n\.?|perkenalkan,?\s+(?:saya|aku)|aku)\s*:?\s+", re.I)

def name_prefix(value):
    """Ambil kata-kata awal yang masih mungkin nama pasien."""
    words, pos = [], 0
    for match in re.finditer(r"(?:[A-Z]\.|[A-Za-z']+)", value):
        if value[pos:match.start()].strip() or match.group().lower() in STOP or len(words) == 4:
            break
        words.append(match.group())
        pos = match.end()
    return value[:pos] if words else ""

def valid_date(text, match):
    before, after = text[:match.start()].lower(), text[match.end():].lower()
    if re.search(r"\blahir\b[^.?!]{0,15}$", before) or re.match(r"\s+(?:yang\s+|yg\s+)?(?:lalu|kemarin)\b", after):
        return False
    return not (match.group().lower() == "minggu" and re.search(r"(?:\d|satu|dua|tiga|empat|per|se)\s*$", before))

def is_greeting(text, match):
    return match.group().lower() in {"pagi", "siang", "sore", "malam"} and bool(
        re.search(r"selamat\s+$", text[:match.start()], re.I)
        or re.match(r"\s+(dok|kak|ka|min)\b", text[match.end():], re.I))

def inside(spans, label):
    return [(start, end) for start, end, found_label in spans if found_label == label]

def overlaps(first, second):
    return first[0] < second[1] and second[0] < first[1]

def refine(text, spans, purposes, doctors):
    """Validasi batas entitas model dan lengkapi dengan pola konservatif."""
    out = []
    dates = [match for match in DATE_FULL.finditer(text) if valid_date(text, match)]
    for label in ("OLD_DATE", "DATE"):
        out += [(*match.span(), label) for match in dates
                if any(overlaps(match.span(), span) for span in inside(spans, label))]
    if not any(label == "DATE" for _, _, label in out):
        out += [(*match.span(), "DATE") for match in dates
                if not any(overlaps(match.span(), (start, end)) for start, end, _ in out)]

    times = [match for match in TIME_FULL.finditer(text) if not is_greeting(text, match)
             and not re.search(r"\b(?:tgl|tanggal)\.?\s*$", text[:match.start()], re.I)]
    exact = [match for match in times if re.search(r"\d|setengah", match.group())]
    model_times = inside(spans, "TIME")
    chosen = [match for match in exact if any(overlaps(match.span(), span) for span in model_times)] or exact \
        or [match for match in times if any(overlaps(match.span(), span) for span in model_times)] or times
    if CHANGE_RE.search(text):
        chosen = sorted(chosen, key=lambda match: not re.search(r"\b(?:jadi|menjadi|ke)\s+$", text[:match.start()], re.I))
    out += [(*match.span(), "TIME") for match in chosen]

    listed = {doctor.lower() for doctor in doctors}
    for match in DOC_FULL.finditer(text):
        name, title = match.group("name").split(), match.group("title").lower().rstrip(".")
        if name[0].lower() in STOP - {"gigi"} or (name[0].lower() == "gigi" and match.group("name").lower() != "gigi anak"):
            continue
        if title == "dok" and not (name[0][0].isupper() or name[0].lower() in listed):
            continue
        if SPECIALTY.match(match.group("name")) and not (
            any(overlaps((match.start(), match.end()), span) for span in inside(spans, "DOCTOR"))
            or REQUEST_CUE.search(text[:match.start()])):
            continue
        end = match.end()
        if len(name) == 2 and name[1].lower() in STOP:
            end = match.start("name") + len(name[0])
        out.append((match.start(), end, "DOCTOR"))
    for start, end in inside(spans, "DOCTOR"):
        if text[start:end].strip(" .,;:!?").lower() in listed and not any(
            overlaps((start, end), (a, b)) for a, b, label in out if label == "DOCTOR"):
            out.append((start, end, "DOCTOR"))

    taken = [(start, end) for start, end, label in out if label == "DOCTOR"]
    names = []
    for start, end in inside(spans, "PATIENT_NAME"):
        value = name_prefix(text[start:end])
        if value and not any(overlaps((start, start + len(value)), span) for span in taken):
            names.append((start, start + len(value), "PATIENT_NAME"))
    if not names:
        for match in NAME_CUE.finditer(text):
            value = name_prefix(text[match.end():match.end() + 60])
            if value:
                names.append((match.end(), match.end() + len(value), "PATIENT_NAME"))
                break
    out += names

    lexicon = []
    for purpose in sorted(purposes, key=len, reverse=True):
        for match in re.finditer(rf"(?<!\w){re.escape(purpose)}(?!\w)", text, re.I):
            if not any(overlaps(match.span(), span) for span in lexicon):
                lexicon.append(match.span())
    model_purposes = inside(spans, "PURPOSE")
    known = [span for span in model_purposes if text[span[0]:span[1]].strip(" .,;:!?").lower() in purposes]
    other = [span for span in model_purposes if not all(
        word.lower() in STOP - {"kontrol", "scaling", "konsul"}
        for word in re.findall(r"\w+", text[span[0]:span[1]]))]
    out += [(*span, "PURPOSE") for span in (known or sorted(lexicon) or other)]
    return sorted(out)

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
    t = " ".join(expr.lower().split())
    t = {"bsk": "besok", "besuk": "besok"}.get(t, t)
    m = re.fullmatch(r"(?:(?:tanggal|tgl)\.?\s*)?(\d{1,2})(?:[/-](\d{1,2})[/-]|\s+([a-z]+)\s+)(\d{4})", t)
    if m:
        month = int(m.group(2)) if m.group(2) else MONTHS.get(m.group(3))
        try:
            return date(int(m.group(4)), month, int(m.group(1))).isoformat(), None
        except (ValueError, TypeError):
            return None, f"'{expr}' bukan tanggal yang valid"
    m = re.fullmatch(r"(?:(?:tanggal|tgl)\.?\s*)?(\d{1,2})[/-](\d{1,2})", t)
    if m and 1 <= int(m.group(2)) <= 12:
        t = f"{m.group(1)} " + next(k for k, v in MONTHS.items() if v == int(m.group(2)))
    if ref is None:
        return None, f"'{expr}' belum dikonversi: waktu pesan tidak diberikan"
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
            expected_labels = {"O"}
            for label in self.cfg.get("labels", []):
                expected_labels.update((f"B-{label}", f"I-{label}"))
            actual_labels = set(getattr(self.model, "classes_", []))
            if expected_labels != actual_labels:
                raise ValueError(
                    f"Label model CRF tidak cocok dengan config.json: "
                    f"hilang={sorted(expected_labels - actual_labels)}, "
                    f"tidak dikenal={sorted(actual_labels - expected_labels)}"
                )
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

    def spans_long(self, text):
        """Pesan panjang diproses per kalimat agar CRF tidak melihat konteks tak terkait."""
        if len(text) <= 200:
            return self.spans(text)
        cuts = [0]
        for match in re.finditer(r"(?<=[.?!])\s+|\n+", text):
            if not re.search(r"\b(?:drg|dr|tgl|a\.n|[A-Z])\.$", text[:match.start()], re.I):
                cuts.append(match.end())
        spans = []
        for start, end in zip(cuts, cuts[1:] + [len(text)]):
            if text[start:end].strip():
                spans.extend((s + start, e + start, label) for s, e, label in self.spans(text[start:end]))
        return spans

    def extract(self, text, message_datetime=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Teks pesan kosong")
        if len(text) > MAX_CHARS:
            raise ValueError(f"Teks melebihi {MAX_CHARS} karakter")
        ref, warnings_ = None, []
        if message_datetime:
            try:
                dt = datetime.fromisoformat(str(message_datetime).replace("Z", "+00:00"))
                ref = (dt.astimezone(self.tz) if dt.tzinfo else dt).date()
            except (ValueError, OverflowError):
                warnings_.append("message_datetime tidak valid, tanggal relatif tidak dikonversi")

        intent = None
        if self.intent_model is not None:
            prepared = normalize_for_intent(text, self.intent_kamus)
            intent = str(self.intent_model.predict([prepared])[0])
        found = {}
        doctors = self.cfg.get("doctors", DOCTORS)
        listed = {d.lower(): d for d in doctors}
        spans = refine(text, sorted(self.spans_long(text)), self.cfg["purpose_map"], doctors)
        for s, e, label in doctor_spans(text, spans, doctors):
            value = clean_value(label, text[s:e])
            # pengaman: nama dokter wajib diawali dokter/drg/dr agar nama pasien tidak masuk kolom dokter
            if label == "DOCTOR" and value and value.lower() not in listed and not re.match(TITLE, value, re.I):
                continue
            if label == "DOCTOR" and value:          # selalu ditulis "dokter <nama>"
                name = re.sub(rf"^{TITLE}\s*", "", value, flags=re.I)
                value = "dokter " + listed.get(name.lower(), name)
            if value:
                found.setdefault(label, []).append(value)

        if intent is None:
            warnings_.append("Model intent belum dimuat")
        entities = {}
        for label, field in FIELD.items():
            values = found.get(label, [])
            latest = label == "DATE" and CHANGE_RE.search(text)
            entities[field] = (values[-1] if latest else values[0]) if values else None
            if len(set(v.lower() for v in values)) > 1:
                warnings_.append(f"Lebih dari satu {field}: {values}")

        tanggal_iso, w1 = normalize_date(entities["tanggal"], ref)
        lama_iso, w2 = normalize_date(entities["tanggal_lama"], ref)
        jam_24, w3 = normalize_time(entities["jam"])
        warnings_ += [w for w in (w1, w2, w3) if w]
        keperluan = (entities["keperluan"] or "").lower()
        dokter = (entities["dokter"] or "").lower()

        terdaftar = next((f"dokter {d}" for d in doctors if dokter == f"dokter {d}".lower()), None)
        if SPECIALIST_RE.search(entities["dokter"] or ""):
            warnings_.append("Permintaan dokter ortho/spesialis: perlu jadwal khusus, diatur admin")
        elif dokter and not terdaftar:
            warnings_.append(f"'{entities['dokter']}' tidak ada di daftar dokter jaga, admin yang menentukan")

        autofill = intent is None or intent in BOOKING_INTENTS
        if intent == "tanya_ketersediaan" and (entities["tanggal"] or entities["jam"]) \
                and (entities["nama_pasien"] or entities["keperluan"]):
            autofill = True
            warnings_.append("Intent terbaca 'tanya_ketersediaan', pastikan pasien memang ingin membuat janji")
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
            "form": {
                "nama_pasien": entities["nama_pasien"],
                "tanggal": tanggal_iso,
                "tanggal_teks": entities["tanggal"],
                "jam": jam_24,
                "jam_teks": entities["jam"],
                "keperluan": self.cfg["purpose_map"].get(keperluan) or entities["keperluan"],
                "dokter": terdaftar or entities["dokter"],
                "dokter_kata_kunci": terdaftar.split(" ", 1)[1] if terdaftar else None,
            },
            "missing_fields": [field for field in REQUIRED if required_values[field] is None] if autofill else [],
            "isi_form_otomatis": autofill,
            "status": "menunggu_konfirmasi_admin",
            "peringatan": warnings_,
        }
