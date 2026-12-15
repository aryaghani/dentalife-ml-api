# Dentalife ML API

API backend untuk membantu operasional klinik gigi Dentalife dalam memahami pesan pasien, memprediksi risiko pembatalan janji, dan membuat draf konfirmasi WhatsApp. Proyek ini terdiri dari dua layanan FastAPI yang dijalankan bersama melalui Docker Compose.

## Arsitektur

```text
Klien / aplikasi
      |
      v
Orchestrator (:8001) ----------------> ML API (:8000)
      |                                      |
      |                                      +-- Model intent
      |                                      +-- Model risiko pembatalan
      |                                      +-- Prompt pack dan Gemini
      v
Balasan WhatsApp / hasil evaluasi janji
```

- **ML API** (`ml-api`) memuat artefak machine-learning, menjalankan prediksi, dan menghasilkan draf pesan.
- **Orchestrator** (`orchestrator`) menjadi lapisan integrasi yang memanggil ML API, menentukan alur pesan, dan menormalkan error menjadi respons Indonesia.
- **Docker Compose** menghubungkan kedua layanan dan mengeksekusi pengecekan kesehatan sebelum orchestrator dianggap siap.

## Fitur utama

- Mengklasifikasikan pesan pasien menjadi intent: `buat_janji`, `ubah_jadwal`, `batal_janji`, `tanya_ketersediaan`, `tanya_info`, atau `lainnya`.
- Menghitung probabilitas pembatalan berdasarkan status pasien baru dan lead time janji.
- Menghasilkan draf konfirmasi WhatsApp menggunakan Gemini.
- Menyediakan templat lokal sebagai cadangan jika Gemini tidak dikonfigurasi atau gagal.
- Mengirim pesan berkeyakinan rendah atau intent tidak dikenal ke alur admin.
- Memformat tanggal dan jam dalam bahasa Indonesia.
- Mengembalikan pesan validasi dan error yang konsisten dalam bahasa Indonesia.

## Struktur proyek

```text
.
├── docker-compose.yml
├── .env.example
├── ml-api/
│   ├── app/
│   │   ├── main.py                 # Endpoint ML API
│   │   ├── schemas.py              # Skema request dan response Pydantic
│   │   ├── config.py               # Konfigurasi lingkungan
│   │   ├── errors.py               # Penanganan error terpusat
│   │   ├── ml/
│   │   │   ├── intent.py           # Prediksi intent pesan
│   │   │   └── cancel_risk.py      # Prediksi risiko pembatalan
│   │   └── gen/
│   │       ├── generator.py        # Gemini dan templat fallback
│   │       └── prompts.py          # Loader prompt pack
│   ├── models/                     # Artefak model .joblib
│   ├── tests/                      # Test API
│   ├── README_GEN_AI.md            # Dokumentasi fungsi Gen AI
│   └── Dockerfile
├── orchestrator/
│   ├── main.py                     # Endpoint integrasi dan routing pesan
│   ├── ml_client.py                # Klien HTTP dan normalisasi payload
│   ├── test_orchestrator.py        # Test orchestrator
│   └── Dockerfile
└── README.md
```

## Persyaratan

- Docker Engine dan Docker Compose, atau
- Python 3.12 untuk menjalankan layanan secara lokal.

## Konfigurasi lingkungan

Salin `.env.example` menjadi `.env` di direktori root:

```bash
cp .env.example .env
```

| Variabel | Layanan | Default | Fungsi |
|---|---|---|---|
| `GEMINI_API_KEY` | ML API | kosong | API key Google Gemini |
| `GEMINI_MODEL` | ML API | kosong | Nama model Gemini |
| `KLINIK_NAMA` | ML API dan orchestrator | `Klinik Dentalife` | Nama klinik pada teks balasan |
| `LLM_TIMEOUT_MS` | ML API | `8000` | Batas tunggu permintaan Gemini dalam milidetik |
| `CORS_ORIGINS` | ML API | `http://localhost:5173` | Origin CORS, dipisahkan koma |
| `ML_API_TIMEOUT` | Orchestrator | `15.0` | Batas tunggu panggilan ke ML API dalam detik |
| `AMBANG_KEYAKINAN_INTENT` | Orchestrator | `0.30` | Keyakinan minimum sebelum intent diproses otomatis |

Jangan menyimpan API key nyata di Git. Tambahkan `.env` ke `.gitignore`.

## Menjalankan dengan Docker

```bash
docker compose up --build
```

Layanan tersedia di:

- ML API: `http://localhost:8000`
- Orchestrator: `http://localhost:8001`
- Dokumentasi ML API: `http://localhost:8000/docs`
- Dokumentasi orchestrator: `http://localhost:8001/docs`

Periksa kesehatan layanan:

```bash
curl http://localhost:8000/health
curl http://localhost:8001/health
```

Hentikan layanan:

```bash
docker compose down
```

## Menjalankan secara lokal

Buat virtual environment dan jalankan ML API:

```bash
cd ml-api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Buka terminal kedua untuk orchestrator:

```bash
cd orchestrator
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest
export ML_API_BASE_URL=http://127.0.0.1:8000
uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

## Endpoint ML API

### `GET /health`

Memeriksa status API dan apakah model intent serta risiko pembatalan berhasil dimuat.

### `POST /predict-intent`

Memproses teks pesan pasien.

```json
{
  "text": "Besok jam 10 masih ada slot untuk scaling?"
}
```

Response memuat label intent, confidence, teks yang sudah dibersihkan, dan nama model.

### `POST /predict-cancel-risk`

Memperkirakan risiko pembatalan janji.

```json
{
  "pasien_baru": true,
  "lead_time_hari": 14,
  "jam_mulai": "09:00",
  "hari": "Senin",
  "keperluan": "Konsultasi"
}
```

`hari` harus `Senin`, `Selasa`, `Rabu`, `Kamis`, `Jumat`, atau `Sabtu`. Response berisi `skor` dan kategori `Tinggi`, `Sedang`, atau `Rendah`.

### `POST /generate-confirmation`

Membuat draf konfirmasi janji.

```json
{
  "nama_pasien": "Budi Santoso",
  "tanggal": "2026-12-18",
  "jam_mulai": "10:00",
  "nama_dokter": "drg. Siti Rahmawati",
  "keperluan": "Scaling",
  "pasien_baru": false,
  "lead_time_hari": 14
}
```

`sumber` bernilai `llm` bila teks berhasil dibuat Gemini, atau `template` bila memakai fallback. Jika risiko tinggi, instruksi pada prompt dibuat lebih tegas, tetapi skor dan kategori tidak ditampilkan kepada pasien.

## Endpoint Orchestrator

### `POST /api/janji/evaluasi`

Menilai risiko pembatalan dan/atau membuat draf konfirmasi untuk satu janji.

```json
{
  "id_janji": "JANJI-001",
  "id_pasien": "PASIEN-001",
  "nama_pasien": "Budi Santoso",
  "tanggal": "2026-12-18",
  "hari": "Jumat",
  "jam_mulai": "10:00",
  "nama_dokter": "drg. Siti Rahmawati",
  "keperluan": "Scaling",
  "pasien_baru": false,
  "lead_time_hari": 14,
  "include_confirmation": true
}
```

Risiko tidak dihitung jika `lead_time_hari` kosong. Konfirmasi tetap dapat dibuat.

### `POST /api/whatsapp/webhook`

Penerima pesan sederhana untuk integrasi WhatsApp adaptor (bukan format webhook resmi Meta).

```json
{
  "pengirim": "628123456789",
  "text": "Saya ingin ubah jadwal janji saya",
  "data_janji": {
    "nama_pasien": "Budi Santoso",
    "tanggal": "2026-12-18",
    "jam_mulai": "10:00",
    "nama_dokter": "drg. Siti Rahmawati"
  }
}
```

Orchestrator memetakan intent dan keyakinan ke alur berikut:

| Intent | Alur | Tinjauan admin |
|---|---|---|
| `buat_janji` | `booking` | Ya |
| `ubah_jadwal` | `booking` | Ya |
| `batal_janji` | `booking` | Ya |
| `tanya_ketersediaan` | `jadwal` | Ya |
| `tanya_info` | `info` | Ya |
| `lainnya` | `lainnya` | Tidak |

Jika confidence di bawah `AMBANG_KEYAKINAN_INTENT`, intent dipaksa ke alur `admin` tanpa mempercayai label model.

## Alur prediksi dan generasi

1. ML API memuat model intent dan model risiko saat proses startup.
2. Teks intent dinormalisasi, termasuk penyesuaian singkatan dan penghapusan karakter non-alfanumerik yang tidak diperlukan.
3. Model intent mengembalikan label beserta confidence.
4. Orchestrator memutuskan alur dan menyusun balasan berdasarkan keyakinan serta data janji yang tersedia.
5. Untuk draf konfirmasi, ML API menghitung risiko (bila lead time tersedia), memanggil Gemini, lalu memvalidasi bahwa teks menyertakan tanggal, jam, dan dokter yang diberikan.
6. Jika Gemini gagal, tidak dikonfigurasi, atau menghasilkan draf yang tidak sesuai fakta, API memakai templat lokal.

## Pengujian

Jalankan test ML API:

```bash
cd ml-api
pytest -q
```

Jalankan test orchestrator:

```bash
cd orchestrator
pytest -q
```

Test mencakup validasi skema, prediksi dasar, routing intent, keyakinan rendah, format payload, penanganan timeout/kegagalan ML API, dan perilaku tanpa lead time.
