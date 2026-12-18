# Dentalife ML API

Layanan FastAPI di balik website Dentalife. Website mengirim data formulir/teks ke API untuk ekstraksi, prediksi risiko, dan pembuatan draf konfirmasi. Tidak ada koneksi ke WhatsApp/Meta dan tidak ada pengiriman pesan otomatis; admin meninjau, menyalin draf dari website, lalu mengirimnya sendiri lewat WhatsApp.

## Struktur folder dan kegunaan file

### Root `ml-api/`

| File/folder | Kegunaan |
|---|---|
| `app/` | Kode aplikasi FastAPI dan modul pemrosesan. Rincian file ada di bawah. |
| `models/` | Artefak model terlatih, konfigurasi ekstraktor, dan prompt pack yang dibaca aplikasi saat startup. Jangan mengganti artefak tanpa memeriksa kompatibilitasnya. |
| `tests/` | Tes endpoint ML API dan perilaku generator. Tes alur website orchestrator berada di `../orchestrator/test_website_flow.py`. |
| `Dockerfile` | Membuat image layanan ML API. Image memasang `requirements.txt`, menyalin `app/` dan `models/`, lalu menjalankan Uvicorn pada port 8000. |
| `requirements.txt` | Daftar dependensi Python layanan, termasuk FastAPI, Pydantic, scikit-learn, CRF, dan Google GenAI SDK. |
| `README_GEN_AI.md` | Catatan yang lebih khusus tentang generator Gemini dan artefak prompt pack. README ini menjadi panduan umum untuk keseluruhan folder. |
| `build_gen_ai_prompt_pack.py` | Membuat ulang `models/gen_ai_prompt_pack.joblib` dari prompt/config yang ada pada script. Ini tidak melatih atau menyimpan bobot LLM. |
| `cek_model.py` | Script diagnostik sederhana untuk memuat artefak intent dan risiko serta menampilkan metadata/contoh prediksi. Jalankan dari direktori `ml-api`. |
| `cek_versi.py` | Script pemeriksaan versi scikit-learn yang tersimpan di artefak joblib. Memerlukan path artefak sebagai argumen. |
| `.env.example` | Contoh konfigurasi environment untuk API Gemini, nama klinik, timeout, dan CORS. Salin menjadi `.env` lokal dan isi sendiri; jangan commit rahasia. |
| `.env` | Konfigurasi lokal yang tidak boleh dibagikan atau dimasukkan ke Git. Nilainya sengaja tidak didokumentasikan di sini. |
| `.gitignore` | Mengecualikan environment virtual, cache/test output, file `.env`, dan file editor/OS dari Git. |
| `.dockerignore` | Mengecualikan environment lokal, cache, dan metadata Git dari konteks build Docker. |
| `venv/` | Environment Python lokal, bukan source. Tidak perlu dimasukkan ke commit atau Docker image. |

### `app/`

| File/folder | Kegunaan |
|---|---|
| `main.py` | Titik masuk FastAPI. Memuat model saat startup, mengatur CORS/error handler, health check, dan seluruh endpoint ML API. |
| `schemas.py` | Kontrak request/response dan validasi field dengan Pydantic, misalnya batas panjang pesan, format tanggal/jam, dan kategori risiko. |
| `config.py` | Membaca environment seperti `GEMINI_API_KEY`, `GEMINI_MODEL`, `KLINIK_NAMA`, `LLM_TIMEOUT_MS`, dan `CORS_ORIGINS`. |
| `errors.py` | Mengubah input tidak valid menjadi respons HTTP 422 dalam bahasa Indonesia dan menangani error tak terduga tanpa membocorkan detail internal. |
| `entity_extractor.py` | Mengambil nama pasien, tanggal, jam, keperluan, dokter dan tanggal lama dari teks yang dimasukkan/diproses di website; menentukan intent; menormalisasi tanggal/jam; serta mengembalikan missing fields dan peringatan. Mendukung backend CRF dan konfigurasi spaCy, serta memakai aturan pola sebagai pelengkap. |
| `ml/intent.py` | Memuat model intent, membersihkan teks sesuai preprocessing pelatihan, lalu menghasilkan label intent dan confidence. |
| `ml/cancel_risk.py` | Memuat model risiko pembatalan dan mengubah hasil probabilitas menjadi kategori Tinggi/Sedang/Rendah berdasarkan ambang pada metadata. |
| `ml/ml_client.py` | Klien HTTP untuk memanggil ML API dari service lain. File ini ada sebagai modul klien, namun kontrak yang dipakai orchestrator saat ini juga memiliki implementasi sendiri di `orchestrator/ml_client.py`; perubahan kontrak sebaiknya diselaraskan pada keduanya. |
| `gen/generator.py` | Membuat draf konfirmasi melalui Gemini dan mengganti hasil dengan template lokal jika layanan gagal/tidak dikonfigurasi atau hasil tidak memenuhi pemeriksaan dasar. Dapat menyertakan prediksi risiko untuk menyesuaikan nada draf. |
| `gen/prompts.py` | Memuat prompt pack terpercaya, menyediakan prompt fallback, dan menyusun prompt berdasarkan data janji. |
| `test_penanganan_error.py` | Tes untuk fallback generator, error/validasi input, risiko, dan format respons error. Namanya diawali `test_`, sehingga ikut dikumpulkan oleh pytest. |
| `__init__.py` | Penanda package Python `app`. |

### `models/`

| File | Kegunaan |
|---|---|
| `dentalife_intent_model.joblib` | Artefak classifier intent beserta pipeline, kamus normalisasi, label, dan metadata. Label saat ini mencakup `buat_janji`, `ubah_jadwal`, `batal_janji`, `tanya_ketersediaan`, `tanya_info`, dan `lainnya`. |
| `model_prediksi_batal.joblib` | Model prediksi probabilitas pembatalan janji. Memuat joblib hanya dari sumber yang dipercaya. |
| `model_prediksi_batal_info.json` | Metadata model risiko: kolom input yang digunakan, ambang kategori, metrik, dan catatan kualitas data. Metadata menyatakan data contoh/dummy, bukan performa data klinik nyata. |
| `crf_model.joblib` | Model CRF untuk entity extraction. Bergantung pada kompatibilitas versi/library saat artefak dibuat. |
| `config.json` | Konfigurasi entity extraction: backend, dokter yang dikenal, dan pemetaan istilah keperluan ke nama kanonik. |
| `gen_ai_prompt_pack.joblib` | Prompt sistem dan konfigurasi generasi. Bukan model generatif atau bobot Gemini. |

### `tests/`

| File | Kegunaan |
|---|---|
| `test_api.py` | Tes health check, klasifikasi intent, prediksi risiko, dan endpoint ekstraksi booking. |

## Endpoint ML API

Alamat lokal default: `http://127.0.0.1:8000`. FastAPI juga menyediakan dokumentasi interaktif di `/docs`.

| Method dan path | Fungsi | Catatan kontrak |
|---|---|---|
| `GET /health` | Status service dan status muat model (`intent_model`, `cancel_risk_model`, `entity_extractor`). | Nilai `true` menunjukkan komponen berhasil diinisialisasi. |
| `POST /predict-intent` | Klasifikasi intent pesan. | Request: `{"text":"..."}`. Respons memuat `intent`, `confidence`, `input_bersih`, `model_name`. |
| `POST /predict-cancel-risk` | Estimasi probabilitas pembatalan. | Wajib: `pasien_baru`, `lead_time_hari` (0–365), `jam_mulai` (`HH:MM`), `hari`, `keperluan`. Respons: `skor` 0–1 dan kategori. Model saat ini hanya memakai sebagian kolom yang diterima; lihat metadata risiko. |
| `POST /generate-confirmation` | Membuat draf konfirmasi untuk ditampilkan di website. | Wajib: nama pasien, tanggal ISO, jam, nama dokter, keperluan; pasien baru dan lead time opsional. Respons menyertakan `draft`, `sumber` (`llm`/`template`), `pengiriman: "manual"`, `pesan_dikirim: false`, dan info peringatan/risiko. Endpoint ini tidak mengirim pesan. |
| `POST /api/v1/extract-booking` | Mengekstrak data janji dari teks yang diberikan melalui website. | Request: `text` (1–3000 karakter), `message_datetime` opsional dalam ISO 8601. Respons memuat `intent`, `entities`, `normalisasi`, `form`, `missing_fields`, `isi_form_otomatis`, `status`, `peringatan`. Pesan lebih dari 200 karakter diproses per kalimat. |

Contoh panggilan ekstraksi:

```json
{
  "text": "Nama saya Budi Santoso, saya ingin scaling besok pukul 10 pagi",
  "message_datetime": "2026-12-17T09:00:00+07:00"
}
```

Tanggal relatif memerlukan waktu referensi agar dapat dinormalisasi. Bila tanggal atau jam ambigu, aplikasi website harus memeriksa `missing_fields` dan `peringatan`, meminta klarifikasi, dan tidak menganggap tebakan model sebagai konfirmasi pasien.

Input tidak valid umumnya dibalas dengan HTTP 422 dan struktur `error`, `pesan`, serta `detail`. Error internal umumnya dibalas HTTP 500 dengan pesan generik. Generator juga dapat mengembalikan HTTP 200 dengan `sumber: "template"` saat Gemini gagal; website sebaiknya tetap menampilkan `kode_peringatan` dan `peringatan`. Hasilnya tetap draf untuk disalin admin—bukan status bahwa pesan sudah dikirim.

> Endpoint ekstraksi booking ini berada di ML API port 8000. Website bisa memanggilnya untuk membantu mengisi formulir, kemudian mengirim data yang telah ditinjau admin ke endpoint orchestrator `POST /api/website/appointments/evaluate` pada port 8001. Tidak ada route webhook/auto-reply WhatsApp.

## Menjalankan lokal

Dari PowerShell pada direktori `ml-api`, setelah environment Python aktif:

```powershell
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Untuk menjalankan tes internal ML API:

```powershell
python -m pytest tests/test_api.py app/test_penanganan_error.py -q
```

Untuk sistem Docker Compose, konfigurasi orkestrasi berada di `../docker-compose.yml`. Environment terkait mencakup `GEMINI_API_KEY`, `GEMINI_MODEL`, `KLINIK_NAMA`, `LLM_TIMEOUT_MS`, `ML_API_TIMEOUT`, dan `CORS_ORIGINS`. Timeout orchestrator perlu lebih besar dari timeout Gemini ML API agar fallback template sempat dikirim.

## Yang perlu dilakukan frontend (FS)

1. **Bangun alur website end-to-end.** Untuk autofill booking, panggil `POST /api/v1/extract-booking` pada ML API; setelah admin mengoreksi dan menyetujui data formulir, panggil `POST /api/website/appointments/evaluate` pada orchestrator untuk menyiapkan draf.
2. **Autofill sebagai saran.** Isi form dari `entities`/`normalisasi`, tetapi jangan langsung menyimpan atau mengirim janji. Tampilkan data hasil ekstraksi agar admin/pasien meninjau dan mengonfirmasi.
3. **Tangani field yang belum pasti.** Tampilkan form untuk semua `missing_fields`; tampilkan peringatan tanggal/jam ambigu dan nama dokter tidak dikenal. Jangan mengubah tanggal/jam ambigu menjadi nilai default diam-diam.
4. **Sediakan salin dan pengiriman manual.** Tampilkan `draft` yang bisa diedit serta tombol salin. Tampilkan instruksi bahwa admin harus mengirim sendiri melalui WhatsApp. Jika `sumber` adalah `template`, tampilkan pemberitahuan dari `peringatan`; jangan tampilkan tombol kirim otomatis atau status terkirim.
5. **Tangani HTTP error.** Untuk 422, gunakan `pesan` atau `detail` untuk menandai field; sediakan pesan retry untuk 5xx/timeout. Jangan tampilkan stack trace atau kredensial.
6. **Konfigurasi URL dan CORS.** Gunakan base URL berbeda untuk development/staging/production. Daftarkan origin frontend yang tepat di `CORS_ORIGINS`; jangan memakai wildcard production tanpa alasan.
7. **Bangun UI aman untuk data pasien.** Jangan log teks pelanggan, nama, nomor kontak, atau respons berisi data pasien ke analytics/log publik. Terapkan kontrol akses dan kebijakan retensi sesuai aturan klinik.
8. **Uji kontrak dengan API nyata/stub.** Cakup loading, timeout, offline, respons partial, nama dokter tidak terdaftar, tanggal tanpa `message_datetime`, serta konfirmasi/edit sebelum penyimpanan.

## Saran perbaikan berikutnya

- **Evaluasi model risiko sebelum dipakai operasional.** Metadata menyebut data dummy; skor/kategori belum layak menjadi dasar keputusan klinis atau pembatasan pasien. Latih dan evaluasi ulang dengan data nyata yang dianonimkan, persetujuan yang sesuai, dan validasi bias.
- **Samakan kontrak klien.** Implementasi `ml-api/app/ml/ml_client.py` dan `orchestrator/ml_client.py` tampak berbeda dalam sanitasi/default/validasi. Pilih satu sumber kontrak atau tambah tes kontrak bersama.
- **Perluas pengujian extractor.** Tes kini mencakup tanggal numerik tanpa waktu pesan, pesan panjang per kalimat, form response, dan batas 3.000 karakter. Tambahkan kasus multi-tanggal perubahan jadwal serta variasi dokter/intent sebelum rilis operasional.
- **Perjelas tanggal absolut.** Parser menerima bulan/tanggal sederhana tetapi frontend perlu menyampaikan bahwa tanggal hasil normalisasi dapat memiliki peringatan dan wajib dikonfirmasi.
- **Kunci kompatibilitas artefak.** Dokumentasikan versi Python/scikit-learn/library pelatihan untuk tiap joblib dan tambahkan pemeriksaan startup yang memberi pesan jelas bila artefak gagal dimuat.
- **Pertahankan batas integrasi manual.** Jangan menambahkan webhook, WhatsApp Business API, tombol auto-send, atau status pengiriman kecuali kebutuhan produk berubah dan ada persetujuan eksplisit.
- **Buat dokumentasi konfigurasi tanpa rahasia.** Pertahankan `.env.example` sebagai sumber konfigurasi yang dapat dibagikan, dan pastikan `.env` tetap diabaikan Git.

## Batasan dan keamanan

- File `.joblib` menggunakan deserialisasi Python; muat hanya artefak dari sumber tepercaya.
- Confidence intent dan skor risiko bukan kepastian. Semua booking, pembatalan, dan perubahan jadwal tetap perlu mengikuti proses persetujuan manusia yang ditetapkan klinik.
- Jangan memasukkan API key Gemini ke frontend. Kunci hanya berada di environment ML API.
- `README_GEN_AI.md` menjelaskan rincian tambahan tentang prompt pack dan generator.
