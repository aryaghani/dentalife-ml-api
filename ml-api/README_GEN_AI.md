# Paket Gen AI Dentalife

## Status artefak

Website Dentalife memakai Gemini melalui backend ML API untuk menghasilkan draf konfirmasi yang dapat disalin admin ke WhatsApp. Sistem **tidak terhubung ke WhatsApp**, tidak menerima webhook, dan tidak mengirim pesan. Artefak `models/gen_ai_prompt_pack.joblib` adalah **paket prompt dan konfigurasi**, bukan bobot model generatif. `app/gen/generator.py` mengirim prompt ke model Gemini yang ditentukan melalui environment backend.

Terdapat mekanisme templat lokal di `generator.py`. Jika API tidak dikonfigurasi atau gagal, draf tetap dibuat dari templat. Website perlu menampilkan draf dan status sumbernya; admin meninjau, menyalin, lalu mengirim manual.

## Berkas

- `build_gen_ai_prompt_pack.py` — pembangun artefak `.joblib`.
- `models/gen_ai_prompt_pack.joblib` — prompt sistem, contoh, dan parameter generasi.
- `app/gen/prompts.py` — loader artefak serta pembentuk user prompt.
- `app/entity_extractor.py` dan `models/crf_model.joblib` — ekstraksi entitas untuk permintaan booking.
- `models/config.json` — backend ekstraksi, daftar dokter, serta normalisasi keperluan.
- `.env.example` — contoh konfigurasi API.

## Ekstraksi booking

ML API menyediakan `POST /api/v1/extract-booking` dengan body berisi `text` dan
`message_datetime` opsional (ISO 8601). Tanggal relatif seperti “besok” hanya
dikonversi jika waktu pesan diberikan. Backend CRF memerlukan `sklearn-crfsuite`,
yang sudah dicantumkan di `requirements.txt`; konfigurasi model ada di
`models/config.json`. Endpoint menerima 1–3.000 karakter; pesan lebih dari 200
karakter diproses per kalimat. Respons tetap menyediakan `entities` dan
`normalisasi` untuk kompatibilitas klien, serta `form` berisi nilai siap isi.

## Konfigurasi

Salin `.env.example` menjadi `.env`, lalu isi:

```env
GEMINI_API_KEY=isi_api_key
GEMINI_MODEL=nama-model-gemini
KLINIK_NAMA=Klinik Dentalife
LLM_TIMEOUT_MS=8000
```

Jangan commit API key atau `.env` ke repository.
API key hanya disimpan di backend. Jangan pernah mengirimnya ke kode browser/frontend.

## Membuat ulang artefak

Aktifkan virtual environment, jalankan:

```powershell
python build_gen_ai_prompt_pack.py
```

Jalankan perintah tersebut dari direktori `ml-api` setelah mengaktifkan virtual environment.

Hanya muat file `.joblib` yang dibuat dan ditinjau oleh tim. `joblib.load` memakai serialisasi Python dan tidak boleh dipakai untuk file yang tidak dipercaya.

## Memakai model generatif lokal

Untuk memakai model lokal yang benar-benar menghasilkan teks (misalnya GGUF, ONNX, atau bobot TensorFlow), proyek perlu menambah runtime model, API/model weight, tokenizer, dan artefak yang kompatibel. `.joblib` tidak cocok untuk menyimpan bobot LLM skala besar atau arsitektur model. Alternatif yang umum: Hugging Face Transformers atau Ollama/llama.cpp.
