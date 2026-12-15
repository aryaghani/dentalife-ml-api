# Paket Gen AI Dentalife

## Status artefak

Repository ini memakai Gemini melalui API untuk menghasilkan draf WhatsApp. Artefak `models/gen_ai_prompt_pack.joblib` adalah **paket prompt dan konfigurasi**, bukan bobot model generatif. File ini tidak dapat menghasilkan teks sendiri; `app/gen/generator.py` mengirim prompt dari paket tersebut ke model Gemini yang ditentukan melalui lingkungan.

Terdapat juga mekanisme templat lokal di `generator.py`. Jika API tidak dikonfigurasi atau gagal, draf tetap dibuat dari templat tanpa berhenti.

## Berkas

- `build_gen_ai_prompt_pack.py` — pembangun artefak `.joblib`.
- `models/gen_ai_prompt_pack.joblib` — prompt sistem, contoh, dan parameter generasi.
- `app/gen/prompts.py` — loader artefak serta pembentuk user prompt.
- `.env.example` — contoh konfigurasi API.

## Konfigurasi

Salin `.env.example` menjadi `.env`, lalu isi:

```env
GEMINI_API_KEY=isi_api_key
GEMINI_MODEL=nama-model-gemini
KLINIK_NAMA=Klinik Dentalife
LLM_TIMEOUT_MS=8000
```

Jangan commit API key atau `.env` ke repository.

## Membuat ulang artefak

Aktifkan virtual environment, jalankan:

```powershell
& c:\Capstone\.venv\Scripts\python.exe c:\Capstone\ml-api\build_gen_ai_prompt_pack.py
```

Hanya muat file `.joblib` yang dibuat dan ditinjau oleh tim. `joblib.load` memakai serialisasi Python dan tidak boleh dipakai untuk file yang tidak dipercaya.

## Memakai model generatif lokal

Untuk memakai model lokal yang benar-benar menghasilkan teks (misalnya GGUF, ONNX, atau bobot TensorFlow), proyek perlu menambah runtime model, API/model weight, tokenizer, dan artefak yang kompatibel. `.joblib` tidak cocok untuk menyimpan bobot LLM skala besar atau arsitektur model. Alternatif yang umum: Hugging Face Transformers atau Ollama/llama.cpp.
