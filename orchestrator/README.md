# Dentalife Website Orchestrator

Backend perantara antara website dan ML API. Alurnya hanya menyiapkan hasil untuk ditampilkan di website: tidak ada webhook WhatsApp, API pengiriman, atau pengiriman pesan otomatis.

## Endpoint website

### `POST /api/website/appointments/evaluate`

Mengevaluasi janji dan, secara default, meminta ML API membuat draf konfirmasi. Risk score opsional dan hanya dihitung jika `lead_time_hari` diberikan.

Contoh request:

```json
{
  "id_janji": "JN-001",
  "id_pasien": "PS-001",
  "nama_pasien": "Budi Santoso",
  "tanggal": "2026-12-18",
  "hari": "Jumat",
  "jam_mulai": "10:00",
  "nama_dokter": "drg. Siti Rahmawati",
  "keperluan": "Scaling",
  "pasien_baru": false,
  "lead_time_hari": 3,
  "include_confirmation": true
}
```

Respons memuat `risiko` (bisa `null`), `konfirmasi` (bisa `null` bila `include_confirmation` false), `pesan_dikirim: false`, dan `tindakan_admin`. Di dalam `konfirmasi`, `draft` adalah teks yang dapat diedit, `sumber` berisi `llm` atau `template`, dan `pengiriman: "manual"` menegaskan bahwa tidak ada pengiriman otomatis.

Website sebaiknya menampilkan draf, memberi tombol salin, dan meminta admin meninjau sebelum admin mengirimnya sendiri melalui WhatsApp. Jangan tampilkan status “terkirim” karena layanan ini tidak punya integrasi pengiriman.

### `GET /health`

Memeriksa status orchestrator dan alamat ML API yang dikonfigurasi.

Endpoint lama `POST /api/janji/evaluasi` tetap ada sebagai alias tersembunyi untuk kompatibilitas klien terdahulu. Klien baru sebaiknya memakai `/api/website/appointments/evaluate`.

## Alur website yang disarankan

1. Admin memasukkan/mengoreksi data janji pada form website.
2. Jika website memiliki teks bebas yang perlu dibantu ekstraksinya, panggil ML API `POST /api/v1/extract-booking` dan tampilkan hasil sebagai saran, bukan data final.
3. Setelah admin meninjau data, website memanggil endpoint evaluasi di atas.
4. Website menampilkan draf dan peringatan, menyediakan fungsi salin, lalu admin mengirim pesan manual melalui WhatsApp.
5. Simpan status pengiriman hanya jika admin secara eksplisit mencatatnya di sistem website; orchestrator tidak dapat mengetahui apakah pesan benar-benar terkirim.

## Menjalankan dan menguji

Jalankan service dari root repository menggunakan Docker Compose, atau dari direktori ini dengan environment `ML_API_BASE_URL` mengarah ke ML API dan `ML_API_TIMEOUT` lebih besar daripada timeout Gemini di ML API. Port lokal orchestrator adalah `8001`.

Tes unit alur website (tanpa server ML API nyata):

```powershell
python -m pytest test_website_flow.py -q
```

Dokumentasi interaktif tersedia di `/docs` ketika service berjalan.

## Catatan operasional

- API key Gemini hanya disimpan di environment ML API, tidak di browser.
- Draf dapat berasal dari template jika Gemini gagal; tampilkan `sumber`, `kode_peringatan`, dan `peringatan`.
- Skor risiko adalah estimasi pembatalan, bukan saran medis atau keputusan otomatis. Metadata model saat ini menyebut data dummy.
- Jangan mencatat data pasien atau teks pesan ke log/analytics yang tidak memiliki kontrol akses dan retensi sesuai kebijakan klinik.
