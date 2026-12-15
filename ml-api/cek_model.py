import joblib, json

print("Mulai cek model...")

a = joblib.load("models/dentalife_intent_model.joblib")
print("Isi artifact:", list(a.keys()))
print("Daftar intent:", a["labels"])
print("Contoh prediksi:", a["pipeline"].predict(["besok jam 2 bisa daftar tambal gigi?"]))

m = joblib.load("models/model_prediksi_batal.joblib")
print("Model batal termuat:", type(m).__name__)
print("Info:", json.load(open("models/model_prediksi_batal_info.json")))

print("Selesai, semua model berhasil dimuat.")