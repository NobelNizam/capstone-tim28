# Naskah Demo Sprint 1 — Tim 28

**Judul:** Prakiraan Perubahan Suhu Ruang Meja 15–60 Menit ke Depan
**Tim:** 28
**Durasi:** 3–5 menit
**Pembimbing:** Christyan Tamaro Nadeak

## 1. Tujuan Demonstrasi

Demo Sprint 1 bertujuan menunjukkan proses pengumpulan dan pemeriksaan data, penetapan protokol eksperimen, implementasi model, serta perbandingan hasil prediksi perubahan suhu ruang meja.

Target prediksi adalah perubahan suhu pada empat horizon, yaitu +15, +30, +45, dan +60 menit berdasarkan data historis selama 120 menit.

## 2. Susunan Demonstrasi

| Waktu | Peran | File atau Bagian yang Ditampilkan | Penjelasan |
|---|---|---|---|
| 0:00–0:45 | Penjaga Data | `sprint/sprint1/laporan/mutu-data.md` | Menjelaskan sumber data, tujuh sesi rekaman, pemeriksaan mutu, dan alasan perubahan target dari daya menjadi suhu ruang. |
| 0:45–1:45 | Koordinator | `src/protokol/PROTOKOL.md` dan `data/MANIFEST.json` | Menjelaskan enam kanal masukan, riwayat 120 menit, empat horizon prediksi, serta pembagian data latih, validasi, dan uji. |
| 1:45–3:30 | Pengembang Model dan Analis | `sprint/sprint1/laporan/hasil_komparasi.md` | Menampilkan hasil evaluasi enam pendekatan, membandingkan MAE, RMSE, dan R². |
| 3:30–5:00 | Koordinator dan Reproduksi | `sprint/sprint1/sprint-goal.md` dan `run_all.py` | Menjelaskan hasil Sprint 1, pengujian, keterbatasan eksperimen, dan rencana Sprint 2. |

## 3. Materi yang Ditampilkan

### A. Pemeriksaan Data

Data berasal dari tujuh sesi rekaman. Target awal berupa prediksi daya listrik, tetapi target diubah menjadi perubahan suhu ruang karena daya kanal kipas tidak memiliki variasi yang memadai.

Target aktual dihitung menggunakan rumus:

`Perubahan suhu = suhu(t + h) - suhu(t)`

dengan h adalah 15, 30, 45, dan 60 menit.

### B. Protokol Eksperimen

- Riwayat data: 120 menit.
- Jumlah kanal masukan: 6.
- Bentuk masukan: `[6, 120]`.
- Horizon prediksi: 15, 30, 45, dan 60 menit.
- Data latih: 566 sampel.
- Data validasi: 376 sampel.
- Data uji: 62 sampel.
- Seed eksperimen: 1.

Data uji belum digunakan dalam evaluasi hasil Sprint 1.

### C. Model yang Dibandingkan

Enam pendekatan yang digunakan:

1. Transfer Learning + Autoencoder (123450005).
2. RNN (123450033).
3. CNN 1-D (123450116).
4. Transformer (123450117).
5. Persistensi (non-DL).
6. Baseline Ridge.

### D. Hasil Evaluasi Model

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Persistensi | 0,476495 | 1,237080 | -0,116993 |
| Transfer Learning + AE | 0,498875 | 1,225450 | -0,096091 |
| RNN | 0,512206 | 1,281801 | -0,199213 |
| CNN 1-D | 0,569299 | 1,187847 | -0,029856 |
| Transformer | 0,580669 | 1,327238 | -0,285739 |
| Baseline Ridge | 2,994158 | 7,669803 | -41,936185 |

### E. Analisis Hasil

Berdasarkan hasil validasi:

- Persistensi memperoleh MAE terendah sebesar 0,476495 °C.
- Transfer Learning + Autoencoder memperoleh MAE terendah di antara model deep learning, yaitu 0,498875 °C.
- CNN 1-D memperoleh RMSE terendah sebesar 1,187847 °C dan R² tertinggi sebesar -0,029856.
- Seluruh model masih memiliki nilai R² negatif.

Hasil tersebut menunjukkan bahwa belum ada model deep learning yang mengungguli metode persistensi berdasarkan MAE.

## 4. Demonstrasi Reproduksi

Untuk menunjukkan bahwa kode dapat dijalankan kembali, demonstrator dapat menampilkan perintah:

`python run_all.py --help`

Kemudian menunjukkan struktur hasil eksperimen pada:

`sprint/sprint1/hasil/`

Pengujian protokol juga telah dilakukan menggunakan:

`python -m pytest sprint/sprint1/pengujian/test_t28.py -v`

Hasil pengujian: **4 pengujian berhasil (4 passed).**

## 5. Keterbatasan Eksperimen

1. Eksperimen masih menggunakan satu seed, yaitu seed 1.
2. Evaluasi yang tersedia masih menggunakan data validasi.
3. Data uji belum dievaluasi.
4. Data rekaman pagi hari kerja masih perlu ditambah agar variasi perubahan suhu lebih terwakili.
5. Hasil model masih perlu diperkuat melalui tuning hyperparameter dan beberapa seed.

## 6. Rencana Sprint 2

1. Menambah data rekaman, khususnya pada pagi hari kerja.
2. Melakukan tuning hyperparameter.
3. Melakukan minimal dua ablation study pada model TL + AE.
4. Menjalankan eksperimen dengan tiga seed (1, 2, dan 3).
5. Melakukan evaluasi final pada data uji sesuai protokol tim.

## 7. Tautan Video Demo Sprint 1

**Status:** Belum direkam.

**Platform:** Google Drive / YouTube

**Tautan video:** Akan ditambahkan setelah proses perekaman selesai.

**Ketentuan akses:** Video harus dapat dibuka oleh dosen dan anggota tim.

**Isi video:**
- Penjelasan tujuan Sprint 1.
- Pemeriksaan mutu dan sumber data.
- Penjelasan protokol eksperimen.
- Demonstrasi kode dan hasil model.
- Perbandingan hasil evaluasi.
- Kesimpulan dan rencana Sprint 2.

### F. Bukti Implementasi dan Hasil Eksperimen

Kode implementasi masing-masing model tersedia pada:

- `sprint/sprint1/model/123450005/run.py` — Transfer Learning + Autoencoder.
- `sprint/sprint1/model/123450033/run.py` — RNN.
- `sprint/sprint1/model/123450116/run.py` — CNN 1-D.
- `sprint/sprint1/model/123450117/run.py` — Transformer.
- `sprint/sprint1/model/non-dl/run.py` — Persistensi.

Hasil evaluasi setiap model disimpan dalam file `metrics.json` pada folder `sprint/sprint1/hasil/`.

File hasil prediksi dan informasi tambahan eksperimen juga tersedia untuk mendukung pemeriksaan hasil.
