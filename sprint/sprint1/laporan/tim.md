# Laporan Tim 28 — Sprint 1

## 1. Ringkasan

Sprint 1 membandingkan lima pendekatan pemodelan dan satu baseline untuk memprediksi perubahan suhu ruang meja pada empat horizon waktu, yaitu +15, +30, +45, dan +60 menit. Model menggunakan riwayat enam kanal fitur selama 120 menit.

Model yang dibandingkan adalah Transfer Learning + Autoencoder, RNN, CNN 1-D, Transformer, metode persistensi, dan baseline Ridge.

Berdasarkan hasil validasi seed 1, metode persistensi memperoleh MAE terendah sebesar 0.476495 °C. Di antara model deep learning, Transfer Learning + Autoencoder memperoleh MAE terendah sebesar 0.498875 °C.

## 2. Protokol Eksperimen

- Tugas: regresi perubahan suhu ruang meja.
- Panjang riwayat masukan: 120 menit.
- Kanal masukan: 6 fitur.
- Horizon prediksi: +15, +30, +45, dan +60 menit.
- Jumlah data validasi: 376.
- Seed yang tersedia: 1.
- Perangkat: CPU laptop.
- Metrik evaluasi: MAE, RMSE, dan R².
- Data hash seluruh model: `83cb911ea1c23c1b80c3bcca11493efb`.
- Evaluasi data uji belum dilakukan karena `n_test = 0`.

Kesamaan data hash dan jumlah data validasi menunjukkan bahwa seluruh model menggunakan versi data dan bagian validasi yang sama.

## 3. Hasil Eksperimen

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Persistensi | 0.476495 | 1.237080 | -0.116993 |
| Transfer Learning + Autoencoder | 0.498875 | 1.225450 | -0.096091 |
| RNN | 0.512206 | 1.281801 | -0.199213 |
| CNN 1-D | 0.569299 | 1.187847 | -0.029856 |
| Transformer | 0.580669 | 1.327238 | -0.285739 |
| Baseline Ridge | 2.994158 | 7.669803 | -41.936185 |

Rincian hasil tersedia pada `sprint/sprint1/laporan/hasil_komparasi.md`.

## 4. Analisis

Metode persistensi menghasilkan MAE terendah, sehingga menjadi pembanding kuat bagi model pembelajaran mesin. Transfer Learning + Autoencoder memperoleh MAE terbaik di antara model deep learning.

CNN menghasilkan RMSE terendah dan R² tertinggi. Hal ini menunjukkan bahwa penilaian model dapat berbeda bergantung pada metrik yang digunakan.

Transformer memperoleh MAE 0.580669 °C dan belum mengungguli metode persistensi. Hasil ini menunjukkan bahwa arsitektur yang lebih kompleks tidak selalu menghasilkan prediksi yang lebih baik pada data yang terbatas.

Seluruh model memperoleh R² negatif. Oleh karena itu, kemampuan model dalam menjelaskan variasi target masih perlu ditingkatkan.

## 5. Rekomendasi

Untuk sementara, metode persistensi menjadi acuan terbaik berdasarkan MAE. Transfer Learning + Autoencoder menjadi kandidat model deep learning dengan MAE terbaik.

Belum dapat ditetapkan model final karena hasil yang tersedia baru berasal dari satu seed dan belum melalui evaluasi data uji. Eksperimen lanjutan perlu menggunakan beberapa seed, penambahan data, dan evaluasi final sesuai protokol tim.

## 6. Pembagian Kerja

| Anggota | NIM | Jalur | Tugas |
|---|---|---|---|
| Efi Defiyati | 123450005 | Transfer Learning + Autoencoder | Implementasi model dan evaluasi |
| Anggota tim | 123450033 | RNN | Implementasi model dan evaluasi |
| Anggota tim | 123450116 | CNN 1-D | Implementasi model dan evaluasi |
| Anggota tim | 123450117 | Transformer | Implementasi model dan evaluasi |

## 7. Keterbatasan

1. Eksperimen yang tersedia baru menggunakan seed 1.
2. Data uji belum tersedia untuk evaluasi final.
3. Jumlah data dan variasi kondisi pengukuran masih perlu ditingkatkan.
4. Analisis kesalahan per horizon perlu dilengkapi untuk seluruh model.
