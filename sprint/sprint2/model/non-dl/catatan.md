# Catatan Eksperimen Non-DL — Sprint 2

## 1. Tujuan
Menguji pembanding non-deep learning untuk peramalan perubahan suhu ruangan pada horizon +15, +30, +45, dan +60 menit.

## 2. Kandidat Model
Tiga kandidat yang dibandingkan menggunakan data validasi yang sama:

- **Persistensi:** memprediksi perubahan suhu sebesar 0°C.
- **Musiman:** menggunakan rata-rata suhu data latih berdasarkan jam WIB.
- **Persistensi + musiman:** menambahkan koreksi berdasarkan perbedaan rata-rata suhu musiman.

## 3. Hasil Perbandingan Kandidat
Hasil pengujian seed 1:

| Kandidat | MAE validasi | Skill |
|---|---:|---:|
| Persistensi | 0.4765 | 0.0000 |
| Musiman | 1.2831 | -1.6929 |
| Persistensi + musiman | 0.6743 | -0.4152 |

Persistensi memperoleh MAE terendah sehingga dipilih sebagai konfigurasi Non-DL terbaik.

## 4. Ablation Koreksi Musiman
Pengujian dilakukan pada seed 1 dengan membandingkan persistensi tanpa koreksi musiman dan persistensi dengan koreksi musiman.

| Metrik | Tanpa koreksi | Dengan koreksi |
|---|---:|---:|
| MAE seluruh validasi | 0.4765 | 0.6743 |
| MAE titik perubahan | 2.0062 | 1.9579 |

Jumlah titik perubahan suhu lebih dari 0.5°C adalah 80.

Penambahan koreksi musiman meningkatkan MAE seluruh validasi sebesar 0.1978°C. Namun, pada titik perubahan suhu, MAE menurun sebesar 0.0483°C.

Hasil ini menunjukkan bahwa koreksi musiman belum memberikan peningkatan secara keseluruhan. Persistensi tetap menjadi pilihan terbaik.

## 5. Hasil Tiga Seed
Konfigurasi persistensi terbaik diuji menggunakan seed 1, 2, dan 3.

| Metrik | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| MAE | 0.476495 | 0.476495 | 0.476495 |
| RMSE | 1.237080 | 1.237080 | 1.237080 |
| R² | -0.116993 | -0.116993 | -0.116993 |

Rata-rata ± standar deviasi:

- MAE: 0.476495 ± 0.000000
- RMSE: 1.237080 ± 0.000000
- R²: -0.116993 ± 0.000000

Model Non-DL bersifat deterministik sehingga perubahan seed tidak mengubah hasil prediksi. Oleh karena itu, standar deviasi nol bukan menunjukkan variasi performa dari proses pelatihan acak.

## 6. Informasi Data dan Hasil
- Jumlah data validasi: 376.
- Data hash: `83cb911ea1c23c1b80c3bcca11493efb`.
- Data Sprint 1 digunakan kembali tanpa pengumpulan data baru.
- Tidak menggunakan data test dalam eksperimen Sprint 2.
- Hasil setiap seed disimpan secara terpisah di `sprint/sprint2/hasil/non-dl/seed-1/`, `seed-2/`, dan `seed-3/`.

## 7. Kesimpulan
Persistensi dipilih sebagai pembanding Non-DL karena menghasilkan MAE validasi terendah dibandingkan dua kandidat lainnya. Hasil ini menjadi acuan untuk membandingkan performa model deep learning pada Sprint 2.
