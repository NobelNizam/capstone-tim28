# Hasil Komparasi Model Sprint 1

Seluruh hasil berikut diambil dari file `metrics.json` pada
`sprint/sprint1/hasil/`.

## 1. Hasil Evaluasi Validasi

| Model | Folder | Seed | MAE (°C) | RMSE (°C) | R² |
|---|---|---:|---:|---:|---:|
| Persistensi (non-DL) | non-dl | 1 | 0.476495 | 1.237080 | -0.116993 |
| Transfer Learning + Autoencoder | 123450005 | 1 | 0.498875 | 1.225450 | -0.096091 |
| RNN | 123450033 | 1 | 0.512206 | 1.281801 | -0.199213 |
| CNN 1-D | 123450116 | 1 | 0.569299 | 1.187847 | -0.029856 |
| Transformer | 123450117 | 1 | 0.580669 | 1.327238 | -0.285739 |
| Baseline Ridge | baseline | 1 | 2.994158 | 7.669803 | -41.936185 |

## 2. Konsistensi Data

- Jumlah data validasi setiap model: 376.
- Seed eksperimen: 1.
- Data hash seluruh model: `83cb911ea1c23c1b80c3bcca11493efb`.
- Jumlah data uji: 0 pada seluruh hasil yang tersedia.
- Perangkat eksperimen: CPU laptop.

Kesamaan data hash dan jumlah data validasi menunjukkan bahwa model
menggunakan versi data dan bagian validasi yang sama.

## 3. Analisis Hasil

Berdasarkan MAE, metode persistensi memperoleh nilai terendah sebesar
0.476495 °C. Di antara model deep learning, Transfer Learning +
Autoencoder memperoleh MAE terendah sebesar 0.498875 °C.

CNN memperoleh RMSE terendah sebesar 1.187847 °C dan R² tertinggi
sebesar -0.029856. Namun, seluruh model masih memiliki R² negatif.

Hasil tersebut menunjukkan bahwa belum ada model yang secara konsisten
mengungguli metode persistensi pada seluruh metrik. Transformer
memperoleh MAE 0.580669 °C, sehingga belum mengungguli metode
persistensi maupun model deep learning lainnya pada MAE.

## 4. Batasan

- Hasil yang tersedia baru menggunakan satu seed, yaitu seed 1.
- Evaluasi data uji belum dilakukan (`n_test = 0`).
- Hasil ini merupakan evaluasi validasi dan belum dapat dianggap sebagai
  hasil akhir pada data uji.
- Perbandingan ini perlu diperkuat dengan eksperimen beberapa seed dan
  evaluasi final sesuai protokol tim.
