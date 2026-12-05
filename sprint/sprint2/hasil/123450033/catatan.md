# Catatan model 123450033 (RNN / LSTM)

## Alasan optimizer
Adam (lr 1e-3). Adam menyesuaikan langkah belajar tiap bobot, biasanya stabil untuk LSTM. Rugi L1 (= MAE) dipakai agar sama dengan metrik utama kasus.

## Regularisasi
Dropout 0,2 pada keluaran LSTM sebelum lapisan linear. Normalisasi per kanal dihitung dari data latih saja.

## Pencarian hyperparameter (tabel)
Sprint 2 berfokus pada ablation, jadi hyperparameter tidak dicari ulang.

| Hyperparameter | Nilai |
|---|---|
| Ukuran tersembunyi | 32 |
| Dropout | 0,2 |
| Laju belajar | 1e-3 |
| Epoch | 10 |
| Ukuran batch | 64 |

## Ablation (>= 2)
Satu seed (seed 1), validasi 376 titik (blok 19-11 00.00). MAE persistensi = meramal perubahan 0 = 0,4765 °C. Skill = 1 - MAE/MAE persistensi. Skrip: `ablasi.py` dan `ablasi2.py`.

### A1: Target absolut vs Δsuhu
| Varian | Deskripsi | MAE (°C) | Skill |
|---|---|---|---|
| T0 | Suhu absolut (pendekatan: suhu absolut menit t ditambahkan sebagai kanal ke-7, target suhu absolut) | 0,6914 | -0,451 |
| T1 | Δsuhu relatif menit t (protokol terkoreksi, = run.py) | 0,5122 | -0,075 |

Kesimpulan: Δsuhu jauh lebih baik daripada suhu absolut (0,512 vs 0,691 °C), sesuai alasan protokol memindahkan target; tetapi T1 pun belum mengalahkan persistensi.

### A2: Semua titik sama vs titik "berubah" berbobot 3
Titik berubah = |Δsuhu| > 0,5 °C pada salah satu horizon (162 dari 566 titik latih).

| Varian | Deskripsi | MAE semua jam | Skill | MAE pagi 06-09 (n=135) | MAE titik berubah (n=80) |
|---|---|---|---|---|---|
| P0 | Bobot sama | 0,5122 | -0,075 | 1,3089 | 2,0922 |
| P1 | Titik berubah diperbanyak 3x | 0,5680 | -0,192 | 1,4518 | 2,1263 |

Kesimpulan: memberi bobot lebih pada titik berubah tidak membantu dan malah memperburuk (dugaan, belum diuji: titik berubah hanya 162 dan saling berdekatan, sehingga bobot 3 lebih menggandakan noise daripada sinyal).

Batas data: error semua varian naik tajam pada pagi hari (penurunan suhu 3-5 °C karena AC) dan model tidak mengalahkan persistensi di sana. Data Sprint 1 tidak cukup untuk membuktikan model belajar turunnya AC. Resolusi DHT11 sekitar 0,5 °C, sehingga galat di bawah itu tidak diklaim sebagai ketelitian.

## Hasil 3 seed konfigurasi akhir
Konfigurasi akhir = T1 + P0 (run.py apa adanya). Tanpa `--final`.

| Seed | val_mae | val_rmse | val_r2 |
|---|---|---|---|
| 1 | 0,5122 | 1,2818 | -0,1992 |
| 2 | 0,5183 | 1,2971 | -0,2280 |
| 3 | 0,5177 | 1,2927 | -0,2197 |
| Rerata ± SD | 0,5161 ± 0,0033 | 1,2905 ± 0,0079 | -0,216 ± 0,015 |

SD memakai pembagi n-1. Skill rata-rata vs persistensi sekitar -0,083. `data_hash` sama di ketiga seed: 83cb911ea1c23c1b80c3bcca11493efb.