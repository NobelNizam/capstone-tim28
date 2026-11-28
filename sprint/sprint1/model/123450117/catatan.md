# Catatan Eksperimen Transformer

**NIM:** 123450117
**Tim:** 28
**Jalur Model:** Transformer (`trf`)
**Tugas:** Prakiraan perubahan suhu ruang meja 15–60 menit ke depan.

## 1. Tujuan

Model Transformer digunakan untuk memprediksi perubahan suhu ruang meja pada empat horizon, yaitu +15, +30, +45, dan +60 menit.

Masukan model berupa enam kanal fitur dengan riwayat 120 menit.

## 2. Arsitektur Model

Model menggunakan arsitektur Transformer Encoder dengan tahapan:

1. **Patch Embedding:** Conv1D dengan kernel dan stride 10 untuk mengubah urutan masukan menjadi representasi token.
2. **Token CLS:** Menambahkan token khusus sebagai representasi keseluruhan urutan.
3. **Positional Embedding:** Memberikan informasi posisi pada setiap token.
4. **Transformer Encoder:** Menggunakan dua lapisan encoder, empat attention head, dan dimensi feed-forward 128.
5. **Layer Normalization dan Linear:** Menghasilkan prediksi empat nilai perubahan suhu.

## 3. Hyperparameter

| Parameter | Nilai |
|---|---:|
| Epoch maksimum | 30 |
| Learning rate | 0.001 |
| Batch size | 64 |
| Weight decay | 0.01 |
| Dimensi model | 64 |
| Jumlah encoder | 2 |
| Attention head | 4 |
| Feed-forward | 128 |
| Dropout | 0.1 |
| Ukuran patch | 10 |
| Maksimum token | 256 |
| Seed | 1 |
| Perangkat | CPU laptop |

## 4. Hasil Eksperimen

Pelatihan dilakukan menggunakan data Sprint 1 dengan seed 1.

| Metrik | Hasil |
|---|---:|
| MAE validasi | 0.580669 °C |
| RMSE validasi | 1.327238 °C |
| R² validasi | -0.285739 |
| Epoch terbaik | 4 |
| Jumlah parameter | 87.748 |
| Latensi inferensi | 1.7 ms |
| Durasi pelatihan | 12.4 detik |
| Jumlah data validasi | 376 |
| Jumlah data uji | 0 |

### MAE setiap horizon

| Horizon | MAE |
|---|---:|
| +15 menit | 0.2976 °C |
| +30 menit | 0.5063 °C |
| +45 menit | 0.7087 °C |
| +60 menit | 0.8100 °C |

MAE persistensi sebesar 0.4765 °C, sedangkan skill Transformer sebesar -0.2186. Nilai skill negatif menunjukkan bahwa Transformer belum mengungguli metode persistensi berdasarkan MAE.

## 5. Konsistensi Data

- Seed: 1.
- Data hash: `83cb911ea1c23c1b80c3bcca11493efb`.
- Jumlah validasi: 376.
- Jumlah data uji: 0.
- Target: perubahan suhu pada empat horizon waktu.

## 6. Kesimpulan

Model Transformer berhasil dilatih dan menghasilkan prediksi validasi. Epoch terbaik diperoleh pada epoch ke-4.

Namun, MAE Transformer masih lebih tinggi daripada metode persistensi. Dengan demikian, arsitektur Transformer pada konfigurasi dan data yang digunakan belum memberikan peningkatan akurasi dibandingkan metode persistensi.

Hasil ini masih merupakan hasil satu seed dan belum mencakup evaluasi data uji.

## 7. File Hasil

Seluruh hasil disimpan pada `sprint/sprint1/hasil/123450117/`:

- `metrics.json`: metrik evaluasi validasi.
- `tambahan.json`: hyperparameter, riwayat pelatihan, dan metrik tambahan.
- `pred_val.npy`: prediksi data validasi.
