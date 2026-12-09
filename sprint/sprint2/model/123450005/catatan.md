# Catatan Eksperimen Transfer Learning + Autoencoder

**Nama:** Efi Defiyati
**NIM:** 123450005
**Tim:** 28
**Judul:** Prakiraan Suhu Ruang Meja 15–60 Menit ke Depan
**Jalur Model:** Transfer Learning (`tl`) + Autoencoder penyandi fitur

## 1. Tujuan dan Protokol

Model meramalkan perubahan suhu ruang meja pada empat horizon (`+15`, `+30`, `+45`, dan `+60` menit) berdasarkan riwayat 120 menit terakhir. Masukan terdiri atas enam kanal protokol tim: `suhu_rel`, `cahaya_log_rel`, `daya_rel`, `tegangan_rel`, `jam_sin`, dan `jam_cos`.

Target yang diprediksi adalah perubahan suhu (Δ suhu), bukan suhu absolut. Eksperimen Sprint 2 menggunakan data primer dan pembagian data yang sama dengan Sprint 1. Tidak dilakukan penambahan data.

- Data latih: 566 sampel.
- Data validasi: 376 sampel.
- Data uji: tidak digunakan dalam evaluasi Sprint 2 ini.
- `data_hash`: `83cb911ea1c23c1b80c3bcca11493efb`.
- Perangkat: CPU laptop.

## 2. Arsitektur Model Utama

1. **Representasi GASF:** Enam kanal masukan dipecah menjadi dua kelompok berisi tiga kanal. Masing-masing kelompok diubah menjadi citra Gramian Angular Summation Field (GASF) berukuran 224 × 224.
2. **ResNet-18 pralatih:** Menggunakan bobot ImageNet dan seluruh parameter backbone dibekukan. Setiap kelompok citra menghasilkan 512 fitur, sehingga diperoleh 1024 fitur gabungan.
3. **Autoencoder:** Fitur 1024 dimensi diproses melalui encoder `1024 → 256 → 128` dan decoder `128 → 256 → 1024`. Autoencoder dilatih untuk merekonstruksi fitur menggunakan MSE.
4. **Kepala regresi:** Representasi laten 128 dimensi diteruskan ke lapisan `128 → 64 → 4` dengan ReLU dan Dropout 0,2. Encoder AE dan kepala regresi dilatih untuk memprediksi empat horizon.

## 3. Hyperparameter Model Utama

| Parameter | Nilai |
|---|---:|
| Backbone | ResNet-18 pralatih ImageNet |
| Dimensi fitur gabungan | 1024 |
| Dimensi laten AE | 128 |
| Batch size AE / regresi | 64 / 32 |
| Epoch AE / regresi | 20 / 25 |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Dropout | 0,2 |
| Loss AE / regresi | MSE / L1Loss |
| Optimizer | AdamW |

## 4. Hasil Sprint 1

### Uji kerangka data simulasi

Pada pengujian kerangka menggunakan `--simulasi --seed 1`, diperoleh `val_mae_rata` sebesar 0,3572 °C, dibandingkan persistensi sebesar 0,3707 °C.

### Uji data primer

`data_hash`: `83cb911ea1c23c1b80c3bcca11493efb`.

| Model | MAE (°C) | RMSE (°C) | Skill vs persistensi |
|---|---:|---:|---:|
| Persistensi / Non-DL | 0,4765 | 1,2371 | 0,000 |
| TL + AE | 0,4989 | 1,2255 | -0,047 |
| Baseline starter (ridge) | 2,9942 | 7,6699 | -5,28 |

Pada Sprint 1, TL + AE memiliki MAE lebih tinggi daripada persistensi, sehingga belum mengungguli baseline Non-DL berdasarkan MAE.

## 5. Eksperimen Sprint 2

Sprint 2 berfokus pada evaluasi komponen Autoencoder melalui dua ablation:

1. **Tanpa AE:** fitur ResNet-18 berdimensi 1024 langsung diteruskan ke kepala regresi. Pelatihan Autoencoder dilewati.
2. **AE latent 64:** dimensi laten Autoencoder diubah dari 128 menjadi 64.

Konfigurasi utama AE latent 128 juga dijalankan dengan tiga seed (1, 2, dan 3). Kedua konfigurasi utama dan tanpa AE diuji menggunakan tiga seed. Ablation latent 64 diuji menggunakan satu seed sebagai pembanding komponen.

### 5.1 Hasil konfigurasi utama: AE latent 128

| Seed | MAE | RMSE | R² |
|---|---:|---:|---:|
| 1 | 0,498875 | 1,225450 | -0,096091 |
| 2 | 0,461407 | 1,144989 | 0,043120 |
| 3 | 0,498162 | 1,226881 | -0,098651 |
| **Mean ± SD** | **0,486148 ± 0,021429** | **1,199107 ± 0,046873** | **-0,050541 ± 0,081123** |

### 5.2 Ablation 1: Tanpa AE

Pada konfigurasi ini, fitur hasil ResNet-18 berdimensi 1024 langsung digunakan oleh kepala regresi tanpa melewati Autoencoder.

| Seed | MAE | RMSE | R² |
|---|---:|---:|---:|
| 1 | 0,458439 | 1,059594 | 0,180528 |
| 2 | 0,455461 | 1,076399 | 0,154329 |
| 3 | 0,476512 | 1,105178 | 0,108504 |
| **Mean ± SD** | **0,463471 ± 0,011392** | **1,080390 ± 0,023053** | **0,147787 ± 0,036455** |

### 5.3 Ablation 2: AE latent 64

| Seed | MAE | RMSE | R² |
|---|---:|---:|---:|
| 1 | 0,461115 | 1,111937 | 0,097565 |

Ablation ini digunakan untuk melihat perbedaan hasil ketika ukuran representasi laten AE diperkecil dari 128 menjadi 64. Pengujian tiga seed belum dilakukan untuk konfigurasi ini.

### 5.4 Perbandingan konfigurasi

| Konfigurasi | Jumlah seed | MAE rata-rata | RMSE rata-rata |
|---|---:|---:|---:|
| Utama (AE 128) | 3 | 0,486148 | 1,199107 |
| Tanpa AE | 3 | **0,463471** | **1,080390** |
| AE latent 64 | 1 | 0,461115 | 1,111937 |
| Non-DL persistensi | 3 | 0,476495 | 1,237080 |

Catatan: hasil AE latent 64 merupakan hasil satu seed, sehingga tidak dapat dibandingkan langsung dengan kestabilan rata-rata tiga seed konfigurasi lainnya.

## 6. Analisis dan Temuan

1. Konfigurasi tanpa AE memperoleh MAE dan RMSE rata-rata terendah di antara konfigurasi yang dievaluasi menggunakan tiga seed.
2. Dibandingkan model utama AE latent 128, konfigurasi tanpa AE menghasilkan MAE sekitar 4,66% lebih rendah dan RMSE sekitar 9,90% lebih rendah.
3. Hasil tersebut menunjukkan bahwa kompresi fitur melalui Autoencoder belum memberikan peningkatan kinerja pada eksperimen ini.
4. Konfigurasi tanpa AE memperoleh MAE rata-rata lebih rendah daripada Non-DL persistensi. Namun, hasil ini masih terbatas pada satu pembagian data validasi dan belum membuktikan bahwa model DL selalu lebih baik.
5. Ablation tanpa AE bukan sekadar penghapusan decoder. Konfigurasi tersebut menggunakan fitur langsung 1024 dimensi, sedangkan model utama menggunakan representasi laten 128 dimensi. Dengan demikian, perbandingan mencakup perubahan penggunaan bottleneck representasi dan dimensi masukan kepala regresi.
6. Hasil tiga seed memperlihatkan adanya variasi performa. Oleh karena itu, rata-rata dan standar deviasi digunakan untuk menggambarkan kinerja serta variasi antar-seed.
7. Pada konfigurasi tanpa AE, MAE cenderung meningkat pada horizon +45 dan +60 menit dibandingkan +15 dan +30 menit. Hal ini menunjukkan bahwa prediksi perubahan suhu menjadi lebih sulit pada horizon yang lebih jauh dalam data validasi yang digunakan.

### MAE konfigurasi tanpa AE berdasarkan horizon

| Horizon | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| +15 menit | 0,2459 | 0,2389 | 0,2436 |
| +30 menit | 0,4219 | 0,3856 | 0,4462 |
| +45 menit | 0,5283 | 0,5596 | 0,5883 |
| +60 menit | 0,6377 | 0,6378 | 0,6279 |

## 7. Keterbatasan

- Jumlah data latih dan validasi masih terbatas, yaitu 566 dan 376 sampel.
- Data yang digunakan tetap sama dengan Sprint 1 dan tidak mencakup penambahan sesi pagi hari kerja.
- Ablation AE latent 64 baru dijalankan menggunakan satu seed.
- Hasil yang dilaporkan merupakan evaluasi validasi, bukan evaluasi data uji.
- Hasil eksperimen belum membuktikan bahwa model dapat menggeneralisasi dengan baik pada sesi atau kondisi ruangan yang berbeda.

## 8. Kesimpulan Sementara

Berdasarkan eksperimen Sprint 2, konfigurasi tanpa Autoencoder memperoleh hasil terbaik di antara konfigurasi yang dievaluasi menggunakan tiga seed. Konfigurasi ini menghasilkan MAE rata-rata sebesar 0,463471 °C dan RMSE rata-rata sebesar 1,080390 °C. Hasil tersebut lebih baik dibandingkan model utama dengan AE latent 128 maupun baseline persistensi pada data validasi yang digunakan.

Temuan ini menunjukkan bahwa penggunaan representasi laten melalui Autoencoder belum memberikan peningkatan kinerja pada eksperimen ini. Oleh karena itu, konfigurasi tanpa AE dipilih sebagai kandidat konfigurasi akhir jalur Transfer Learning. Namun, hasil ini masih terbatas pada satu pembagian data dan belum membuktikan kemampuan generalisasi model pada sesi atau kondisi ruangan yang berbeda.
