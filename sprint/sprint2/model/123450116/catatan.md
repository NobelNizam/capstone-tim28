# Catatan Sprint 2 jalur CNN 1-D (NIM 123450116)

## Ablation (validasi, seed 1; persistensi MAE 0,4765)

| Varian | Perubahan | MAE | RMSE | R2 | skill |
|---|---|---|---|---|---|
| P0 | Konfigurasi Sprint 1 (kernel 5, kanal 16/32/32) | 0,5693 | 1,1878 | -0,030 | -0,195 |
| P1 | P0 + bobot loss 4x pada titik yang suhunya berubah > 0,5 C (162 dari 566 titik latih) | 0,5730 | 1,1874 | -0,029 | -0,203 |
| Ringan | kernel 3, kanal 8/16/16 | 0,5391 | 1,2217 | -0,089 | -0,131 |

Kesimpulan ablation 2 (fokus titik berubah): pembobotan titik berubah tidak memperbaiki hasil (selisih MAE 0,004 C, di bawah resolusi sensor DHT11), sehingga model tidak menjadi lebih baik dalam meramalkan turunnya suhu.
Kesimpulan varian ringan: model lebih kecil menurunkan MAE sekitar 0,03 C, tetapi RMSE dan R2 sedikit memburuk; semua varian tetap memilih epoch awal (1-2), tanda overfitting belum teratasi.

## Konfigurasi akhir (ringan), seed 1, 2, 3

| Seed | MAE | RMSE | R2 |
|---|---|---|---|
| 1 | 0,5391 | 1,2217 | -0,089 |
| 2 | 0,5013 | 1,2304 | -0,105 |
| 3 | 0,5110 | 1,2369 | -0,117 |
| Rerata +- sd | 0,5172 +- 0,0196 | 1,2297 +- 0,0076 | -0,104 +- 0,0137 |

data_hash: 83cb911ea1c23c1b80c3bcca11493efb (sama pada ketiga seed). Skill rerata vs persistensi: -0,085.

## Batas dan catatan jujur
- CNN belum mengalahkan persistensi pada MAE.
- Ablation hanya satu seed; selisih kecil antarvarian tidak dapat disimpulkan sebagai perbaikan.
- Pemilihan varian memakai data validasi yang sama dengan yang dilaporkan, sehingga hasil sedikit optimistis.
- Galat di bawah 0,5 C setara resolusi sensor DHT11; tidak diklaim lebih teliti dari itu.
- Data uji tidak dipakai (tanpa --final). Data Sprint 1 dipakai apa adanya.
- Hasil tiap run: sprint/sprint2/hasil/123450116/ (metrics_<tag>_s<seed>.json).
