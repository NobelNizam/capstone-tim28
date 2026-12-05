# Purwarupa B-min: prakiraan Δsuhu (jalur terpilih: rata-rata musiman per jam, non-DL)

Masukan: jam WIB titik awal. Keluaran: prakiraan Δsuhu pada +15/+30/+45/+60 menit
(suhu prakiraan = suhu(t) + Δ). Artefak: `musiman_tabel.json` (tabel 24 jam x 4 horizon) dan `inferensi.py`.

Jalankan: `python sprint/sprint1/model/123450033/inferensi.py`

## Alasan pemilihan jalur
Dipilih berdasarkan skill terhadap persistensi (meramal Δ = 0), ukuran, dan latensi, bukan MAE mentah.

| Jalur | MAE semua jam (°C) | Skill semua jam | Skill pagi 06-09 | Skill titik berubah |
|---|---|---|---|---|
| Persistensi | 0,4765 | 0,000 | 0,000 | 0,000 |
| Musiman per jam | 0,4944 | -0,038 | +0,022 | +0,232 |
| RNN/LSTM (3 seed) | 0,5161 ± 0,0033 | -0,083 | - | - |

- RNN tidak dipilih: skill negatif di semua jam, dan DL tidak dipilih hanya karena DL.
- Musiman dipilih: skill positif justru saat suhu berubah (+0,232; MAE 1,54 vs 2,01 °C) dan pagi hari.
- Ukuran dan latensi: 0,66 KB; 0,0001 ms per prakiraan (tabel di memori), 1,46 ms termasuk baca berkas (panggilan pertama), CPU laptop.

## Contoh inferensi (data validasi, bukan data uji)
| Jam WIB | Jenis | Horizon | Prediksi ΔT (°C) | Aktual ΔT (°C) | Galat |
|---|---|---|---|---|---|
| 7,2 | berubah | +15 | -0,50 | -2,90 | 2,40 |
| 7,2 | berubah | +60 | -0,72 | -5,13 | 4,41 |
| 7,0 | berubah | +15 | +0,16 | -0,13 | 0,29 |
| 7,0 | berubah | +60 | -2,34 | -4,14 | 1,80 |
| 7,4 | berubah | +15 | -0,50 | -1,18 | 0,68 |
| 7,4 | berubah | +60 | -0,72 | -1,11 | 0,39 |
| 2,4 | datar | +15 | +0,01 | +0,06 | 0,05 |
| 2,4 | datar | +60 | +0,04 | +0,08 | 0,05 |
| 2,2 | datar | +15 | +0,01 | -0,02 | 0,03 |
| 2,2 | datar | +60 | +0,04 | -0,01 | 0,05 |

Skill model terpilih: -0,038 (semua jam), +0,232 (titik berubah).

## Batas yang jujur
- Skill semua jam negatif (-0,038): persistensi sedikit lebih baik di jam datar.
- Data latih hanya mencakup jam 01-09; jam tanpa data bernilai 0 (sama dengan persistensi). Validasi juga pagi hari, jadi angka bisa terlalu optimis dan belum teruji pada data uji.
- Tabel per jam bulat: jam 7,2 dan 7,4 menghasilkan prediksi sama.
- Model meremehkan besar penurunan AC (mis. +60 menit: -0,72 vs -5,13 °C).
- Resolusi DHT11 sekitar 0,5 °C; galat di bawah itu tidak diklaim sebagai ketelitian.