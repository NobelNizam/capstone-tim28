# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi lima model (+ baseline): val_acc dan val_macro_f1 rerata ± sb dari 3 seed,
jumlah parameter, durasi, test_acc (sekali). Satu analisis kesalahan per model (kelas yang
sering tertukar).

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
Model mana yang layak untuk anggaran komputasi ini, dengan alasan dari bukti dan batas
berlakunya.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.


## Purwarupa B-min (Sprint 2, jalur RNN 123450033)

**Jalur terpilih: rata-rata Δsuhu musiman per jam (non-DL).** Artefak: `models/123450033/inferensi.py` dan `musiman_tabel.json`.

**Alasan pemilihan (skill, ukuran, latensi):**
- Skill terhadap persistensi (Δ = 0), validasi 376 titik: musiman -0,038 (semua jam), +0,022 (pagi 06-09), +0,232 (titik berubah >0,5 °C). RNN 3 seed -0,083, sehingga tidak dipilih karena skill negatif.
- Ukuran: **0,66 KB**.
- Latensi satu prakiraan di CPU laptop: **0,0003 ms** (tabel di memori), **12,96 ms** termasuk baca berkas pada panggilan pertama.

**Batas:** skill semua jam masih negatif. Data latih hanya mencakup jam 01-09 dan validasi juga pagi hari, jadi angka bisa terlalu optimis. Belum diuji pada data uji. Model meremehkan besar penurunan AC. Contoh inferensi ada di `models/123450033/README.md`.