# Prakiraan Suhu Ruang Meja 15–60 Menit — Capstone Deep Learning Tim 28

Capstone Deep Learning, Program Studi Sains Data ITERA. Satu kasus dikerjakan empat keluarga model (TL + Autoencoder, RNN, CNN 1-D, Transformer) dan dibandingkan dengan pembanding non-deep-learning (persistensi).

## Pertanyaan yang dijawab

Dari 2 jam terakhir data sensor meja (suhu, cahaya, daya kanal kipas, tegangan rel, jam), apakah model deep learning dapat meramalkan perubahan suhu ruang 15, 30, 45, dan 60 menit ke depan lebih baik daripada anggapan "suhu nanti sama dengan sekarang" (persistensi)?

## Data

Tujuh sesi rekaman (28 berkas: aktuator, daya, lingkungan, rencana) yang terdaftar di `data/MANIFEST.json` beserta SHA-256 tiap berkas. Data tidak ikut repositori. Cara mendapatkan: `<tautan data dari kartu Kasus tim>`; letakkan folder `sesi-*` di `data/`. Pemisahan memakai blok rekaman bersambung menurut waktu: latih 566 titik (3 blok), validasi 376 titik (blok 19-11 00.00), uji 62 titik (sesi tim 19-11 20.21, belum disentuh). `data_hash` tim: `83cb911ea1c23c1b80c3bcca11493efb`.

Target awal adalah daya listrik, tetapi daya kanal kipas datar (0,000 W selama 4 jam di sesi tim), sehingga target dipindah ke perubahan suhu ruang. Alasannya ada di `src/protokol/PROTOKOL.md`.

## Protokol

Masukan `[6, 120]` (6 kanal × 120 menit, relatif terhadap menit t), keluaran 4 nilai (Δsuhu pada +15/+30/+45/+60 menit, °C). Metrik: MAE, RMSE, R², dan skill terhadap persistensi (1 − MAE/MAE persistensi). Hasil dilaporkan sebagai rerata ± simpangan baku tiga seed. Data uji tidak dipakai.

## Hasil (validasi, Sprint 2)

| Jalur | Seed | MAE (°C) | RMSE (°C) | Skill |
|---|---|---|---|---|
| Persistensi (non-DL) | 1,2,3 | 0,4765 | 1,2371 | 0,000 |
| TL + Autoencoder | 1,2,3 | 0,4861 ± 0,0214 | 1,1991 ± 0,0469 | −0,020 |
| RNN | 1,2,3 | 0,5161 ± 0,0033 | 1,2905 ± 0,0079 | −0,083 |
| CNN 1-D | 1,2,3 | 0,5172 ± 0,0196 | 1,2297 ± 0,0076 | −0,085 |
| Transformer | 1 (Sprint 1) | 0,5807 | 1,3272 | −0,219 |

Tidak ada model deep learning yang mengalahkan persistensi. Dugaan penyebab: data latih hanya memuat satu pagi hari kerja saat suhu turun. Galat di bawah 0,5 °C setara resolusi sensor DHT11. Tabel lengkap: `sprint/sprint2/laporan/hasil_komparasi.md`. Hasil Transformer Sprint 2 `<menyusul / diperbarui>`.

## Purwarupa B-min

`<jalur, ukuran KB, latensi ms, contoh inferensi — diisi dari tugas #26>`

## Batas berlaku

Hanya satu ruang, satu pagi berpendingin di data latih, dan tidak ada data uji yang dievaluasi. Kesimpulan tidak berlaku untuk ruang atau musim lain.

## Anggota

| NIM | Nama | Jalur |
|---|---|---|
| 123450005 | Efi Defiyati | TL + Autoencoder, koordinator |
| 123450033 | Tesalonika Hutajulu  | RNN |
| 123450116 | Muhammad Naufal Al Ghani | CNN 1-D |
| 123450117 | Nobel Nizam Fathirizki | Transformer |

Laporan tim: `sprint/sprint1/laporan/tim.md`. Catatan pemakaian AI: `AI_LOG.md`.

## Cara menjalankan ulang

```bash
git clone <url-repo> && cd capstone-tim28
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

Catatan: jalur TL memakai GPU bila terdeteksi. Pada GPU yang tidak didukung PyTorch (mis. MX350), jalankan dengan CPU: `CUDA_VISIBLE_DEVICES="" python run_all.py --seeds 1 2 3`.

# letakkan data sesi di data/ (lihat bagian Data)

python -m pytest -q
python run_all.py --seeds 1 2 3                       # menjalankan jalur Sprint 1
python sprint/sprint2/laporan/bangun_komparasi.py     # tabel Sprint 2 dari hasil yang tersimpan
```

Catatan: `run_all.py`, `python -m src.protokol.mutu`, dan `python -m src.protokol.analisis` menulis ke `sprint/sprint1/`. Kode dan hasil Sprint 2 ada di `sprint/sprint2/model/<nim>/` dan `sprint/sprint2/hasil/<nim>/`.

Lisensi: MIT.
