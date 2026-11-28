# Sprint Goal Sprint 1 — Tim 28

Data sesi tim dan program harian berhasil dimasukkan ke repositori sebagai deret per menit. Pemisahan data dilakukan berdasarkan blok waktu untuk mencegah kebocoran data. Target eksperimen ditetapkan menjadi prakiraan perubahan suhu ruang meja pada 15, 30, 45, dan 60 menit ke depan. Seluruh jalur model telah dijalankan pada data primer menggunakan seed 1.

## Checklist Definition of Done Sprint 1

- [x] Rencana eksperimen dan pembagian peran tim tersedia.
- [x] Peran operasional slot meja dan panduan gladi simulasi tersedia.
- [x] Manifes data, protokol pemuatan deret, dan pemisahan blok tersedia.
- [x] Tujuh sesi data telah diperiksa mutu dan digunakan sesuai protokol.
- [x] Baseline Ridge dan pembanding non-DL (persistensi) berhasil dijalankan.
- [x] Jalur Transfer Learning + Autoencoder (123450005) berhasil dilatih pada data primer.
- [x] Jalur RNN (123450033) berhasil dilatih pada data primer.
- [x] Jalur CNN 1-D (123450116) berhasil dilatih pada data primer.
- [x] Jalur Transformer (123450117) berhasil dilatih pada data primer.
- [x] Hasil validasi seluruh model tersedia pada folder `sprint/sprint1/hasil/`.
- [x] Hasil komparasi model tersedia pada `sprint/sprint1/laporan/hasil_komparasi.md`.
- [x] Pengujian protokol berhasil: 4 pengujian lulus.
- [x] Sintaks 24 file Python berhasil diperiksa.
- [x] Rencana eksperimen berhasil divalidasi sebagai YAML.
- [x] Naskah demo dan log Sprint 1 koordinator tersedia.
- [ ] Log Sprint 1 seluruh anggota dilengkapi pada Papan Tim Workbench.
- [ ] Pull Request cabang `123450005/kerja` diajukan dan digabung ke `main`.

## Catatan Evaluasi

- Seluruh eksperimen menggunakan seed 1.
- Jumlah data validasi setiap model adalah 376.
- Evaluasi data uji belum dilakukan.
- Persistensi memperoleh MAE terendah sebesar 0,4765 °C.
- CNN 1-D memperoleh RMSE terendah sebesar 1,1878 °C.
- TL + AE memperoleh MAE terendah di antara model deep learning, yaitu 0,4989 °C.
- Evaluasi beberapa seed dan pengujian final menjadi pekerjaan lanjutan.
