# Hasil komparasi Sprint 2 (validasi, rerata ± sb antar-seed)

| Folder | Model | Seed | MAE (°C) | RMSE (°C) | R² | Skill vs persistensi | Sumber |
|---|---|---|---|---|---|---|---|
| 123450005 | tl | 1,2,3 | 0.4861 ± 0.0214 | 1.1991 ± 0.0469 | -0.0505 ± 0.0811 | -0.020 | sprint/sprint2/hasil/123450005 |
| 123450033 | rnn | 1,2,3 | 0.5161 ± 0.0033 | 1.2905 ± 0.0079 | -0.2157 ± 0.0148 | -0.083 | sprint/sprint2/hasil/123450033 |
| 123450116 | cnn | 1,2,3 | 0.5172 ± 0.0196 | 1.2297 ± 0.0076 | -0.1037 ± 0.0137 | -0.085 | sprint/sprint2/hasil/123450116 |
| non-dl | non-dl-persistensi | 1,2,3 | 0.4765 ± 0.0000 | 1.2371 ± 0.0000 | -0.1170 ± 0.0000 | +0.000 | sprint/sprint2/hasil/non-dl |
| 123450117 (Sprint 1) | trf | 1 | 0.5807 | 1.3272 | -0.2857 | -0.219 | sprint/sprint1/hasil/123450117 |
| baseline (Sprint 1) | baseline | 1 | 2.9942 | 7.6698 | -41.9362 | -5.284 | sprint/sprint1/hasil/baseline |

data_hash: 83cb911ea1c23c1b80c3bcca11493efb
Skill = 1 − MAE/MAE persistensi (non-dl). Data uji tidak dipakai.
Catatan: jalur 123450117 (Transformer) memakai hasil Sprint 1 (1 seed); hasil Sprint 2 belum tersedia.
