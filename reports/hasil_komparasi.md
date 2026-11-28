# Hasil komparasi (dibangkitkan run_all.py)

| Folder | Model | seed | val_mae | val_rmse | MAE rata-rata 4 horizon (°C) | parameter | latensi (ms) | durasi (s) |
|---|---|---|---|---|---|---|---|---|
| baseline | baseline | 1 | 2.9942 | 7.6698 | — | — | — | 0 |
| 123450005 | tl | 1 | 0.4979 | 1.2322 | 0.4979 | 600004 | 80.01 | 108 |
| 123450033 | rnn | 1 | 0.5122 | 1.2818 | — | — | — | 4 |
| 123450116 | cnn | 1 | 0.5693 | 1.1878 | — | — | — | 3 |
| 123450117 | trf | 1 | 0.5807 | 1.3272 | 0.5807 | 87748 | 0.52 | 6 |
| non-dl | non-dl-persistensi | 1 | 0.4765 | 1.2371 | 0.4765 | — | — | 0 |

Catatan: tanda "—" berarti jalur tidak menulis tambahan.json (parameter, latensi, MAE 4 horizon tidak dilaporkan). Baris non-dl adalah persistensi (perubahan 0). Seed 1.
