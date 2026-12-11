"""Uji lokal RNN dengan data meja asli (tidak menulis metrics.json)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muat_data
import run

run.data.muat = muat_data.muat          # pakai pemuat lokal, berkas tim tidak disentuh
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
pred, _, y, _ = run.latih_dan_prediksi(seed, False, False)
mae = np.abs(pred - y).mean(axis=0)
pers = np.abs(y).mean(axis=0)           # persistensi = meramal perubahan 0
for h, a, b in zip(muat_data.HORIZON, mae, pers):
    print(f"+{h} menit: MAE RNN {a:.3f} | persistensi {b:.3f}")
print(f"rata-rata: MAE RNN {mae.mean():.3f} | persistensi {pers.mean():.3f}")