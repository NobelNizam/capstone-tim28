"""Inferensi prakiraan Δsuhu +15/+30/+45/+60 menit: rata-rata musiman per jam (non-DL).

    python models/123450033/inferensi.py            # contoh dari data validasi + ukuran + latensi
Fungsi: prakiraan(jam_wib) -> 4 angka Δsuhu (°C); suhu prakiraan = suhu(t) + Δ.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[4]
BERKAS = Path(__file__).resolve().parent / "musiman_tabel.json"
HORIZON = (15, 30, 45, 60)


def latih_tabel():
    sys.path.insert(0, str(AKAR))
    from src.protokol import data
    b = data.bagian(); c = b["c"]
    _, ytr, _, _, _, _ = data.muat()
    jam = np.floor(c["jam"][b["latih"]]).astype(int)
    tabel = np.zeros((24, 4))
    for h in range(24):
        m = jam == h
        if m.any():
            tabel[h] = ytr[m].mean(0)
    BERKAS.write_text(json.dumps(tabel.round(5).tolist()), encoding="utf-8")
    return tabel


def prakiraan(jam_wib, tabel=None):
    if tabel is None:
        tabel = np.array(json.loads(BERKAS.read_text(encoding="utf-8")))
    return tabel[int(jam_wib) % 24]


def main():
    tabel = latih_tabel()
    kb = BERKAS.stat().st_size / 1024
    t0 = time.perf_counter()
    for _ in range(1000):
        prakiraan(7.5, tabel)
    ms_hot = (time.perf_counter() - t0)  # detik untuk 1000 panggilan = ms per panggilan
    t0 = time.perf_counter()
    prakiraan(7.5)                        # termasuk baca berkas
    ms_dingin = (time.perf_counter() - t0) * 1000
    print(f"Ukuran {BERKAS.name}: {kb:.2f} KB")
    print(f"Latensi satu prakiraan (CPU): {ms_hot:.4f} ms (tabel di memori), {ms_dingin:.3f} ms (termasuk baca berkas)")

    b = None
    sys.path.insert(0, str(AKAR))
    from src.protokol import data
    b = data.bagian(); c = b["c"]
    _, _, _, yva, _, _ = data.muat()
    jam = c["jam"][b["val"]]
    ubah = np.abs(yva).max(1) > data.AMBANG_PERISTIWA
    rng = np.random.default_rng(0)
    idx = list(rng.choice(np.flatnonzero(ubah & (jam >= 6)), 3, replace=False))
    idx += list(rng.choice(np.flatnonzero(~ubah), 2, replace=False))
    print("\n| Jam WIB | Jenis | Horizon | Prediksi dT (C) | Aktual dT (C) | Galat |")
    print("|---|---|---|---|---|---|")
    for i in idx:
        p = prakiraan(jam[i], tabel)
        for k, h in enumerate(HORIZON):
            if h in (15, 60):
                print(f"| {jam[i]:.1f} | {'berubah' if ubah[i] else 'datar'} | +{h} | {p[k]:+.2f} | {yva[i, k]:+.2f} | {abs(p[k]-yva[i, k]):.2f} |")


if __name__ == "__main__":
    main()