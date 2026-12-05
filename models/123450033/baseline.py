"""Baseline non-DL Sprint 2: persistensi vs rata-rata musiman per jam (dilatih dari data latih saja).
Hanya mencetak tabel; TIDAK menulis metrics.json, TIDAK menyentuh data uji.

    python models/123450033/baseline.py
"""
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402


def main():
    b = data.bagian()
    c = b["c"]
    _, ytr, _, yva, _, _ = data.muat()          # data uji diabaikan
    jam_tr = np.floor(c["jam"][b["latih"]]).astype(int)
    jam_va = np.floor(c["jam"][b["val"]]).astype(int)

    # N1: rata-rata Δsuhu per jam (dari data latih); jam tanpa data latih -> 0 (= persistensi)
    tabel = np.zeros((24, 4), np.float32)
    ada = np.zeros(24, int)
    for h in range(24):
        m = jam_tr == h
        ada[h] = int(m.sum())
        if m.any():
            tabel[h] = ytr[m].mean(0)
    p_pers = np.zeros_like(yva)
    p_mus = tabel[jam_va]

    semua = np.ones(len(yva), bool)
    pagi = (c["jam"][b["val"]] >= 6) & (c["jam"][b["val"]] < 9)
    berubah = np.abs(yva).max(1) > data.AMBANG_PERISTIWA

    print("titik latih per jam:", ada.tolist())
    print("\n| Varian | Subset | n | MAE (C) | Skill vs persistensi |")
    print("|---|---|---|---|---|")
    mp_all = {}
    for sub, m in (("semua jam", semua), ("pagi 06-09", pagi), ("titik berubah", berubah)):
        mp_all[sub] = float(np.abs(yva[m]).mean())
    for nama, p in (("N0 persistensi", p_pers), ("N1 musiman per jam", p_mus)):
        for sub, m in (("semua jam", semua), ("pagi 06-09", pagi), ("titik berubah", berubah)):
            mae = float(np.abs(p[m] - yva[m]).mean())
            print(f"| {nama} | {sub} | {int(m.sum())} | {mae:.4f} | {1 - mae / mp_all[sub]:.3f} |")
    print("\nRNN 3 seed (dari #21): MAE 0.5161 +- 0.0033, skill sekitar -0.083")


if __name__ == "__main__":
    main()