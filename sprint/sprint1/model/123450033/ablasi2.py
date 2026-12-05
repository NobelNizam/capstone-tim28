"""Ablation 2 Sprint 2 (satu seed): P0 semua titik sama vs P1 titik 'berubah' berbobot 3.
Hanya mencetak tabel, TIDAK menulis metrics.json, TIDAK menyentuh data uji.

    python models/123450033/ablasi2.py --seed 1
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablasi as ab
from src.protokol import data

FAKTOR = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    b = data.bagian()
    c = b["c"]
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    jam = c["jam"][b["val"]]

    ubah_tr = np.abs(ytr).max(1) > data.AMBANG_PERISTIWA
    print(f"titik latih: {len(ytr)}, berubah >0,5 C: {int(ubah_tr.sum())}")
    idx = np.concatenate([np.arange(len(ytr))] + [np.flatnonzero(ubah_tr)] * (FAKTOR - 1))

    p0 = ab.latih(Xtr, ytr, Xva, a.seed)
    p1 = ab.latih(Xtr[idx], ytr[idx], Xva, a.seed)

    semua = np.ones(len(yva), bool)
    pagi = (jam >= 6) & (jam < 9)
    berubah = np.abs(yva).max(1) > data.AMBANG_PERISTIWA

    print(f"\nseed {a.seed} | val n={len(yva)}\n")
    print("| Varian | Subset val | n | MAE (C) | MAE persistensi | Skill |")
    print("|---|---|---|---|---|---|")
    for nama, p in (("P0 bobot sama", p0), ("P1 berubah x3", p1)):
        for sub, m in (("semua jam", semua), ("pagi 06-09", pagi), ("titik berubah >0,5", berubah)):
            mae, mp, sk, n = ab.metrik(yva, p, m)
            print(f"| {nama} | {sub} | {n} | {mae:.4f} | {mp:.4f} | {sk:.3f} |")


if __name__ == "__main__":
    main()