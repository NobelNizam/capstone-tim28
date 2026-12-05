"""Ablation Sprint 2 (satu seed). Hanya mencetak tabel, TIDAK menulis metrics.json, TIDAK menyentuh data uji.

    python models/123450033/ablasi.py --seed 1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run                      # memakai urut() dan buat_model() milik run.py
from src.protokol import data   # run.py sudah menambahkan akar repo ke sys.path


def latih(Xtr, ytr, Xva, seed):
    """Latih LSTM dengan pengaturan run.py, kembalikan prediksi validasi (satuan asli)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, Xva = run.urut(Xtr), run.urut(Xva)
    ytr = np.asarray(ytr, np.float32)
    rx, sx = Xtr.mean(axis=(0, 1)), Xtr.std(axis=(0, 1)) + 1e-8
    ry, sy = ytr.mean(0), ytr.std(0) + 1e-8

    def t(A):
        return torch.tensor((np.asarray(A, np.float32) - rx) / sx)

    X, y = t(Xtr), torch.tensor((ytr - ry) / sy)
    model = run.buat_model(X.shape[2], ytr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=run.LAJU_BELAJAR)
    rugi = torch.nn.L1Loss()
    for _ in range(run.EPOCH):
        model.train()
        urutan = torch.randperm(len(X))
        for i in range(0, len(X), run.UKURAN_BATCH):
            idx = urutan[i:i + run.UKURAN_BATCH]
            opt.zero_grad()
            rugi(model(X[idx]), y[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return model(t(Xva)).numpy() * sy + ry


def tambah_level(X, pers):
    """T0: tambahkan suhu absolut menit t sebagai kanal ketujuh (konstan sepanjang 120 menit)."""
    lv = np.repeat(pers[:, None, None], X.shape[2], axis=2).astype(np.float32)
    return np.concatenate([X, lv], axis=1)


def metrik(y, p, mask):
    y, p = y[mask], p[mask]
    mae = float(np.abs(p - y).mean())
    mp = float(np.abs(y).mean())          # persistensi = meramal perubahan 0
    return mae, mp, 1 - mae / mp, int(mask.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    b = data.bagian()
    c = b["c"]
    Xtr, ytr, Xva, yva, _, _ = data.muat()          # data uji diabaikan
    pers_tr, pers_va = c["persist"][b["latih"]], c["persist"][b["val"]]
    jam = c["jam"][b["val"]]

    # T1: target Δsuhu (sama dengan run.py)
    p1 = latih(Xtr, ytr, Xva, a.seed)
    # T0: target suhu absolut + level absolut sebagai masukan; galat dihitung pada Δ = prediksi - suhu(t)
    p0_abs = latih(tambah_level(Xtr, pers_tr), ytr + pers_tr[:, None], tambah_level(Xva, pers_va), a.seed)
    p0 = p0_abs - pers_va[:, None]

    semua = np.ones(len(yva), bool)
    pagi = (jam >= 6) & (jam < 9)
    berubah = np.abs(yva).max(1) > data.AMBANG_PERISTIWA

    print(f"\nseed {a.seed} | val n={len(yva)}\n")
    print("| Varian | Subset val | n | MAE (C) | MAE persistensi | Skill |")
    print("|---|---|---|---|---|---|")
    for nama, p in (("T0 absolut", p0), ("T1 delta", p1)):
        for sub, m in (("P0 semua jam", semua), ("P1 pagi 06-09", pagi), ("titik berubah >0,5", berubah)):
            mae, mp, sk, n = metrik(yva, p, m)
            print(f"| {nama} | {sub} | {n} | {mae:.4f} | {mp:.4f} | {sk:.3f} |")


if __name__ == "__main__":
    main()