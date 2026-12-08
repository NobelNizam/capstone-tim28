"""CNN 1-D (123450116) Sprint 2: varian ablation. Default = konfigurasi Sprint 1.

    python sprint/sprint2/model/123450116/run.py --seed 1 --tag p0
    python sprint/sprint2/model/123450116/run.py --seed 1 --tag bobot4 --bobot 4
    python sprint/sprint2/model/123450116/run.py --seed 1 --tag ringan --kernel 3 --kanal 8 16 16
Tanpa --final (data uji tidak dipakai di Sprint 2).
"""
from __future__ import annotations

import argparse
import copy
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "cnn"
HIPER = {"epoch": 25, "lr": 1e-3, "batch": 64, "wd": 1e-3, "dropout": 0.3,
         "kernel": 5, "kanal": (16, 32, 32), "sabar": 5, "bobot": 0.0}


def buat(n_kanal: int, n_keluaran: int):
    import torch.nn as nn

    k = HIPER["kernel"]
    a, b, c = HIPER["kanal"]

    def blok(i, o):
        return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU(),
                             nn.MaxPool1d(2))

    return nn.Sequential(blok(n_kanal, a), blok(a, b), blok(b, c), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                         nn.Dropout(HIPER["dropout"]), nn.Linear(c, n_keluaran))


def latih_dan_prediksi(seed: int):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    Xtr, Xva = np.asarray(Xtr, np.float32), np.asarray(Xva, np.float32)
    ytr, yva = np.asarray(ytr, np.float32), np.asarray(yva, np.float32)
    mu, sd = ytr.mean(0), ytr.std(0) + 1e-6

    # bobot titik yang suhunya berubah > 0,5 °C (ablation P1); bobot 0 = semua titik sama (P0)
    berubah = (np.abs(ytr).max(1) > 0.5).astype(np.float32)
    w = 1.0 + HIPER["bobot"] * berubah
    W = torch.from_numpy(w / w.mean())
    print(f"[{NIM}] titik latih berubah > 0,5 °C: {int(berubah.sum())} dari {len(berubah)}", flush=True)

    model = buat(Xtr.shape[1], ytr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=HIPER["lr"], weight_decay=HIPER["wd"])
    jadwal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HIPER["epoch"])
    X, Y = torch.from_numpy(Xtr), torch.from_numpy((ytr - mu) / sd)
    g = torch.Generator().manual_seed(seed)

    def prediksi(A):
        model.eval()
        with torch.no_grad():
            z = model(torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32))).numpy()
        return z * sd + mu

    terbaik = (float("inf"), 0, None)
    for e in range(1, HIPER["epoch"] + 1):
        model.train()
        urut = torch.randperm(len(X), generator=g)
        total = 0.0
        for i in range(0, len(X), HIPER["batch"]):
            j = urut[i:i + HIPER["batch"]]
            opt.zero_grad()
            loss = (W[j][:, None] * (model(X[j]) - Y[j]) ** 2).mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(j)
        jadwal.step()
        mae = float(np.abs(prediksi(Xva) - yva).mean())
        print(f"[{NIM}] epoch {e:2d} loss {total / len(X):.4f} val_mae {mae:.4f}", flush=True)
        if mae < terbaik[0]:
            terbaik = (mae, e, copy.deepcopy(model.state_dict()))
        elif e - terbaik[1] >= HIPER["sabar"]:
            break
    model.load_state_dict(terbaik[2])
    print(f"[{NIM}] epoch terbaik {terbaik[1]}, val_mae {terbaik[0]:.4f}")
    return prediksi(Xva)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="p0")
    ap.add_argument("--bobot", type=float, default=0.0)
    ap.add_argument("--kernel", type=int, default=5)
    ap.add_argument("--kanal", type=int, nargs=3, default=[16, 32, 32])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    HIPER.update(bobot=a.bobot, kernel=a.kernel, kanal=tuple(a.kanal), dropout=a.dropout, wd=a.wd)
    t0 = time.time()
    pred_val = latih_dan_prediksi(a.seed)
    durasi = time.time() - t0
    out = AKAR / "sprint" / "sprint2" / "hasil" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"pred_val_{a.tag}_s{a.seed}.npy", pred_val)
    m = out / f"metrics_{a.tag}_s{a.seed}.json"
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / f"pred_val_{a.tag}_s{a.seed}.npy"), "--durasi", f"{durasi:.1f}",
                "--perangkat", a.perangkat, "--out", str(m)]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
