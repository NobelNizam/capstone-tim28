"""run.py jalur Transformer (implementasi Task #15). Kerangka ini sudah terisi penuh.

    python sprint/sprint1/model/TEMPLATE/run.py --seed 1 [--final]

Self-contained: arsitektur Transformer ada di berkas ini (tidak mengimpor model.py lain). Memakai protokol
tim yang dibekukan (`src.protokol.data.muat`) dan alat bantu latih bersama (`src.tim.latih`) agar adil
dibanding jalur lain: optimizer, jadwal, pemilihan epoch terbaik (MAE validasi), penulisan hasil sama.

Tugas: regresi perubahan suhu ruang 4 horizon (+15/+30/+45/+60 menit) dari 2 jam terakhir. Masukan X
[N, 6, 120] (6 kanal: suhu, log-cahaya, daya, tegangan rel, sin/cos jam), target y [N, 4] = Δsuhu (°C).
Keluaran model [N, 4]; didekode `KodekRegresiVektor` kembali ke °C.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)
from src.tim import latih  # noqa: E402

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "trf"                                   # jalur Transformer (Task #15)

# Hiperparameter jalur Transformer. `tambalan` disetel 20 -> 10 karena masukan per menit (T=120 -> 12 token).
HIPER = {"epoch": 30, "lr": 1e-3, "batch": 64, "wd": 1e-2, "d": 64, "lapis": 2, "kepala": 4, "ffn": 128,
         "dropout": 0.1, "tambalan": 10, "maks_token": 256}


def buat_model(n_keluaran: int, n_kanal: int):
    """Transformer: Conv1d stride `tambalan` memproyeksikan tiap tambalan ke d; token [CLS] + embedding
    posisi; 2 lapis encoder pre-norm (4 kepala, FFN 128); token [CLS] -> LayerNorm -> Linear(d, n_keluaran)."""
    import torch
    import torch.nn as nn

    h = HIPER

    class Trf(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Conv1d(n_kanal, h["d"], h["tambalan"], stride=h["tambalan"])
            self.cls = nn.Parameter(torch.zeros(1, 1, h["d"]))
            self.pos = nn.Parameter(torch.zeros(1, h["maks_token"] + 1, h["d"]))
            nn.init.trunc_normal_(self.pos, std=0.02)
            lapis = nn.TransformerEncoderLayer(h["d"], h["kepala"], h["ffn"], h["dropout"], batch_first=True,
                                               norm_first=True)
            self.enc = nn.TransformerEncoder(lapis, h["lapis"], enable_nested_tensor=False)
            self.norm = nn.LayerNorm(h["d"])
            self.kepala = nn.Linear(h["d"], n_keluaran)

        def forward(self, x):                                   # x [B, kanal, T]
            tok = self.proj(x).transpose(1, 2)                 # [B, n_token, d]
            x = torch.cat([self.cls.expand(len(tok), -1, -1), tok], 1)   # [B, n_token+1, d]
            x = x + self.pos[:, : x.shape[1]]                  # + embedding posisi
            return self.kepala(self.norm(self.enc(x)[:, 0]))   # [B, n_keluaran]  (logit)

    return Trf()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    latih.atur_seed(a.seed)
    t0 = time.time()
    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    kodek = getattr(data, "KODEK", None)                       # KodekRegresiVektor (target Δsuhu 4 horizon)
    keluaran = kodek.n_keluaran if kodek else int(ytr.max()) + 1
    dekode = kodek.dekode if kodek else (lambda z: z.argmax(1))

    model = buat_model(keluaran, Xtr.shape[1])
    info = latih.latih(model, Xtr, ytr, Xva, yva, seed=a.seed, epoch=HIPER["epoch"], lr=HIPER["lr"],
                       batch=HIPER["batch"], wd=HIPER["wd"], cetak=JALUR, kodek=kodek)

    logit_val = latih.prediksi(model, Xva)
    pred_val = dekode(logit_val)
    pred_test = dekode(latih.prediksi(model, Xte)) if (a.final and len(Xte)) else None
    durasi = time.time() - t0

    tambahan = {"jalur": JALUR, "seed": a.seed, "hiper": HIPER, "parameter": latih.jumlah_parameter(model),
                "latensi_ms": latih.latensi_ms(model, Xva), **data.metrik_tim(yva, pred_val, logit=logit_val), **info}
    latih.tulis_hasil(NIM, JALUR, a.seed, pred_val, pred_test, durasi, a.perangkat, tambahan)


if __name__ == "__main__":
    main()
