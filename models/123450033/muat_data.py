"""Pemuat data meja untuk uji lokal jalur RNN (tidak mengubah src/protokol/data.py milik tim).

Meramal PERUBAHAN suhu ruang +15/+30/+45/+60 menit dari 120 menit terakhir (mengikuti Repo Kunci).
Mengembalikan X [N, 6, 120] (belum dinormalisasi, run.py yang menormalkan) dan y [N, 4].
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
HORIZON = (15, 30, 45, 60)
RIWAYAT = 120
CELAH = 5
LUX_MAKS = 2000.0
WIB = timezone(timedelta(hours=7))
SESI = ["sesi-20261114-000000", "sesi-20261115-050000", "sesi-20261118-000000", "sesi-20261118-050001",
        "sesi-20261119-000000", "sesi-20261119-050000", "sesi-20261119-202155"]
VAL_BLOK = "19-11 00.00"
UJI_BLOK = "19-11 20.21"


def _angka(baris, idx):
    try:
        return [float(baris[i]) for i in idx]
    except (ValueError, IndexError):
        return None


def _per_menit(folder):
    """{menit epoch: [daya, tegangan, suhu, lux]}, rata-rata per menit (nan bila tidak ada)."""
    jum = {}
    with (folder / "daya.csv").open(encoding="utf-8", errors="replace") as f:
        r = csv.reader(f)
        k = next(r)
        idx = [k.index(c) for c in ("t_host", "bus_mV", "arus_mA")]
        for b in r:
            v = _angka(b, idx)
            if v is None or v[0] != v[0] or v[1] != v[1] or v[2] != v[2]:
                continue
            s = jum.setdefault(int(v[0] // 60), [0.0, 0.0, 0])
            s[0] += max(v[1] * v[2] / 1e6, 0.0)
            s[1] += v[1]
            s[2] += 1
    ling = {}
    with (folder / "lingkungan.csv").open(encoding="utf-8", errors="replace") as f:
        r = csv.reader(f)
        k = next(r)
        idx = [k.index(c) for c in ("t_host", "suhu_C", "lux")]
        for b in r:
            v = _angka(b, idx)
            if v is None or v[0] != v[0]:
                continue
            s = ling.setdefault(int(v[0] // 60), [0.0, 0, 0.0, 0])
            if v[1] == v[1]:
                s[0] += v[1]
                s[1] += 1
            if v[2] == v[2]:
                s[2] += min(v[2], LUX_MAKS)
                s[3] += 1
    hasil = {}
    for m, (p, v, n) in jum.items():
        li = ling.get(m, [0.0, 0, 0.0, 0])
        hasil[m] = [p / n, v / n, li[0] / li[1] if li[1] else np.nan, li[2] / li[3] if li[3] else np.nan]
    return hasil


def _blok():
    semua = {}
    for s in SESI:
        semua.update(_per_menit(AKAR / "data" / s))
    menit = np.array(sorted(semua))
    putus = np.where(np.diff(menit) > CELAH + 1)[0] + 1
    hasil = []
    for bag in np.split(menit, putus):
        penuh = np.arange(bag[0], bag[-1] + 1)
        nilai = np.full((len(penuh), 4), np.nan)
        for i, m in enumerate(penuh):
            if m in semua:
                nilai[i] = semua[m]
        for k in range(4):
            ada = ~np.isnan(nilai[:, k])
            if ada.sum() >= 2:
                nilai[:, k] = np.interp(np.arange(len(penuh)), np.flatnonzero(ada), nilai[ada, k])
        nama = f"{datetime.fromtimestamp(int(penuh[0]) * 60, WIB):%d-%m %H.%M}"
        hasil.append((nama, penuh, nilai))
    return hasil


def muat():
    H = max(HORIZON)
    bagian = {"latih": ([], []), "val": ([], []), "uji": ([], [])}
    for nama, m, v in _blok():
        if len(m) < RIWAYAT + H:
            continue
        j = ((m * 60 + 7 * 3600) % 86400) / 3600.0 / 24 * 2 * np.pi
        seri = np.stack([v[:, 2], np.log1p(v[:, 3]), v[:, 0], v[:, 1], np.sin(j), np.cos(j)]).astype(np.float32)
        tujuan = "val" if nama == VAL_BLOK else "uji" if nama == UJI_BLOK else "latih"
        for t in range(RIWAYAT - 1, len(m) - H):
            w = seri[:, t - RIWAYAT + 1:t + 1].copy()
            w[:4] -= w[:4, -1:]                       # 4 kanal fisik relatif terhadap nilai menit t
            y = [v[t + h, 2] - v[t, 2] for h in HORIZON]
            if np.isfinite(w).all() and np.isfinite(y).all():
                bagian[tujuan][0].append(w)
                bagian[tujuan][1].append(y)
    hasil = []
    for k in ("latih", "val", "uji"):
        hasil += [np.asarray(bagian[k][0], np.float32), np.asarray(bagian[k][1], np.float32)]
    return tuple(hasil)