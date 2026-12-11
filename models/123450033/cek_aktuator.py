"""Latihan kering gladi #9: cek kejadian aktuator.csv per kanal (hanya baca)."""
import csv
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

WIB = timezone(timedelta(hours=7))
AKAR = Path(__file__).resolve().parents[2]


def baca(sesi):
    with (AKAR / "data" / sesi / "aktuator.csv").open(encoding="utf-8", errors="replace") as f:
        for b in csv.DictReader(f):
            try:
                yield float(b["t_host"]), b["nama"], float(b["nilai"])
            except (ValueError, KeyError, TypeError):
                continue


def jam(t):
    return datetime.fromtimestamp(t, WIB).strftime("%d-%m %H:%M:%S")


for sesi in sys.argv[1:]:
    print(f"== {sesi}")
    kej = list(baca(sesi))
    for n in sorted({x for _, x, _ in kej}):
        ev = [(t, v) for t, x, v in kej if x == n]
        print(f"-- {n}: {len(ev)} kejadian, 6 pertama (WIB):")
        for t, v in ev[:6]:
            print("   ", jam(t), v)
        nyala = [t for t, v in ev if v > 0]
        if len(nyala) > 1:
            print("    jarak antar-nyala (menit):", [round((b - a) / 60, 1) for a, b in zip(nyala, nyala[1:])][:8])
        dur, mulai = [], None
        for t, v in ev:
            if v > 0 and mulai is None:
                mulai = t
            elif v == 0 and mulai is not None:
                dur.append(round(t - mulai, 1))
                mulai = None
        if dur:
            print("    lama nyala (detik):", dur[:8])