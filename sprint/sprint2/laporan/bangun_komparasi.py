"""Bangun tabel komparasi Sprint 2 dari hasil tiap jalur (tanpa melatih ulang)."""
import json
import statistics as st
from pathlib import Path

AKAR = Path(__file__).resolve().parents[3]
HASIL2 = AKAR / "sprint" / "sprint2" / "hasil"
HASIL1 = AKAR / "sprint" / "sprint1" / "hasil"
OUT = AKAR / "sprint" / "sprint2" / "laporan" / "hasil_komparasi.md"


def kumpul(d):
    if d.name == "123450005":          # hanya konfigurasi utama, bukan ablation
        d = d / "utama"
    berkas = sorted(d.rglob("metrics*.json"))
    final = [p for p in berkas if "final" in p.name]
    per_seed = {}
    for p in final or berkas:
        m = json.loads(p.read_text(encoding="utf-8"))
        if "metrik" not in m or "seed" not in m:
            continue
        if m["seed"] in per_seed:
            print(f"PERINGATAN {d.name}: seed {m['seed']} ganda ({p.name}), yang pertama dipakai")
            continue
        per_seed[m["seed"]] = m
    return per_seed


def fmt(v):
    return f"{st.mean(v):.4f} ± {st.stdev(v):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


sumber = [d for d in sorted(HASIL2.iterdir()) if d.is_dir()]
ada = {d.name for d in sumber}
for nama in ("123450117", "baseline", "non-dl"):    # dari Sprint 1 bila Sprint 2 belum ada
    nama2 = "123450117" if nama == "123450117" else nama
    if nama2 not in ada and (HASIL1 / nama2).is_dir():
        sumber.append(HASIL1 / nama2)

baris, hashes, pers = [], set(), None
for d in sumber:
    ps = kumpul(d)
    if not ps:
        print(f"LEWAT {d.relative_to(AKAR)}: tidak ada metrics yang valid")
        continue
    ms = [ps[s] for s in sorted(ps)]
    hashes |= {m["data_hash"] for m in ms}
    mae = [m["metrik"]["val_mae"] for m in ms]
    if d.name == "non-dl":
        pers = st.mean(mae)
    baris.append((d, ms[0].get("model", "?"), sorted(ps), mae,
                  [m["metrik"]["val_rmse"] for m in ms], [m["metrik"]["val_r2"] for m in ms]))

teks = ["# Hasil komparasi Sprint 2 (validasi, rerata ± sb antar-seed)", "",
        "| Folder | Model | Seed | MAE (°C) | RMSE (°C) | R² | Skill vs persistensi | Sumber |",
        "|---|---|---|---|---|---|---|---|"]
sprint1 = []
for d, model, seeds, mae, rmse, r2 in baris:
    skill = f"{1 - st.mean(mae) / pers:+.3f}" if pers else "—"
    tanda = " (Sprint 1)" if "sprint1" in d.parts else ""
    if tanda:
        sprint1.append(d.name)
    teks.append(f"| {d.name}{tanda} | {model} | {','.join(map(str, seeds))} | {fmt(mae)} | {fmt(rmse)} | {fmt(r2)} "
                f"| {skill} | {d.relative_to(AKAR)} |")
teks += ["", f"data_hash: {', '.join(sorted(hashes))}"
         + ("" if len(hashes) == 1 else "  **PERINGATAN: data_hash berbeda antarjalur**"),
         "Skill = 1 − MAE/MAE persistensi (non-dl). Data uji tidak dipakai."]
if "123450117" in sprint1:
    teks.append("Catatan: jalur 123450117 (Transformer) memakai hasil Sprint 1 (1 seed); hasil Sprint 2 belum tersedia.")
OUT.write_text("\n".join(teks) + "\n", encoding="utf-8")
print("\n".join(teks))
print(f"\n→ {OUT.relative_to(AKAR)}")
