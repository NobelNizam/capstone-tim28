function Adegan($teks) { Write-Host ""; Write-Host "=== $teks ===" -ForegroundColor Cyan; Start-Sleep -Seconds 3 }

Adegan "1. Data meja: 7 sesi rekaman (14-19 Nov 2026)"
Get-ChildItem data -Directory -Filter "sesi-*" | Select-Object Name
Start-Sleep -Seconds 4

Adegan "2. Pemotong jendela: X (N, 6 kanal, 120 menit), y (N, 4 horizon)"
python -c "from src.protokol import data; r=data.muat(); print([a.shape for a in r])"
Start-Sleep -Seconds 4

Adegan "3. Latih RNN (LSTM) seed 1, dinilai oleh evaluate.py"
python models/123450033/run.py --seed 1
Start-Sleep -Seconds 4

Adegan "4. Hasil: results/123450033/metrics.json"
Get-Content results\123450033\metrics.json
Start-Sleep -Seconds 6

Adegan "5. Komparasi MAE: persistensi 0.4765 | TL+AE (Efi) 0.4989 | RNN (saya) 0.5122"
Write-Host "Sumber: reports/hasil_komparasi.md (PR #9) dan metrics.json di atas"
Start-Sleep -Seconds 8