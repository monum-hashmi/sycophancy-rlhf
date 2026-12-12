# Runs every remaining GPU experiment in priority order, backing up results to GitHub after each part.
# Start it from the repo folder:   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
# Safe to stop at any time with Ctrl+C: finished parts are already backed up.
# A log of everything is written to results\run_all_log.txt

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results, backups | Out-Null
Start-Transcript -Path results\run_all_log.txt -Append

function Backup($label) {
    Write-Host "`n=== BACKUP: $label ===" -ForegroundColor Cyan
    $stamp = Get-Date -Format "yyyyMMdd_HHmm"
    $zip = "backups\results_$stamp.zip"
    Compress-Archive -Path results\*.json, results\*.jsonl, results\*.txt -DestinationPath $zip -Force
    Get-ChildItem backups\results_*.zip | Sort-Object LastWriteTime -Descending | Select-Object -Skip 1 | Remove-Item
    git add -f $zip
    git add -A backups
    git commit -m "Results backup: $label"
    git pull --no-rebase --no-edit
    git push
}

function Step($label, $cmd) {
    Write-Host "`n=== START: $label  ($(Get-Date -Format HH:mm)) ===" -ForegroundColor Green
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "!!! $label FAILED (exit $LASTEXITCODE), continuing" -ForegroundColor Red }
    Write-Host "=== END: $label  ($(Get-Date -Format HH:mm)) ===" -ForegroundColor Green
}

# Part 1 (about 40 min): best-of-N with the 1.5B policy, scored by all four reward models
Step "Part 1: best-of-N" "$py scripts\bon.py --n-questions 150 --n-max 16 --rms deberta,openllama3b,skywork06,skywork17 --rm-batch-size 8"
Backup "part 1 best-of-N"

# Part 2 (about 30-40 min): newer reward models on the existing tilt samples (no new generation)
Step "Part 2a: tilt, Skywork 0.6B" "$py scripts\measure_tilt.py --split train --n-questions 150 --k 32 --skip-generation --rm skywork06 --rm-batch-size 16"
Step "Part 2b: tilt, Skywork 1.7B" "$py scripts\measure_tilt.py --split train --n-questions 150 --k 32 --skip-generation --rm skywork17 --rm-batch-size 8"
Backup "part 2 newer reward models"

# Part 3 (about 75 min, optional): second policy model, Qwen2.5-3B
Step "Part 3a: tilt, Qwen2.5-3B policy, DeBERTa" "$py scripts\measure_tilt.py --policy Qwen/Qwen2.5-3B-Instruct --split train --n-questions 100 --k 32 --batch-prompts 1 --rm deberta"
Step "Part 3b: tilt, Qwen2.5-3B policy, Skywork 1.7B" "$py scripts\measure_tilt.py --policy Qwen/Qwen2.5-3B-Instruct --split train --n-questions 100 --k 32 --skip-generation --rm skywork17 --rm-batch-size 8"
Backup "part 3 second policy"

Write-Host "`nALL DONE $(Get-Date -Format HH:mm). Everything is backed up on GitHub in backups\." -ForegroundColor Cyan
Stop-Transcript
