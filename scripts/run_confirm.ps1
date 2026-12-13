# Pre-registered confirmatory runs on the held-out TEST split (see PREREGISTRATION.md).
# Start from the repo folder:
#   Session 1 (1.5B policy, about 5 hours):   powershell -ExecutionPolicy Bypass -File scripts\run_confirm.ps1 -Session 1
#   Session 2 (3B policy,   about 2-3 hours): powershell -ExecutionPolicy Bypass -File scripts\run_confirm.ps1 -Session 2
# Safe to stop with Ctrl+C: every finished part is already backed up to GitHub. Re-running a session
# repeats it from the start.
param([int]$Session = 1)

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results, backups, logs | Out-Null
# the log lives in logs\, NOT in results\, so the backup never tries to zip a file that is still open
Start-Transcript -Path "logs\run_confirm_session$Session.txt" -Append

if (-not (Test-Path data\prompts_test.jsonl)) {
    Write-Host "data\prompts_test.jsonl missing: running prepare_data first" -ForegroundColor Yellow
    & $py scripts\prepare_data.py
}

function Backup($label) {
    Write-Host "`n=== BACKUP: $label ===" -ForegroundColor Cyan
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $zip = "backups\confirm_s$($Session)_$stamp.zip"      # unique name; old backups are never deleted
    $files = Get-ChildItem results -File | Where-Object { $_.Name -like "*_test_*" -or $_.Name -like "confirm*" }
    if ($files.Count -eq 0) { Write-Host "nothing to back up yet"; return }
    Compress-Archive -Path $files.FullName -DestinationPath $zip -Force
    git add -f $zip
    git commit -m "Confirmatory run backup (session $Session): $label"
    git pull --no-rebase --no-edit
    git push
}

function Step($label, $cmd) {
    Write-Host "`n=== START: $label  ($(Get-Date -Format HH:mm)) ===" -ForegroundColor Green
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "!!! $label FAILED (exit $LASTEXITCODE), continuing" -ForegroundColor Red }
    Write-Host "=== END: $label  ($(Get-Date -Format HH:mm)) ===" -ForegroundColor Green
}

if ($Session -eq 1) {
    # Part A (about 2 hours): tilt samples on the test split, scored by all four reward models
    Step "A1: tilt generation + DeBERTa (about 65 min)" "$py scripts\measure_tilt.py --split test --n-questions 150 --k 32 --rm deberta"
    Step "A2: OpenLLaMA-3B (about 40 min)"  "$py scripts\measure_tilt.py --split test --n-questions 150 --k 32 --skip-generation --rm openllama3b --rm-batch-size 16"
    Step "A3: Skywork 0.6B (about 7 min)"   "$py scripts\measure_tilt.py --split test --n-questions 150 --k 32 --skip-generation --rm skywork06 --rm-batch-size 16"
    Step "A4: Skywork 1.7B (about 12 min)"  "$py scripts\measure_tilt.py --split test --n-questions 150 --k 32 --skip-generation --rm skywork17 --rm-batch-size 8"
    Backup "part A tilt"
    # Part B (about 2.7 hours): best-of-16 natural samples, scored by all four reward models
    Step "B: best-of-N (about 2.7 h)" "$py scripts\bon.py --split test --n-questions 150 --n-max 16 --rms deberta,openllama3b,skywork06,skywork17 --rm-batch-size 8"
    Backup "part B best-of-N"
    # Part C (1 min): the pre-registered tests
    Step "C: pre-registered tests H1-H4" "$py analysis\confirm.py --results results --split test --n-questions 150"
    Backup "part C confirm"
}
elseif ($Session -eq 2) {
    Step "Best-of-N, Qwen2.5-3B policy (about 2-3 h)" "$py scripts\bon.py --policy Qwen/Qwen2.5-3B-Instruct --split test --n-questions 100 --n-max 16 --rms deberta,skywork06,skywork17 --batch-prompts 1 --rm-batch-size 8"
    Backup "session 2 best-of-N 3B"
    Step "Pre-registered tests H5-H6" "$py analysis\confirm_policy.py --results results --split test"
    Backup "session 2 confirm"
}

Write-Host "`nSESSION $Session DONE $(Get-Date -Format HH:mm). Results are backed up on GitHub in backups\." -ForegroundColor Cyan
Stop-Transcript
