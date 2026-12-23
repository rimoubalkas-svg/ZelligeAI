# Depuis PowerShell : powershell.exe -NoProfile -File D:\ZelligeAI\scripts\continue_experiments.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
Set-Location -LiteralPath $root
. .\scripts\env.ps1
$mutex = New-Object System.Threading.Mutex($false, 'Local\ZelligeAI_Phase5')
if (-not $mutex.WaitOne(0)) { Write-Output 'Supervision active.'; exit 0 }
try {
    $running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -match 'scripts[\\/](run_experiments|train_lora|evaluate_lora|score_baseline|compare_experiments)\.py'
    }
    if ($running) {
        Write-Output 'Calcul actif. Aucun second lancement.'
        Get-Content -LiteralPath outputs\experiments\progress.json -Encoding utf8
        exit 0
    }
    $log = Join-Path $root 'outputs\experiments'
    New-Item -ItemType Directory -Force -Path $log | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $job = Start-Process -FilePath "$root\.venv\Scripts\python.exe" -ArgumentList '-u','scripts/run_experiments.py' -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput "$log\$stamp.log" -RedirectStandardError "$log\$stamp.err" -PassThru
    Write-Output "PID $($job.Id) - $log\$stamp.log"
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
