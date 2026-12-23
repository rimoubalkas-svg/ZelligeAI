param([switch]$SansNavigateur)
$ErrorActionPreference='Stop'
try {
    Set-Location -LiteralPath $PSScriptRoot
    . .\scripts\env.ps1
    $env:VIRTUAL_ENV=Join-Path $PSScriptRoot '.venv'
    $env:PATH="$env:VIRTUAL_ENV\Scripts;$env:PATH"
    $env:HF_HUB_OFFLINE='1'
    $env:TRANSFORMERS_OFFLINE='1'
    $env:STREAMLIT_BROWSER_GATHER_USAGE_STATS='false'
    $python=Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) {throw 'Environnement Python introuvable.'}
    $existing = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.ExecutablePath -eq $python -and $_.CommandLine -match 'streamlit run app\.py .*--server\.port=(\d+)'
    } | Select-Object -First 1
    if ($existing -and $existing.CommandLine -match '--server\.port=(\d+)') {
        $url="http://127.0.0.1:$($Matches[1])"
        Write-Output "ZelligeAI $url - PID $($existing.ProcessId)"
        if(!$SansNavigateur){Start-Process $url}
        exit 0
    }
    $folder=Join-Path $PSScriptRoot 'outputs\app'
    New-Item -ItemType Directory -Force -Path $folder | Out-Null
    $port=8501
    $used=[Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port
    while ($used -contains $port) {$port++}
    $url="http://127.0.0.1:$port"
    $log=Join-Path $folder "serveur-$port"
    $server=Start-Process -FilePath $python -ArgumentList '-m','streamlit','run','app.py','--server.address=127.0.0.1',"--server.port=$port",'--server.headless=true' -WorkingDirectory $PSScriptRoot -PassThru -WindowStyle Hidden -RedirectStandardOutput "$log.log" -RedirectStandardError "$log.err"
    for($i=0;$i -lt 45;$i++){
        if($server.HasExited){throw (Get-Content "$log.err" -Raw)}
        try {$ready=(Invoke-WebRequest "$url/_stcore/health" -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200} catch {$ready=$false}
        if($ready){break}
        Start-Sleep -Milliseconds 500
    }
    if(!$ready){throw "Serveur indisponible. Consulter $log.err"}
    Write-Output "ZelligeAI $url - PID $($server.Id)"
    if(!$SansNavigateur){Start-Process $url}
} catch {Write-Error "ZelligeAI - $($_.Exception.Message)"; exit 1}
