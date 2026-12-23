$root = Split-Path $PSScriptRoot
$env:TEMP = Join-Path $root '.cache\tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $root '.cache\pip'
$env:HF_HOME = Join-Path $root '.cache\hf'
$env:TORCH_HOME = Join-Path $root '.cache\torch'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:HF_XET_CACHE = Join-Path $env:HF_HOME 'xet'
$env:HF_DATASETS_CACHE = Join-Path $env:HF_HOME 'datasets'
$env:CUDA_CACHE_PATH = Join-Path $root '.cache\cuda'
$env:XDG_CACHE_HOME = Join-Path $root '.cache'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $root '.cache\inductor'
$env:TRITON_CACHE_DIR = Join-Path $root '.cache\triton'
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
