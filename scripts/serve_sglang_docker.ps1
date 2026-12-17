<#
.SYNOPSIS
    Avvia il server di inferenza OpenAI-compatible SGLang in Docker GPU per translated/Lara-4-Mini-Base.
.DESCRIPTION
    Pensato per la workstation di laboratorio Lenovo ThinkStation P3 Ultra G2 (NVIDIA RTX PRO 2000 16 GB).
    Richiede Docker Desktop / Engine con supporto NVIDIA Container Toolkit e la variabile d'ambiente HF_TOKEN.
.EXAMPLE
    $env:HF_TOKEN = "hf_xxxxxxxx"
    .\scripts\serve_sglang_docker.ps1 -Port 30000
#>

param(
    [string]$ModelId = "translated/Lara-4-Mini-Base",
    [int]$Port = 30000,
    [string]$HfCacheDir = "$env:USERPROFILE\.cache\huggingface",
    [double]$MemFractionStatic = 0.80
)

if (-not $env:HF_TOKEN) {
    Write-Error "Variabile d'ambiente HF_TOKEN non impostata. Esegui: `$env:HF_TOKEN = 'hf_...'"
    exit 1
}

if (-not (Test-Path $HfCacheDir)) {
    New-Item -ItemType Directory -Path $HfCacheDir -Force | Out-Null
}

Write-Host "[INFO] Avvio SGLang per '$ModelId' su http://localhost:$Port/v1 ..." -ForegroundColor Cyan

docker run --rm --gpus all `
    --shm-size 16g `
    -p "${Port}:30000" `
    -v "${HfCacheDir}:/root/.cache/huggingface" `
    -e "HF_TOKEN=$env:HF_TOKEN" `
    --ipc=host `
    lmsysorg/sglang:latest `
    python3 -m sglang.launch_server `
    --model-path "$ModelId" `
    --host 0.0.0.0 `
    --port 30000 `
    --trust-remote-code `
    --mem-fraction-static $MemFractionStatic
