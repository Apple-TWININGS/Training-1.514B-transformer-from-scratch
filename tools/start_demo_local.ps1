# Local OSS RAG demo (no remote 021 / no SSH tunnel):
#   8766  local model page  (ops/chat/webchat.py, model sft_soft_v5 from E:)
#   8768  OpenAI adapter + RAG (ops/serve/openai_adapter.py, OSS index in ops/rag)
#   8767  deepseek-web front-end (C:\鲸鱼\deepseek-web)
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File tools\start_demo_local.ps1
#   powershell -ExecutionPolicy Bypass -File tools\start_demo_local.ps1 -Restart
#   powershell -ExecutionPolicy Bypass -File tools\start_demo_local.ps1 -Status
#
# Notes:
#   - Model file: E:\checkpoints\1p5b\sft_demo_soft_v5.pt (1.5B, fp32 on disk).
#   - This laptop has 16 GB RAM; the page loads it in bf16 on CPU
#     (WEBCHAT_CPU_DTYPE=bf16) to fit. Load takes ~55 s on first query.
#   - 8766 page is the raw model chat; 8767 is the RAG demo UI (password oss2026).
param(
    [switch]$Restart,
    [switch]$Status,
    [string]$Model = 'sft_soft_v5'
)
$ErrorActionPreference = 'Continue'
$PY = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
$REPO = 'C:\my_projects\Training-a-transformer-from-scratch'
# Resolve the front-end dir without hard-coding its non-ASCII parent folder
# (PS 5.1 reads UTF-8 scripts without BOM as ANSI, so keep the literal ASCII).
$FE = Get-ChildItem 'C:\' -Directory -ErrorAction SilentlyContinue |
    ForEach-Object { Join-Path $_.FullName 'deepseek-web' } |
    Where-Object { Test-Path (Join-Path $_ 'server.mjs') } |
    Select-Object -First 1
if (-not $FE) { Write-Host 'front-end dir not found (C:\*\deepseek-web\server.mjs)' -ForegroundColor Red }
$LOGDIR = 'D:\from-laptop'

function Test-Port([int]$p) {
    (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) -ne $null
}
function Stop-Port([int]$p) {
    $c = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
    if ($c) { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 2 }
}
function Wait-Port([int]$p, [int]$sec = 30) {
    for ($i = 0; $i -lt $sec; $i++) { if (Test-Port $p) { return $true }; Start-Sleep -Seconds 1 }
    return $false
}

if ($Status) {
    foreach ($p in 8766, 8767, 8768) {
        "{0}: {1}" -f $p, $(if (Test-Port $p) { 'UP' } else { 'DOWN' }) | Write-Host
    }
    return
}

# ---------- 8766: local model page ----------
if ($Restart) { Stop-Port 8766 }
if (-not (Test-Port 8766)) {
    $env:WEBCHAT_PORT = '8766'
    $env:WEBCHAT_DEFAULT = $Model
    $env:WEBCHAT_KEEP = '1'
    $env:WEBCHAT_DEVICE = 'cpu'
    $env:WEBCHAT_THREADS = '8'
    $env:WEBCHAT_WARM = 'none'
    $env:WEBCHAT_PREWARM = '0'
    $env:WEBCHAT_CPU_DTYPE = 'bf16'
    Start-Process -FilePath $PY -ArgumentList '-u', '-m', 'ops.chat.webchat' -WorkingDirectory $REPO -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LOGDIR '_local_webchat.log') `
        -RedirectStandardError (Join-Path $LOGDIR '_local_webchat.err')
    if (Wait-Port 8766 40) { Write-Host "8766 model page: UP (model=$Model, cpu/bf16)" }
    else { Write-Host "8766 model page: FAILED (see $LOGDIR\_local_webchat.log)" -ForegroundColor Red }
} else { Write-Host '8766 model page: already UP' }

# ---------- 8768: adapter + RAG ----------
if ($Restart) { Stop-Port 8768 }
if (-not (Test-Port 8768)) {
    $args = @('ops\serve\openai_adapter.py', '--port', '8768',
              '--upstream', 'http://127.0.0.1:8766', '--model', $Model, '--max-tokens', '840',
              '--stream',
              '--rag', 'ops\rag\index.json.gz', '--rag-top', '3', '--rag-extractive',
              '--kb', 'ops\rag\kb_index.json.gz', '--lc', 'ops\rag\lc_index.json.gz',
              '--gk', 'web\demo-chat\gk.json')
    Start-Process -FilePath $PY -ArgumentList $args -WorkingDirectory $REPO -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LOGDIR '_local_adapter.log') `
        -RedirectStandardError (Join-Path $LOGDIR '_local_adapter.err')
    if (Wait-Port 8768 20) { Write-Host '8768 RAG adapter: UP' }
    else { Write-Host "8768 RAG adapter: FAILED (see $LOGDIR\_local_adapter.log)" -ForegroundColor Red }
} else { Write-Host '8768 RAG adapter: already UP' }

# ---------- 8767: deepseek-web front-end ----------
if ($Restart) { Stop-Port 8767 }
if (-not (Test-Port 8767)) {
    $env:PORT = '8767'
    $env:HOST = '127.0.0.1'
    $env:ACCESS_PASSWORD = 'oss2026'
    $env:DEEPSEEK_BASE_URL = 'http://127.0.0.1:8768/v1'
    $env:DEEPSEEK_API_KEY = 'local'
    $env:DEMO_MODELS = $Model
    Start-Process -FilePath 'node' -ArgumentList 'server.mjs' -WorkingDirectory $FE -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LOGDIR '_local_fe.log') `
        -RedirectStandardError (Join-Path $LOGDIR '_local_fe.err')
    if (Wait-Port 8767 20) { Write-Host '8767 front-end: UP' }
    else { Write-Host "8767 front-end: FAILED (see $LOGDIR\_local_fe.log)" -ForegroundColor Red }
} else { Write-Host '8767 front-end: already UP' }

Write-Host ''
Write-Host 'Open: http://127.0.0.1:8766/        (raw model chat)'
Write-Host 'Open: http://127.0.0.1:8767/        (OSS RAG demo, password: oss2026)'
Write-Host 'API : http://127.0.0.1:8768/v1      (OpenAI-compatible, model sft_soft_v5)'
