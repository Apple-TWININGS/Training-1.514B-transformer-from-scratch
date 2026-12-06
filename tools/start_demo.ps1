# 一键拉起 / 自检：021 GPU 模型页 → 隧道 → 适配器 → 演示前端（2026-11-19）
# 用法：
#   powershell -ExecutionPolicy Bypass -File tools\start_demo.ps1           # 起（已在跑则只体检）
#   powershell -ExecutionPolicy Bypass -File tools\start_demo.ps1 -Restart  # 强制重启本机三段
#   powershell -ExecutionPolicy Bypass -File tools\start_demo.ps1 -Status   # 只体检不改
param(
    [switch]$Restart,
    [switch]$Status,
    [switch]$Skip021
)

$ErrorActionPreference = 'Continue'
$PY  = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
$REPO = 'C:\my_projects\Training-a-transformer-from-scratch'
$FE   = 'C:\鲸鱼\deepseek-web'
$LINK = 'D:\from-laptop\_gpu_link'
$LAN  = '172.31.115.233'

function Test-Port([int]$p) {
    (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) -ne $null
}

function Wait-Port([int]$p, [int]$sec = 20) {
    for ($i = 0; $i -lt $sec; $i++) {
        if (Test-Port $p) { return $true }
        Start-Sleep -Seconds 1
    }
    return $false
}

function Stop-Port([int]$p) {
    $c = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
    if ($c) { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 2 }
}

# ---------- ① 021 GPU 模型页 ----------
if (-not $Skip021) {
    $probe = @'
import paramiko, sys
try:
    c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect("connect.nma1.seetacloud.com", port=13597, username="root", password="xM75ObpxcftH", timeout=15, banner_timeout=15)
    i, o, e = c.exec_command("python3 -c "import socket;socket.create_connection(('127.0.0.1',8766),3);print('OK')" 2>/dev/null || echo DOWN", timeout=30)
    code = o.read().decode().strip()
    if "OK" not in code:
        c.exec_command("setsid nohup bash /root/serve_gpu.sh > /root/gpu_webchat.log 2>&1 < /dev/null &", timeout=20)
        print("021: 已拉起 webchat")
    else:
        print("021: webchat 在跑")
    c.close()
except Exception as ex:
    print("021: 连不上（" + type(ex).__name__ + "）")
'@
    $out = $probe | & $PY -
    Write-Host $out
}

if ($Status) {
    Write-Host "`n=== 端口体检 ==="
    foreach ($p in 8767, 8768, 8769) {
        "{0}: {1}" -f $p, $(if (Test-Port $p) { "UP" } else { "DOWN" }) | Write-Host
    }
    return
}

# ---------- ② 隧道 8769 → 021:8766 ----------
if ($Restart) { Stop-Port 8769 }
if (-not (Test-Port 8769)) {
    Start-Process -FilePath $PY -ArgumentList "$LINK\tunnel.py" -WorkingDirectory $LINK -WindowStyle Hidden `
        -RedirectStandardOutput "$LINK\tunnel.out" -RedirectStandardError "$LINK\tunnel.err"
    if (Wait-Port 8769 15) { Write-Host "隧道: 已起 (8769)" } else { Write-Host "隧道: 启动失败" -ForegroundColor Red }
} else { Write-Host "隧道: 已在跑 (8769)" }

# ---------- ③ 适配器 8768 ----------
if ($Restart) { Stop-Port 8768 }
if (-not (Test-Port 8768)) {
    $args = @('ops\serve\openai_adapter.py', '--port', '8768', '--upstream', 'http://127.0.0.1:8769',
              '--model', 'sft_soft_v5', '--max-tokens', '840', '--stream',
              '--rag', 'ops\rag\index.json.gz', '--rag-top', '3', '--rag-extractive',
              '--mock', 'web/demo-chat/mock_answers.json', '--wiki', 'web/demo-chat\wiki.json',
              '--kb', 'ops\rag\kb_index.json.gz', '--lc', 'ops\rag\lc_index.json.gz',
              '--gk', 'web/demo-chat/gk.json', '--contract-api', 'http://127.0.0.1:8770/v1')
    Start-Process -FilePath $PY -ArgumentList $args -WorkingDirectory $REPO -WindowStyle Hidden `
        -RedirectStandardOutput 'D:\from-laptop\_adapter2.log' -RedirectStandardError 'D:\from-laptop\_adapter2.err'
    if (Wait-Port 8768 20) { Write-Host "适配器: 已起 (8768)" } else { Write-Host "适配器: 启动失败" -ForegroundColor Red }
} else { Write-Host "适配器: 已在跑 (8768)" }

# ---------- ④ 演示前端 8767 ----------
if ($Restart) { Stop-Port 8767 }
if (-not (Test-Port 8767)) {
    $env:PORT = '8767'; $env:HOST = '0.0.0.0'; $env:ACCESS_PASSWORD = 'oss2026'
    $env:DEEPSEEK_BASE_URL = 'http://127.0.0.1:8768/v1'; $env:DEEPSEEK_API_KEY = 'local'
    $env:DEMO_MODELS = 'sft_soft_v5,sft_v4_1p5b'
    Start-Process -FilePath 'node' -ArgumentList 'server.mjs' -WorkingDirectory $FE -WindowStyle Hidden `
        -RedirectStandardOutput 'D:\from-laptop\_dsweb.log' -RedirectStandardError 'D:\from-laptop\_dsweb.err'
    if (Wait-Port 8767 15) { Write-Host "前端: 已起 (8767)" } else { Write-Host "前端: 启动失败" -ForegroundColor Red }
} else { Write-Host "前端: 已在跑 (8767)" }

# ---------- ⑤ 端到端自检 ----------
Write-Host "`n=== 自检 ==="
try {
    $h = (Invoke-WebRequest 'http://127.0.0.1:8768/health' -TimeoutSec 8 -UseBasicParsing).Content
    Write-Host "适配器健康: $h"
} catch { Write-Host "适配器健康: 失败" -ForegroundColor Red }

try {
    $body = '{"model":"sft_soft_v5","messages":[{"role":"user","content":"什么是RKEF"}],"stream":false,"max_tokens":60}'
    $t0 = Get-Date
    $r = Invoke-WebRequest 'http://127.0.0.1:8768/v1/chat/completions' -Method POST -Body $body -ContentType 'application/json' -TimeoutSec 120 -UseBasicParsing
    $ms = [int]((Get-Date) - $t0).TotalMilliseconds
    $ans = ($r.Content | ConvertFrom-Json).choices[0].message.content
    Write-Host ("端到端: {0}ms · {1}" -f $ms, $ans.Substring(0, [Math]::Min(40, $ans.Length)))
} catch { Write-Host "端到端: 失败" -ForegroundColor Red }

Write-Host "`n访问: http://127.0.0.1:8767  手机: http://$LAN`:8767  口令: oss2026"
