# 启动本地 chat UI（默认 8766）
#
# 2026-11-12：8765 被另一个静态页面（游戏）占用，所以默认端口改成 8766。
# 用法：
#   powershell -ExecutionPolicy Bypass -File ops\serve\start_webchat.ps1            # 8766
#   powershell -ExecutionPolicy Bypass -File ops\serve\start_webchat.ps1 -Port 8770 # 自定义
#   powershell -ExecutionPolicy Bypass -File ops\serve\start_webchat.ps1 -NoBrowser
param(
  [int]$Port = 8766,
  [switch]$NoBrowser
)

$ErrorActionPreference = 'Continue'
$repo   = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$log    = Join-Path $repo "_webchat_run_$Port.log"
$errLog = "$log.err"

Write-Host '=== chat UI launcher ==='
Write-Host "repo: $repo"
Write-Host "port: $Port"

# 1. 只清自己这个端口（绝不动别的端口，避免误杀别人的服务）
$old = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
foreach ($c in $old) {
  try { Stop-Process -Id $c.OwningProcess -Force; Write-Host "  killed old pid=$($c.OwningProcess)" } catch {}
}
Start-Sleep -Seconds 1

# 2. 后台启动（pythonw：无控制台窗口，脚本退出后仍存活）
$pyw = (Get-Command pythonw.exe -ErrorAction SilentlyContinue).Source
if (-not $pyw) { $pyw = 'pythonw' }
$env:PYTHONPATH = $repo
$env:PYTHONIOENCODING = 'utf-8'
$env:WEBCHAT_PORT = "$Port"
#: 1.5B 一份就 6 GB 权重，本机 15.9 GB 内存 —— 只留 1 份缓存，换臂时重载
$env:WEBCHAT_KEEP = "1"
$p = Start-Process -FilePath $pyw -ArgumentList '-m', 'ops.chat.webchat' `
      -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
      -RedirectStandardOutput $log -RedirectStandardError $errLog
Write-Host "  started pid=$($p.Id) (pythonw, hidden)"

# 3. 等端口就绪（最多 120 s；CPU 上加载 500M 要十几秒）
$n = 0
while ($n -lt 120) {
  Start-Sleep -Seconds 1
  $n++
  if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "  listening on $Port after ${n}s"
    Write-Host "  URL: http://127.0.0.1:$Port/chat"
    if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$Port/chat" }
    exit 0
  }
}
Write-Host "  FAIL: not listening after 120s; tail of $errLog"
Get-Content $errLog -Tail 20 -ErrorAction SilentlyContinue
exit 1
