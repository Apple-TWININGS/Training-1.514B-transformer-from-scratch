# One-click launcher for the local chat UI (port 8765).
#
# 2026-11-09 rewrite -- why:
#   The old version hard-coded
#     python : C:\Users\wangx37\AppData\Local\Python\bin\python.exe   (old machine)
#     script : D:\my_projects\...\ops\chat\webchat.py                  (old disk)
#   On this machine that either fails outright or starts a STALE copy of the
#   page -- the one with greyed-out "pend" arm buttons and "r22L... / xlSFv2..."
#   in the list.  Everything here is now derived from this file's own path,
#   so the repo can live on any drive.
#
# Behavior: kill whatever holds 8765 -> start from the repo -> wait for the
# port -> open the browser.  Safe to double-click any number of times.

$ErrorActionPreference = 'Continue'

$repo   = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # ...\<repo>
$log    = Join-Path $repo '_webchat_run.log'
$errLog = "$log.err"
$port   = 8765

Write-Host '=== chat UI launcher ==='
Write-Host "repo: $repo"

# 1. free the port
$old = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
foreach ($c in $old) {
  try { Stop-Process -Id $c.OwningProcess -Force; Write-Host "  killed old pid=$($c.OwningProcess)" } catch {}
}
Start-Sleep -Seconds 2

# 2. start detached: pythonw = no console window, survives this script exiting
$pyw = (Get-Command pythonw.exe -ErrorAction SilentlyContinue).Source
if (-not $pyw) { $pyw = 'pythonw' }
$env:PYTHONPATH = $repo
$env:PYTHONIOENCODING = 'utf-8'
$p = Start-Process -FilePath $pyw -ArgumentList '-m', 'ops.chat.webchat' `
      -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
      -RedirectStandardOutput $log -RedirectStandardError $errLog
Write-Host "  started pid=$($p.Id) (pythonw, hidden)"

# 3. wait for the port (up to 90s)
$n = 0
while ($n -lt 90) {
  Start-Sleep -Seconds 1
  $n++
  if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "  listening on $port after ${n}s -> opening browser"
    Start-Process "http://127.0.0.1:$port/chat"
    exit 0
  }
}

Write-Host "  FAIL: not listening after 90s; tail of $errLog"
Get-Content $errLog -Tail 15 -ErrorAction SilentlyContinue
Read-Host 'press Enter to exit'
exit 1
