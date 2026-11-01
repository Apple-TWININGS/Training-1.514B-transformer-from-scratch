# 重启「跟陈深说话」页面（127.0.0.1:8765）—— 用户本机执行，不要再由工具会话代起
#
# 为什么需要这个脚本：进程原来挂在控制台上，控制台一关，torch 带的 MKL 里那段
# Fortran 运行时就 abort（日志特征是 `forrtl: error (200): program aborting due to
# window-CLOSE event`），页面就"上不去了"。两刀一起下才治得住：
#   ① `pythonw.exe`（无控制台）  ② `FOR_DISABLE_CONSOLE_CTRL_HANDLER=1`（忽略控制台事件）
#
# 用法：右键「用 PowerShell 运行」，或  powershell -ExecutionPolicy Bypass -File ops\_webchat_start.ps1

$ErrorActionPreference = 'Stop'
$root = 'D:\my_projects\_dsh_gpu'
$pyw = 'D:\Python\pythoncore-3.14-64\pythonw.exe'
$port = 8765

$busy = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Write-Host "端口 $port 已被 PID $($busy.OwningProcess) 占用 —— 页面本来就活着，先别重复起。"
    Write-Host "  → http://127.0.0.1:$port/"
    return
}

$env:FOR_DISABLE_CONSOLE_CTRL_HANDLER = '1'
$env:WEBCHAT_THREADS = '8'          # torch 线程数（16 核机器上留一半给系统）
Start-Process -FilePath $pyw `
    -ArgumentList '-u', 'webchat.py' `
    -WorkingDirectory $root `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root '_webchat.log') `
    -RedirectStandardError  (Join-Path $root '_webchat.err.log')

Start-Sleep -Seconds 25
$up = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if ($up) {
    Write-Host "已启动：PID $($up.OwningProcess) → http://127.0.0.1:$port/"
} else {
    Write-Host '没起来，看日志：'
    Get-Content (Join-Path $root '_webchat.err.log') -Tail 20
    Get-Content (Join-Path $root '_webchat.log') -Tail 20
}
