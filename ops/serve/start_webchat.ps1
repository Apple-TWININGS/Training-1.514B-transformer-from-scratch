#: 一键启动本机的对话页（8765）。双击桌面快捷方式即可，不需要懂命令。
#: 行为：① 先杀掉旧的 8765 实例 ② 后台起服务（隐藏窗口）③ 等端口通了自动开浏览器
#: 2026-10-29：以前这里指 `_dsh_gpu\webchat.py`（归档副本），页面的所有修复（KV cache、
#: 线程数、缺失的 2 个臂）都没生效过 —— 现在指仓库里的 `ops\chat\webchat.py`。
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\wangx37\AppData\Local\Python\bin\python.exe'
$script = 'D:\my_projects\Training-a-transformer-from-scratch\ops\chat\webchat.py'
$log = 'D:\my_projects\Training-a-transformer-from-scratch\_webchat_run.log'

Write-Host '=== 启动小模型对话页 ==='

#: ① 清掉占着 8765 的旧实例
$old = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
foreach ($c in $old) {
  try { Stop-Process -Id $c.OwningProcess -Force; Write-Host ("  关闭旧实例 pid=" + $c.OwningProcess) } catch {}
}
Start-Sleep -Seconds 1

#: ② 起服务
if (-not (Test-Path $script)) {
  Write-Host ("  找不到 " + $script); Read-Host '按回车退出'; exit 1
}
$p = Start-Process -FilePath $py -ArgumentList $script -WorkingDirectory 'D:\my_projects\Training-a-transformer-from-scratch' `
      -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru
Write-Host ("  已启动 pid=" + $p.Id + '（隐藏窗口）')

#: ③ 等端口，最多 40 秒
$ok = $false
for ($i = 0; $i -lt 40; $i++) {
  Start-Sleep -Seconds 1
  try {
    $r = & curl.exe -s -o NUL -w "%{http_code}" --max-time 2 http://127.0.0.1:8765/
    if ($r -eq '200') { $ok = $true; break }
  } catch {}
  if ($p.HasExited) { break }
}
if ($ok) {
  Write-Host '  端口已通 → 打开浏览器'
  Start-Process 'http://127.0.0.1:8765/'
  Start-Sleep -Seconds 2
} else {
  Write-Host '  ❌ 没起来，看错误日志：'
  if (Test-Path "$log.err") { Get-Content "$log.err" -Tail 12 }
  Write-Host ''
  Read-Host '按回车退出'
}
