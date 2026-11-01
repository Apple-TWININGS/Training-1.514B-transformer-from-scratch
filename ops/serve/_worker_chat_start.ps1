#: 重写 worker 上的启动脚本：扫**整个 checkpoints**（51 个臂，含 21 个 sft250m）
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'
$root = 'D:\from-laptop\checkpoints'

Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -and $c -match '_worker_chat') { Stop-Process -Id $_.Id -Force; Write-Output ("killed old " + $_.Id) }
}
Start-Sleep -Seconds 2
$p = Start-Process -FilePath $py `
      -ArgumentList 'D:\from-laptop\_worker_chat.py', '--weights', $root, '--port', '8765' `
      -WindowStyle Hidden `
      -RedirectStandardOutput 'D:\from-laptop\_chat.out' `
      -RedirectStandardError 'D:\from-laptop\_chat.err' -PassThru
Write-Output ("started pid=" + $p.Id)
Start-Sleep -Seconds 14
$r = & curl.exe -s --max-time 15 http://127.0.0.1:8765/arms
if ($r) {
  $j = $r | ConvertFrom-Json
  Write-Output ("臂数 = " + $j.arms.Count)
  $j.arms | Where-Object { $_ -match '250|sft250m' } | Select-Object -First 8 | ForEach-Object { Write-Output ("  " + $_) }
} else { Write-Output '无响应'; Get-Content 'D:\from-laptop\_chat.err' -Tail 10 -ErrorAction SilentlyContinue }
