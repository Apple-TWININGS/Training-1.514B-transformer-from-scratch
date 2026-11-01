Write-Output '=== chat.err 尾部 ==='
Get-Content 'D:\from-laptop\_chat.err' -Tail 25 -ErrorAction SilentlyContinue
Write-Output '=== chat.out 尾部 ==='
Get-Content 'D:\from-laptop\_chat.out' -Tail 8 -ErrorAction SilentlyContinue
Write-Output '=== 服务在跑? ==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -and $c -match '_worker_chat') { Write-Output ("  pid=" + $_.Id + " cpu=" + [int]$_.CPU) }
}
