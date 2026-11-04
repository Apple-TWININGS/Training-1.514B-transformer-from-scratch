Write-Output '=== 进程 ==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -and $c -match '_amt_get') { Write-Output ("  amt pid=" + $_.Id + " cpu=" + [int]$_.CPU) }
}
Write-Output '=== 日志 ==='
Get-Content 'D:\_amt.out' -Tail 6 -ErrorAction SilentlyContinue
Write-Output '=== 错误 ==='
Get-Content 'D:\_amt.err' -Tail 6 -ErrorAction SilentlyContinue
Write-Output '=== 产出 ==='
$b = Get-ChildItem 'D:\amt\bins\math_web' -Filter *.bin -ErrorAction SilentlyContinue
$sum = 0
foreach ($x in $b) { $sum += $x.Length }
Write-Output ("  {0} 个 bin / {1:N2} GB / 约 {2:N2}B token" -f $b.Count, ($sum / 1GB), ($sum / 2 / 1e9))
Write-Output '=== state ==='
if (Test-Path 'D:\amt\math_web_state.json') { Get-Content 'D:\amt\math_web_state.json' -Raw | Select-Object -First 1 }
