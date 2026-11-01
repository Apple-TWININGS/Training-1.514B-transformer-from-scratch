Write-Output '=== 带状态码请求 ==='
& curl.exe -s -i --max-time 200 -X POST -H "content-type: application/json" --data-binary "@D:\_b.json" http://127.0.0.1:8765/ask 2>&1 | Select-Object -First 20
Write-Output '=== 服务端错误日志 ==='
Get-Content 'D:\from-laptop\_web.err' -Tail 18 -ErrorAction SilentlyContinue
Write-Output '=== 服务进程 ==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -and $c -match 'webchat') { Write-Output ("  pid=" + $_.Id + " cpu=" + [int]$_.CPU + " rss=" + [int]($_.WorkingSet64/1MB) + "MB") }
}
