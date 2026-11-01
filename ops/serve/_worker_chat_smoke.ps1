Write-Output '=== 页面状态 ==='
$a = & curl.exe -s --max-time 12 http://127.0.0.1:8765/arms
if (-not $a) { Write-Output '  无响应'; Get-Content 'D:\from-laptop\_chat.err' -Tail 8 -ErrorAction SilentlyContinue; exit }
$j = $a | ConvertFrom-Json
Write-Output ("  臂数 = " + $j.arms.Count)
Write-Output '  250m 相关：'
$j.arms | Where-Object { $_ -match '250' } | Select-Object -First 6 | ForEach-Object { Write-Output ("    " + $_) }

Write-Output '=== 载入测试（250m）==='
$arm250 = ($j.arms | Where-Object { $_ -match '250' } | Select-Object -First 1)
if ($arm250) {
  $body = @{ arm = $arm250 } | ConvertTo-Json -Compress
  $r = & curl.exe -s --max-time 60 -X POST -H "content-type: application/json" -d $body http://127.0.0.1:8765/load
  Write-Output ("  " + $r)
  $c = & curl.exe -s --max-time 120 -X POST -H "content-type: application/json" -d '{"prompt":"你好"}' http://127.0.0.1:8765/chat
  Write-Output ("  回复: " + $c)
}

Write-Output '=== 载入测试（500M）==='
$arm500 = ($j.arms | Where-Object { $_ -match 'M500L_S11' } | Select-Object -First 1)
if ($arm500) {
  $body = @{ arm = $arm500 } | ConvertTo-Json -Compress
  $r = & curl.exe -s --max-time 60 -X POST -H "content-type: application/json" -d $body http://127.0.0.1:8765/load
  Write-Output ("  " + $r)
  $c = & curl.exe -s --max-time 180 -X POST -H "content-type: application/json" -d '{"prompt":"你好"}' http://127.0.0.1:8765/chat
  Write-Output ("  回复: " + $c)
}
