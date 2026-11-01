Write-Output '=== 进程 ==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -and $c -match '_worker_chat') { Write-Output ("  chat pid=" + $_.Id + " cpu=" + [int]$_.CPU) }
}
Write-Output '=== /arms ==='
$r = & curl.exe -s --max-time 15 http://127.0.0.1:8765/arms
if ($r) {
  $j = $r | ConvertFrom-Json
  Write-Output ("  臂数 = " + $j.arms.Count)
  $j.arms | Select-Object -First 6 | ForEach-Object { Write-Output ("    " + $_) }
} else { Write-Output '  无响应' }
Write-Output '=== /stats ==='
$s = & curl.exe -s --max-time 15 http://127.0.0.1:8765/stats
if ($s) { Write-Output ("  " + $s.Substring(0, [Math]::Min(160, $s.Length))) } else { Write-Output '  无响应' }
Write-Output '=== 页面大小 ==='
$h = & curl.exe -s --max-time 15 http://127.0.0.1:8765/
Write-Output ("  " + [int]($h.Length) + " 字节")
Write-Output '=== 壁纸 ==='
$w = & curl.exe -s -o NUL -w "%{http_code}" --max-time 10 http://127.0.0.1:8765/wallpaper
Write-Output ("  /wallpaper HTTP " + $w)
