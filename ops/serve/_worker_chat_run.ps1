$py = '<USER_HOME>\AppData\Local\Programs\Python\Python312\python.exe'
Write-Output '=== 分词器就位 ==='
Get-ChildItem '<LOCAL_DATA>\repo' -Recurse -File -Filter *.json |
  ForEach-Object { Write-Output ("  {0,6:N1} MB  {1}" -f ($_.Length / 1MB), $_.FullName) }

Write-Output '=== 启动对话页（8765）==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -and $c -match '_worker_chat') { Stop-Process -Id $_.Id -Force; Write-Output ("  killed old " + $_.Id) }
}
$p = Start-Process -FilePath $py -ArgumentList '<LOCAL_DATA>\_worker_chat.py', '--weights', '<LOCAL_DATA>\checkpoints\weights', '--port', '8765' `
      -WindowStyle Hidden -RedirectStandardOutput '<LOCAL_DATA>\_chat.out' -RedirectStandardError '<LOCAL_DATA>\_chat.err' -PassThru
Write-Output ("  pid=" + $p.Id)
Start-Sleep -Seconds 12
Write-Output '=== /arms 自测 ==='
try {
  $r = Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:8765/arms' -TimeoutSec 10
  Write-Output ("  HTTP " + $r.StatusCode + " · " + $r.Content.Substring(0, [Math]::Min(300, $r.Content.Length)))
} catch {
  Write-Output ("  /arms 失败: " + $_.Exception.Message)
  Write-Output '  --- stderr ---'
  Get-Content '<LOCAL_DATA>\_chat.err' -Tail 12 -ErrorAction SilentlyContinue
}
