#: 在 worker 上起「本机同款」88 臂页
$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -and ($c -match '_worker_chat|webchat')) { Stop-Process -Id $_.Id -Force; Write-Output ("killed " + $_.Id) }
}
Start-Sleep -Seconds 2
$p = Start-Process -FilePath $py -ArgumentList 'D:\from-laptop\webchat.py' `
  -WorkingDirectory 'D:\from-laptop' -WindowStyle Hidden `
  -RedirectStandardOutput 'D:\from-laptop\_web.out' -RedirectStandardError 'D:\from-laptop\_web.err' -PassThru
Write-Output ("pid=" + $p.Id)
Start-Sleep -Seconds 25
Write-Output '=== out ==='
Get-Content 'D:\from-laptop\_web.out' -Tail 10 -ErrorAction SilentlyContinue
Write-Output '=== err ==='
Get-Content 'D:\from-laptop\_web.err' -Tail 12 -ErrorAction SilentlyContinue
Write-Output '=== 首页 ==='
& curl.exe -s -o NUL -w "HTTP=%{http_code}`n" --max-time 15 http://127.0.0.1:8765/
