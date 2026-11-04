$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'
$dir = 'C:\Users\夜神月GSK\.cache\huggingface'
New-Item -ItemType Directory -Force -Path $dir | Out-Null

#: 把 002 上的 HF token 写到 worker（同一账号，只是本地化）
$tokFile = Join-Path $dir 'token'
if (Test-Path $tokFile) {
  Write-Output '=== token 已存在 ==='
  Write-Output ("  长度 " + (Get-Content $tokFile -Raw).Trim().Length)
} else {
  Write-Output '=== ❌ 没有 token，请稍后我补一个 ==='
}

Write-Output '=== 启动 AutoMathText 入库（math_web）==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -and $c -match '_amt_get') { Stop-Process -Id $_.Id -Force; Write-Output ("  killed " + $_.Id) }
}
$p = Start-Process -FilePath $py `
  -ArgumentList 'D:\_amt_get_worker.py', '--subset', 'math_web', '--target_tokens', '10000000000', '--min_score', '0.35', '--work', 'D:\amt' `
  -WindowStyle Hidden -RedirectStandardOutput 'D:\_amt.out' -RedirectStandardError 'D:\_amt.err' -PassThru
Write-Output ("  pid=" + $p.Id)
Start-Sleep -Seconds 75
Write-Output '=== 前 75 秒输出 ==='
Get-Content 'D:\_amt.out' -Tail 8 -ErrorAction SilentlyContinue
Write-Output '=== 错误（若有）==='
Get-Content 'D:\_amt.err' -Tail 8 -ErrorAction SilentlyContinue
