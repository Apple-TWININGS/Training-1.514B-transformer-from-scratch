#: worker 上托管 4 个 OCR 分片：起进程后无限等待，保持 ssh 会话存活
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'

Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -match '_ocr_shard') { try { Stop-Process -Id $_.Id -Force } catch {} }
}
Start-Sleep -Seconds 2

$procs = @()
foreach ($k in 0..3) {
  $p = Start-Process -FilePath $py `
    -ArgumentList 'D:\_ocr_shard2.py', '--root', 'D:\from-laptop\books', '--shard', "$k", '--of', '16' `
    -WindowStyle Hidden -RedirectStandardOutput "D:\_ocr$k.out" -RedirectStandardError "D:\_ocr$k.err" -PassThru
  $procs += $p
  Write-Output ("  shard " + $k + " pid=" + $p.Id)
}

#: 心跳：每 5 分钟报一次存活数，同时让 ssh 会话一直开着（子进程就不会被回收）
$i = 0
while ($true) {
  Start-Sleep -Seconds 300
  $i++
  $alive = 0
  foreach ($p in $procs) { if (-not $p.HasExited) { $alive++ } }
  $t = (Get-ChildItem 'D:\from-laptop\books\_txt_ocr' -Filter *.txt -ErrorAction SilentlyContinue).Count
  Write-Output ("[{0}] 存活 {1}/4 · OCR txt {2}" -f (Get-Date -Format 'HH:mm:ss'), $alive, $t)
  if ($alive -eq 0) { Write-Output '全部退出，结束'; break }
}
