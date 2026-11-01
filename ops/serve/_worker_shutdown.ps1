$ErrorActionPreference = 'Continue'
Write-Output '=== 关停前进度 ==='
#: ① math_web 入库
$st = 'D:\amt\math_web_state.json'
if (Test-Path $st) {
  $j = Get-Content $st -Raw -Encoding UTF8 | ConvertFrom-Json
  Write-Output ("  math_web: {0:N0} token · {1} 篇 · 已完成 {2} 文件 · 分片 {3}" -f `
    $j.tokens, $j.docs, $j.files_done.Count, $j.shard)
}
$bins = Get-ChildItem 'D:\amt\bins\math_web' -Filter *.bin -ErrorAction SilentlyContinue
$bs = 0
foreach ($b in $bins) { $bs += $b.Length }
Write-Output ("  bins: {0} 个 / {1:N2} GB" -f $bins.Count, ($bs / 1GB))

#: ② OCR
$txt = Get-ChildItem 'D:\from-laptop\books\_txt_ocr' -Filter *.txt -ErrorAction SilentlyContinue
$ts = 0
foreach ($t in $txt) { $ts += $t.Length }
Write-Output ("  OCR: {0} 本 / {1:N1} MB" -f $txt.Count, ($ts / 1MB))

Write-Output ''
Write-Output '=== 停止所有 python 任务 ==='
$p = Get-Process python -ErrorAction SilentlyContinue
if ($p) {
  foreach ($x in $p) {
    $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $x.Id) -ErrorAction SilentlyContinue).CommandLine
    $tag = 'python'
    if ($c -match '_amt_get') { $tag = 'math_web 入库' }
    elseif ($c -match '_ocr_shard') { $tag = 'OCR' }
    elseif ($c -match 'webchat') { $tag = '对话页' }
    try { Stop-Process -Id $x.Id -Force; Write-Output ("  已停 " + $tag + " pid=" + $x.Id) } catch {}
  }
} else {
  Write-Output '  没有 python 进程'
}
Start-Sleep -Seconds 2

Write-Output ''
Write-Output '=== 关停后确认 ==='
$left = Get-Process python -ErrorAction SilentlyContinue
if ($left) { foreach ($x in $left) { Write-Output ("  仍在跑 pid=" + $x.Id) } } else { Write-Output '  ✅ 所有 python 已退出' }

Write-Output ''
Write-Output '=== 明天续跑需要的文件都在 ==='
foreach ($f in 'D:\_amt_get_worker.py', 'D:\amt\math_web_state.json', 'D:\_ocr_shard2.py',
               'D:\from-laptop\books\_ocr_worklist.csv', 'D:\from-laptop\webchat.py',
               'D:\from-laptop\_wweb.ps1', 'D:\_amt_start.ps1') {
  Write-Output ("  {0}  {1}" -f (Test-Path $f), $f)
}
Write-Output ''
Write-Output '=== 磁盘 ==='
Get-Volume -ErrorAction SilentlyContinue | Where-Object { $_.DriveLetter -in 'C', 'D' } | ForEach-Object {
  Write-Output ("  {0}: 剩 {1:N1} GB" -f $_.DriveLetter, ($_.SizeRemaining / 1GB))
}
