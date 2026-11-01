Write-Output '=== worker 进程 ==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -match '_ocr_shard') { Write-Output ("  OCR  pid=" + $_.Id) }
  elseif ($c -match '_amt_get') { Write-Output ("  入库 pid=" + $_.Id) }
  elseif ($c -match 'webchat') { Write-Output ("  页面 pid=" + $_.Id) }
}
Write-Output '=== 产出 ==='
$t = Get-ChildItem 'D:\from-laptop\books\_txt_ocr' -Filter *.txt -ErrorAction SilentlyContinue
Write-Output ("  OCR txt: " + $t.Count)
if (Test-Path 'D:\amt\math_web_state.json') {
  $j = Get-Content 'D:\amt\math_web_state.json' -Raw -Encoding UTF8 | ConvertFrom-Json
  Write-Output ("  math_web: {0:N0} token · {1} 文件" -f $j.tokens, $j.files_done.Count)
}
