Write-Output '=== 所有 python 进程（看谁在跑 OCR）==='
Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | ForEach-Object {
  $cl = [string]$_.CommandLine
  $tag = '其它'
  if ($cl -match '_ocr') { $tag = 'OCR' }
  elseif ($cl -match '_amt_get') { $tag = 'math_web 入库' }
  elseif ($cl -match 'webchat') { $tag = '对话页' }
  $short = $cl
  if ($short.Length -gt 100) { $short = $short.Substring(0, 100) }
  Write-Output ("  [{0,-14}] pid={1}  {2}" -f $tag, $_.ProcessId, $short)
}
Write-Output ''
Write-Output '=== OCR 产出 ==='
$t = Get-ChildItem 'D:\from-laptop\books\_txt_ocr' -Filter *.txt -ErrorAction SilentlyContinue
Write-Output ("  txt: " + $t.Count)
Write-Output ''
Write-Output '=== 桌面快捷方式 ==='
$d = [Environment]::GetFolderPath('Desktop')
Get-ChildItem $d -Filter '*.lnk' -ErrorAction SilentlyContinue | ForEach-Object { Write-Output ("  " + $_.Name) }
