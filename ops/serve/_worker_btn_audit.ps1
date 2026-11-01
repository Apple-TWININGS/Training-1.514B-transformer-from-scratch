$html = & curl.exe -s --max-time 25 http://127.0.0.1:8765/
if (-not $html) { Write-Output '拿不到页面'; exit }
Write-Output ("页面 {0} 字节" -f $html.Length)
#: 臂按钮通常带 off/disabled 标记；数一下两种
$off = ([regex]::Matches($html, 'class="[^"]*\boff\b[^"]*"')).Count
$dis = ([regex]::Matches($html, 'disabled')).Count
Write-Output ("class 含 off: {0} · 出现 disabled: {1}" -f $off, $dis)
#: 打印几个不含 off 的按钮，看它们的 class 长什么样
$btns = [regex]::Matches($html, '<button[^>]*class="([^"]*)"[^>]*>([^<]{0,18})')
Write-Output ("按钮总数 {0}" -f $btns.Count)
$shown = 0
foreach ($b in $btns) {
  if ($shown -ge 6) { break }
  Write-Output ("  class='" + $b.Groups[1].Value + "'  text=" + $b.Groups[2].Value)
  $shown++
}
