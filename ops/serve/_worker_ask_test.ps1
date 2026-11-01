$body = '{"model":"N336S4","prompt":"用一句话解释什么是梯度下降","n":64,"tpl":"qa"}'
[System.IO.File]::WriteAllText('D:\_ask.json', $body, (New-Object System.Text.UTF8Encoding($false)))
$t0 = Get-Date
$r = & curl.exe -s --max-time 240 -X POST -H "content-type: application/json" --data-binary "@D:\_ask.json" http://127.0.0.1:8765/ask
$sec = [int]((Get-Date) - $t0).TotalSeconds
if ($r) {
  $j = $r | ConvertFrom-Json
  Write-Output ("耗时 " + $sec + "s · model=" + $j.model + " · tokens=" + $j.n_tokens)
  Write-Output ("回答：" + $j.text)
} else {
  Write-Output ("无响应（" + $sec + "s）")
  Get-Content 'D:\from-laptop\_web.err' -Tail 8 -ErrorAction SilentlyContinue
}
