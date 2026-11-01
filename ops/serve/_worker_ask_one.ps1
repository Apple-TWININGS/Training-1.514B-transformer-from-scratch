param([string]$Arm = 'M500L_S12', [int]$N = 32)
$body = '{"model":"' + $Arm + '","prompt":"用一句话解释什么是梯度下降","n":' + $N + ',"tpl":"qa"}'
[System.IO.File]::WriteAllText('D:\_b.json', $body, (New-Object System.Text.UTF8Encoding($false)))
Write-Output ("=== /ask " + $Arm + " n=" + $N + " ===")
$t0 = Get-Date
$r = & curl.exe -s --max-time 400 -X POST -H "content-type: application/json" --data-binary "@D:\_b.json" http://127.0.0.1:8765/ask
$sec = [int]((Get-Date) - $t0).TotalSeconds
Write-Output ("用时 " + $sec + "s")
Write-Output $r
