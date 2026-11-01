param([string]$Arm = 'sft250m-r19b')
$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'
#: 用文件传 body，排除 PowerShell 引号问题
$bodyFile = 'D:\_req.json'
[System.IO.File]::WriteAllText($bodyFile, ('{"arm":"' + $Arm + '"}'), (New-Object System.Text.UTF8Encoding($false)))

Write-Output ('=== 载入 ' + $Arm + ' ===')
$t0 = Get-Date
$r = & curl.exe -s --max-time 120 -X POST -H "content-type: application/json" --data-binary "@$bodyFile" http://127.0.0.1:8765/load
Write-Output ("  " + $r + ("   (" + [int]((Get-Date) - $t0).TotalSeconds + "s)"))

Write-Output '=== 对话测试 ==='
[System.IO.File]::WriteAllText($bodyFile, '{"prompt":"你好"}', (New-Object System.Text.UTF8Encoding($false)))
$t1 = Get-Date
$c = & curl.exe -s --max-time 180 -X POST -H "content-type: application/json" --data-binary "@$bodyFile" http://127.0.0.1:8765/chat
Write-Output ("  " + $c + ("   (" + [int]((Get-Date) - $t1).TotalSeconds + "s)"))

Write-Output '=== 错误日志尾 ==='
Get-Content 'D:\from-laptop\_chat.err' -Tail 6 -ErrorAction SilentlyContinue
