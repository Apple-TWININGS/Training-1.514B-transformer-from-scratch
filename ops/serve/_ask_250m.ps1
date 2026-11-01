$json = '{"model":"r22L","prompt":"你好，简单介绍一下你自己","n":24,"tpl":"qa"}'
[System.IO.File]::WriteAllText('D:\_b3.json', $json, (New-Object System.Text.UTF8Encoding($false)))
Write-Output ('--- 请求体 ---')
Get-Content 'D:\_b3.json' -Raw
Write-Output '--- 响应 ---'
& curl.exe -s --max-time 240 -X POST -H "content-type: application/json" --data-binary "@D:\_b3.json" http://127.0.0.1:8765/ask
