$json = '{"model":"r22L","prompt":"37+58 等于多少？","n":32,"tpl":"qa"}'
[System.IO.File]::WriteAllText('D:\my_projects\_dsh_gpu\_ab.json', $json, (New-Object System.Text.UTF8Encoding($false)))
foreach ($ep in @('http://127.0.0.1:8765/ask')) {
  Write-Output ("=== 本机 " + $ep + " ===")
  & curl.exe -s --max-time 240 -X POST -H "content-type: application/json" --data-binary "@D:\my_projects\_dsh_gpu\_ab.json" $ep
  Write-Output ''
}
