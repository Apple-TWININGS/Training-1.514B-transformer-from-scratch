$ErrorActionPreference = 'Continue'
Write-Output "== queue =="
Get-Content D:\_ocr\queue.log -ErrorAction SilentlyContinue | Select-Object -Last 4
Write-Output "== vision log =="
Get-Content D:\_ocr\log_vision.txt -ErrorAction SilentlyContinue | Select-Object -Last 4
Write-Output "== cg log =="
Get-Content D:\_ocr\log_cg.txt -ErrorAction SilentlyContinue | Select-Object -Last 4
Write-Output "== out =="
Get-ChildItem D:\_ocr\out -ErrorAction SilentlyContinue | Select-Object Name,@{n='KB';e={[math]::Round($_.Length/1KB,0)}} | Format-Table -AutoSize | Out-String
Write-Output "== python 进程 =="
(Get-Process python -ErrorAction SilentlyContinue | Measure-Object).Count
