$ErrorActionPreference = 'Continue'
# 后台起 OCR 队列（不占用 ssh 会话）：两本大书顺序跑
$log = 'D:\_ocr\queue.log'
$p = Start-Process -FilePath 'powershell.exe' `
      -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File','D:\_ocr\_start_all.ps1') `
      -RedirectStandardOutput $log -RedirectStandardError 'D:\_ocr\queue.err' `
      -WindowStyle Hidden -PassThru
Write-Output "queue pid=$($p.Id) log=$log"
Start-Sleep -Seconds 5
Get-Content $log -ErrorAction SilentlyContinue | Select-Object -Last 5
