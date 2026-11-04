$ErrorActionPreference = 'Continue'
Write-Output "== python 进程 =="
Get-Process python -ErrorAction SilentlyContinue |
  Select-Object Id,@{n='CPU_s';e={[math]::Round($_.CPU,0)}},@{n='RAM_MB';e={[math]::Round($_.WorkingSet64/1MB)}} |
  Format-Table -AutoSize | Out-String
Write-Output "== 内存 =="
$os = Get-CimInstance Win32_OperatingSystem
"可用 {0:N1} GB / 共 {1:N1} GB" -f ($os.FreePhysicalMemory/1MB), ($os.TotalVisibleMemorySize/1MB)
Write-Output "== vision out 尾 =="
Get-Content 'D:\_ocr\log_vision.txt' -ErrorAction SilentlyContinue | Select-Object -Last 6
Write-Output "== vision err 尾 =="
Get-Content 'D:\_ocr\err_vision.txt' -ErrorAction SilentlyContinue | Select-Object -Last 6
Write-Output "== out 目录 =="
Get-ChildItem 'D:\_ocr\out' -ErrorAction SilentlyContinue | Select-Object Name,@{n='KB';e={[math]::Round($_.Length/1KB,0)}} | Format-Table -AutoSize | Out-String
Write-Output "== 重命名图形学 PDF 为 cg.pdf =="
$cg = Get-ChildItem 'D:\_ocr\pdf' -Filter '*图形学*' -ErrorAction SilentlyContinue | Select-Object -First 1
if ($cg -and $cg.Name -ne 'cg.pdf') { Move-Item $cg.FullName 'D:\_ocr\pdf\cg.pdf' -Force; Write-Output "renamed -> cg.pdf" }
Get-ChildItem 'D:\_ocr\pdf' | Select-Object Name,@{n='MB';e={[math]::Round($_.Length/1MB,0)}} | Format-Table -AutoSize | Out-String
