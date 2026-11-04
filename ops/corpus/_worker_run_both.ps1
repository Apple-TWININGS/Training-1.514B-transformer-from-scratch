$ErrorActionPreference = 'Continue'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'

# 两本并行，各 7 进程（16 核，留 2 核给系统/磁盘）
$a = Start-Process -FilePath 'python.exe' `
  -ArgumentList @('-u','D:\_ocr\_ocr_pages.py','--pdf','D:\_ocr\pdf\计算机视觉.pdf','--out-dir','D:\_ocr\out','--workers','7') `
  -RedirectStandardOutput 'D:\_ocr\log_vision.txt' -RedirectStandardError 'D:\_ocr\err_vision.txt' `
  -WindowStyle Hidden -PassThru
$b = Start-Process -FilePath 'python.exe' `
  -ArgumentList @('-u','D:\_ocr\_ocr_pages.py','--pdf','D:\_ocr\pdf\cg.pdf','--out-dir','D:\_ocr\out','--workers','7') `
  -RedirectStandardOutput 'D:\_ocr\log_cg.txt' -RedirectStandardError 'D:\_ocr\err_cg.txt' `
  -WindowStyle Hidden -PassThru
Write-Output "vision pid=$($a.Id)  cg pid=$($b.Id)"
Start-Sleep -Seconds 90
Write-Output '-- vision --'
Get-Content 'D:\_ocr\log_vision.txt' -ErrorAction SilentlyContinue | Select-Object -Last 4
Write-Output '-- cg --'
Get-Content 'D:\_ocr\log_cg.txt' -ErrorAction SilentlyContinue | Select-Object -Last 4
Write-Output '-- python 进程数 --'
(Get-Process python -ErrorAction SilentlyContinue | Measure-Object).Count
Write-Output '-- err --'
Get-Content 'D:\_ocr\err_vision.txt','D:\_ocr\err_cg.txt' -ErrorAction SilentlyContinue | Select-Object -Last 4
