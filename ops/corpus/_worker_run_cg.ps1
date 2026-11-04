$ErrorActionPreference = 'Continue'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$pdf = 'D:\_ocr\pdf\计算机图形学原理及实践——C语言描述  （原书第2版）.pdf'
$log = 'D:\_ocr\log_cg.txt'
$p = Start-Process -FilePath 'python.exe' `
      -ArgumentList @('-u','D:\_ocr\_ocr_pages.py','--pdf',$pdf,'--out-dir','D:\_ocr\out','--workers','6') `
      -RedirectStandardOutput $log -RedirectStandardError 'D:\_ocr\err_cg.txt' `
      -WindowStyle Hidden -PassThru
Write-Output "cg pid=$($p.Id)"
Start-Sleep -Seconds 30
Write-Output '-- cg out --'
Get-Content $log -ErrorAction SilentlyContinue | Select-Object -Last 4
Write-Output '-- cg err --'
Get-Content 'D:\_ocr\err_cg.txt' -ErrorAction SilentlyContinue | Select-Object -Last 4
Write-Output '-- vision 进度 --'
Get-Content 'D:\_ocr\log_vision.txt' -ErrorAction SilentlyContinue | Select-Object -Last 3
