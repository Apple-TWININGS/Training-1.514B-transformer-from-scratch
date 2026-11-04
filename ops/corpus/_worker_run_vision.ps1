$ErrorActionPreference = 'Continue'
Write-Output "cores: $((Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors)"
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$pdf = 'D:\_ocr\pdf\计算机视觉.pdf'
$log = 'D:\_ocr\log_vision.txt'
$p = Start-Process -FilePath 'python.exe' `
      -ArgumentList @('-u','D:\_ocr\_ocr_pages.py','--pdf',$pdf,'--out-dir','D:\_ocr\out','--workers','8') `
      -RedirectStandardOutput $log -RedirectStandardError 'D:\_ocr\err_vision.txt' `
      -WindowStyle Hidden -PassThru
Write-Output "vision pid=$($p.Id)"
Start-Sleep -Seconds 40
Write-Output '-- out --'
Get-Content $log -ErrorAction SilentlyContinue | Select-Object -Last 5
Write-Output '-- err --'
Get-Content 'D:\_ocr\err_vision.txt' -ErrorAction SilentlyContinue | Select-Object -Last 5
