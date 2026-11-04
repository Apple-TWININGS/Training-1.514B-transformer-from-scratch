$ErrorActionPreference = 'Continue'
# worker 上后台顺序扫两本大书（计算机视觉 457 页、计算机图形学 946 页），日志落 D:\_ocr\
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'

$jobs = @(
  @{ pdf = 'D:\_ocr\pdf\计算机视觉.pdf';                         log = 'D:\_ocr\log_vision.txt' },
  @{ pdf = 'D:\_ocr\pdf\计算机图形学原理及实践——C语言描述  （原书第2版）.pdf'; log = 'D:\_ocr\log_cg.txt' }
)
$runner = @'
param($pdf, $log)
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
python -u D:\_ocr\_ocr_pages.py --pdf $pdf --out-dir D:\_ocr\out --workers 8 *> $log
'@
$runnerPath = 'D:\_ocr\_one.ps1'
$runner | Out-File -FilePath $runnerPath -Encoding UTF8

foreach ($j in $jobs) {
  if (-not (Test-Path $j.pdf)) { Write-Output "缺 $($j.pdf)，跳过"; continue }
  $p = Start-Process -FilePath 'powershell.exe' `
        -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',$runnerPath,'-pdf',$j.pdf,'-log',$j.log) `
        -WindowStyle Hidden -PassThru
  Write-Output "started $($j.pdf) pid=$($p.Id) log=$($j.log)"
  # 顺序跑：等这本结束再起下一本
  $p.WaitForExit()
  Write-Output "done $($j.pdf) exit=$($p.ExitCode)"
}
Write-Output 'ALL DONE'
