$ErrorActionPreference = 'Continue'
# worker 上跑 OCR：限制 BLAS 线程数（否则多进程一起开线程会 OpenBLAS memory allocation failed）
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'

$pdf = $args[0]
$out = $args[1]
$wk = if ($args.Count -gt 2) { $args[2] } else { '8' }
Write-Output "pdf=$pdf out=$out workers=$wk"
python -u D:\_ocr\_ocr_pages.py --pdf $pdf --out-dir $out --workers $wk
Write-Output "exit=$LASTEXITCODE"
