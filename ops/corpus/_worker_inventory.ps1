#: worker 上的 v21 候选盘点：math_web 入库进度 + 磁盘
Write-Output '=== math_web state ==='
$sp = 'D:\amt\math_web_state.json'
if (Test-Path $sp) {
    Get-Content $sp -Raw
} else {
    Write-Output '  (无 state 文件)'
}
Write-Output ''
Write-Output '=== math_web bins ==='
$bd = 'D:\amt\bins\math_web'
if (Test-Path $bd) {
    $f = Get-ChildItem $bd -File
    $sum = ($f | Measure-Object Length -Sum).Sum
    Write-Output ('  {0} 片 · {1:N2} GB' -f $f.Count, ($sum / 1GB))
    $f | Select-Object -First 6 | ForEach-Object {
        Write-Output ('    {0,10:N2} MB  {1}' -f ($_.Length / 1MB), $_.Name)
    }
} else {
    Write-Output '  (无 bins 目录)'
}
Write-Output ''
Write-Output '=== 其它入库目录 ==='
foreach ($d in 'D:\amt', 'D:\from-laptop\books\_txt_ocr') {
    if (Test-Path $d) {
        $x = Get-ChildItem $d -Recurse -File -ErrorAction SilentlyContinue
        Write-Output ('  {0,-40} {1} 文件 · {2:N2} GB' -f $d, $x.Count, (($x | Measure-Object Length -Sum).Sum / 1GB))
    }
}
Write-Output ''
Write-Output '=== 磁盘 ==='
Get-PSDrive C, D | ForEach-Object {
    Write-Output ('  {0}: 剩 {1:N1} GB / 共 {2:N1} GB' -f $_.Name, ($_.Free / 1GB), (($_.Used + $_.Free) / 1GB))
}
Write-Output ''
Write-Output '=== 在跑的 python ==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
    Write-Output ('  pid {0} · {1:N0} MB' -f $_.Id, ($_.WorkingSet / 1MB))
}
