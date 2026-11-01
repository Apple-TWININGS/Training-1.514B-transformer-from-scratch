Write-Output '=== checkpoints 下全部 .pt ==='
$all = Get-ChildItem 'D:\from-laptop\checkpoints' -Recurse -File -Filter *.pt -ErrorAction SilentlyContinue
$s = 0
foreach ($x in $all) { $s += $x.Length }
Write-Output ("合计 {0} 个 / {1:N2} GB" -f $all.Count, ($s / 1GB))
Write-Output ''
Write-Output '=== 按前缀分组 ==='
$all | Group-Object { ($_.BaseName -split '[-_]')[0] } | Sort-Object Count -Descending |
  ForEach-Object {
    $g = $_.Group
    $sz = 0
    foreach ($x in $g) { $sz += $x.Length }
    Write-Output ("  {0,-14} {1,3} 个 · {2,6:N2} GB" -f $_.Name, $_.Count, ($sz / 1GB))
  }
Write-Output ''
Write-Output '=== 全部文件名 ==='
$all | Sort-Object Name | ForEach-Object { Write-Output ("  {0,6:N2} GB  {1}" -f ($_.Length / 1GB), $_.BaseName) }
