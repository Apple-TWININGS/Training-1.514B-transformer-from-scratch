Write-Output '=== 卷容量 ==='
Get-Volume -ErrorAction SilentlyContinue | Where-Object { $_.DriveLetter } | ForEach-Object {
  $used = $_.Size - $_.SizeRemaining
  Write-Output ("  {0}: 总 {1,7:N1} GB · 已用 {2,7:N1} GB · 剩 {3,7:N1} GB" -f `
    $_.DriveLetter, ($_.Size / 1GB), ($used / 1GB), ($_.SizeRemaining / 1GB))
}
Write-Output ''
Write-Output '=== D:\from-laptop 一级目录（前 12）==='
Get-ChildItem 'D:\from-laptop' -Directory -ErrorAction SilentlyContinue | ForEach-Object {
  $s = (Get-ChildItem $_.FullName -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
  [PSCustomObject]@{ GB = [math]::Round($s / 1GB, 1); Name = $_.Name }
} | Sort-Object GB -Descending | Select-Object -First 12 | ForEach-Object {
  Write-Output ("  {0,8:N1} GB  {1}" -f $_.GB, $_.Name)
}
Write-Output ''
Write-Output '=== 候选可搬去 C 盘的东西（按大小）==='
foreach ($p in @('D:\from-laptop\books', 'D:\from-laptop\checkpoints', 'D:\from-laptop\corpus',
                 'D:\from-laptop\corpus_repo', 'D:\from-laptop\sft', 'D:\from-laptop\repo',
                 'D:\amt', 'D:\data')) {
  if (Test-Path $p) {
    $s = (Get-ChildItem $p -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
    Write-Output ("  {0,8:N1} GB  {1}" -f ($s / 1GB), $p)
  }
}
