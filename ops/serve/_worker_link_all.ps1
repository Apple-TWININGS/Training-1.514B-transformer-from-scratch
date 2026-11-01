#: 把每个 .pt 硬链到页面可能查找的所有根目录下（同盘硬链 = 0 字节）
$root = 'D:\from-laptop\checkpoints'
$targets = @(
  $root,
  (Join-Path $root '_sft250m'),
  (Join-Path $root '_sft250m\lesson'),
  (Join-Path $root 'm500l'),
  (Join-Path $root 'n336'),
  (Join-Path $root 'm500')
)
foreach ($d in $targets) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

$all = Get-ChildItem $root -Recurse -File -Filter *.pt -ErrorAction SilentlyContinue
Write-Output ("源文件 {0} 个" -f $all.Count)

$made = 0
$fail = 0
foreach ($f in $all) {
  #: 原名 + 去前缀别名（r19b / xlv5 这种短名）
  $names = @($f.Name)
  $alias = ($f.BaseName -replace '^(sft250m-|sftXL-)', '') + '.pt'
  if ($alias -ne $f.Name) { $names += $alias }

  foreach ($d in $targets) {
    foreach ($n in $names) {
      $dst = Join-Path $d $n
      if (Test-Path $dst) { continue }
      try {
        New-Item -ItemType HardLink -Path $dst -Target $f.FullName -ErrorAction Stop | Out-Null
        $made++
      } catch { $fail++ }
    }
  }
}
Write-Output ("新建硬链 {0} · 失败 {1}" -f $made, $fail)
Write-Output '=== 各根目录下的 .pt 数 ==='
foreach ($d in $targets) {
  $n = (Get-ChildItem $d -File -Filter *.pt -ErrorAction SilentlyContinue).Count
  Write-Output ("  {0,-32} {1,3}" -f $d.Replace($root, '.'), $n)
}
Write-Output '=== 整体占用（硬链不额外占空间）==='
Get-PSDrive D | ForEach-Object { Write-Output ("  D: free {0:N1} GB" -f ($_.Free / 1GB)) }
