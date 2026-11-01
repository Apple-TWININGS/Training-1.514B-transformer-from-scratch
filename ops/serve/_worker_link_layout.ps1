#: 按页面期望的目录布局给权重建硬链接（同盘硬链零字节，失败才复制）
$root = 'D:\from-laptop\checkpoints'
$subs = @{
  'm500l'        = Join-Path $root 'm500l'
  'n336'         = Join-Path $root 'n336'
  'sft250m'      = Join-Path $root '_sft250m'
  'sft250m_less' = Join-Path $root '_sft250m\lesson'
}
foreach ($d in $subs.Values) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

function Sub-Of([string]$name) {
  if ($name -match '^M500L') { return 'm500l' }
  if ($name -match '^N336')  { return 'n336' }
  if ($name -match '^L[1-9]$') { return 'sft250m_less' }
  return 'sft250m'
}

$all = Get-ChildItem $root -Recurse -File -Filter *.pt -ErrorAction SilentlyContinue
Write-Output ("扫到 {0} 个 .pt" -f $all.Count)
$made = 0
$skip = 0
foreach ($f in $all) {
  $which = Sub-Of $f.BaseName
  $dst = Join-Path $subs[$which] $f.Name
  if (Test-Path $dst) { $skip++; continue }
  try {
    New-Item -ItemType HardLink -Path $dst -Target $f.FullName -ErrorAction Stop | Out-Null
    $made++
  } catch {
    try { Copy-Item $f.FullName $dst -Force; $made++ } catch { Write-Output ("  ❌ " + $f.Name) }
  }
}
Write-Output ("新建硬链 {0} · 已存在 {1}" -f $made, $skip)
Write-Output '=== 各子目录 ==='
foreach ($k in $subs.Keys) {
  $n = (Get-ChildItem $subs[$k] -File -Filter *.pt -ErrorAction SilentlyContinue).Count
  Write-Output ("  {0,-14} {1,3} 个" -f $k, $n)
}
Write-Output '=== 抽查 M500L_S12 ==='
foreach ($p in @(
  (Join-Path $root 'm500l\M500L_S12.pt'),
  (Join-Path $root 'n336\N336S6.pt'),
  (Join-Path $root '_sft250m\r19b.pt'),
  (Join-Path $root '_sft250m\sft250m-r19b.pt')
)) { Write-Output ("  {0}  {1}" -f (Test-Path $p), $p) }
