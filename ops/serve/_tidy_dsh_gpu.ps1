#: 整理 _dsh_gpu：核心工具留下，历史一次性脚本归档到仓库外，日志删除
$ErrorActionPreference = 'Stop'
$src = 'D:\my_projects\_dsh_gpu'
$arch = 'D:\_dsh_gpu_archive'
$keep = @('ssh_run.py', 'webchat.py', '_serve_lan.py',
          'gpu.env.worker', 'gpu.env.b1b', 'gpu.env.nma1b',
          'gpu.env.new1', 'gpu.env.049', 'gpu.env')
New-Item -ItemType Directory -Force -Path $arch | Out-Null

$all = Get-ChildItem $src -File
$logs = $all | Where-Object { $_.Extension -in '.log', '.out', '.err' }
$keepFiles = $all | Where-Object { $keep -contains $_.Name }
$rest = $all | Where-Object { $keep -notcontains $_.Name -and $_.Extension -notin '.log', '.out', '.err' }

Write-Output ("整理前：{0} 个文件" -f $all.Count)
Write-Output ("  保留核心 : {0} 个" -f $keepFiles.Count)
Write-Output ("  归档     : {0} 个 / {1:N1} MB" -f $rest.Count, (($rest | Measure-Object Length -Sum).Sum / 1MB))
Write-Output ("  删除日志 : {0} 个" -f $logs.Count)

foreach ($f in $logs) { Remove-Item $f.FullName -Force -ErrorAction SilentlyContinue }
$moved = 0
foreach ($f in $rest) {
  $dst = Join-Path $arch $f.Name
  if (Test-Path $dst) { $dst = Join-Path $arch ("dup_" + [guid]::NewGuid().ToString('N').Substring(0, 8) + "_" + $f.Name) }
  try { Move-Item $f.FullName $dst -Force; $moved++ } catch { Write-Output ("  ⚠️ 移动失败: " + $f.Name) }
}

Write-Output ("`n完成：归档 {0} 个 → {1}" -f $moved, $arch)
$left = Get-ChildItem $src -File
Write-Output ("_dsh_gpu 现在剩 {0} 个文件：" -f $left.Count)
$left | ForEach-Object { Write-Output ("   " + $_.Name) }
Write-Output '=== 子目录（保留）==='
Get-ChildItem $src -Directory | ForEach-Object { Write-Output ("   " + $_.Name + "/") }
