#: 把选中的 725 本 PDF 打成一个 tar（保留相对路径），供上传到 019
$root = 'E:\BaiduNetdiskDownload\_语料_20261027'
$list = 'D:\my_projects\_dsh_gpu\_ocr_upload.txt'
$tar = 'D:\_ocr_bundle.tar'

$rels = Get-Content $list -Encoding UTF8 | Where-Object { $_.Trim() -ne '' }
Write-Output ("清单 {0} 本" -f $rels.Count)

#: 先把清单写成 tar 的 --files-from（用相对路径，工作目录设成 root）
$ff = 'D:\my_projects\_dsh_gpu\_tar_files.txt'
$rels | Set-Content -Path $ff -Encoding UTF8
Write-Output ("files-from 写出 {0}" -f $ff)

if (Test-Path $tar) { Remove-Item $tar -Force }
$sw = [Diagnostics.Stopwatch]::StartNew()
Push-Location $root
try {
  & tar -cf $tar --files-from "$ff" 2>&1 | Select-Object -First 5
} finally {
  Pop-Location
}
$sw.Stop()
if (Test-Path $tar) {
  $sz = (Get-Item $tar).Length / 1GB
  Write-Output ("打包完成: {0:N2} GB · {1:N1} 分钟" -f $sz, $sw.Elapsed.TotalMinutes)
  Write-Output ("按 3 MB/s 上传预计 {0:N0} 分钟" -f ($sz * 1024 / 3))
} else {
  Write-Output '❌ 打包失败'
}
