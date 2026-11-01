Write-Output '=== 含 KV cache 相关代码的文件 ==='
$hits = Get-ChildItem 'D:\from-laptop' -Recurse -File -Include *.py -ErrorAction SilentlyContinue |
  Select-String -Pattern 'kv_cache|use_cache|past_kv|kvcache|KV cache' -List -ErrorAction SilentlyContinue
$hits | Select-Object -First 12 | ForEach-Object {
  Write-Output ("  " + $_.Path.Replace('D:\from-laptop\', ''))
}
Write-Output ''
Write-Output '=== 最近修改的 py 文件（前 8）==='
Get-ChildItem 'D:\from-laptop' -Recurse -File -Include *.py -ErrorAction SilentlyContinue |
  Sort-Object LastWriteTime -Descending | Select-Object -First 8 |
  ForEach-Object { Write-Output ("  " + $_.LastWriteTime.ToString('MM-dd HH:mm') + "  " + $_.FullName.Replace('D:\from-laptop\', '')) }
