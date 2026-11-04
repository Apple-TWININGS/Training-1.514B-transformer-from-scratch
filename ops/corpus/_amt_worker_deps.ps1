$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'
Write-Output '=== 依赖 ==='
foreach ($m in @('pyarrow', 'huggingface_hub', 'tokenizers', 'numpy')) {
  & $py -c "import $m" 2>$null
  if ($LASTEXITCODE -eq 0) { Write-Output ("  ok   " + $m) } else {
    Write-Output ("  装   " + $m)
    & $py -m pip install --quiet $m 2>&1 | Select-Object -Last 1
  }
}
& $py -c "import pyarrow, huggingface_hub, tokenizers, numpy; print('全部就绪')" 2>&1 | Select-Object -First 2

Write-Output '=== 磁盘 ==='
Get-PSDrive D | ForEach-Object { Write-Output ("  D: free {0:N1} GB" -f ($_.Free / 1GB)) }
Write-Output '=== 分词器 ==='
Write-Output ("  " + (Test-Path 'D:\from-laptop\repo\tokenizer65k\tokenizer.json'))
