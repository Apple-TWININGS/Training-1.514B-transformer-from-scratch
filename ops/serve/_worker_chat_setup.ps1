$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'
Write-Output '=== 包状态 ==='
& $py -c "import torch; print('torch', torch.__version__)" 2>&1 | Select-Object -First 2
& $py -c "import tokenizers; print('tokenizers', tokenizers.__version__)" 2>&1 | Select-Object -First 2

Write-Output '=== 缺就装（CPU 版，约 200 MB）==='
& $py -c "import torch" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Output '  装 torch(cpu)…'
  & $py -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch 2>&1 | Select-Object -Last 2
}
& $py -c "import tokenizers" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Output '  装 tokenizers…'
  & $py -m pip install --quiet tokenizers 2>&1 | Select-Object -Last 2
}
& $py -c "import torch, tokenizers; print('OK torch', torch.__version__, '| tokenizers', tokenizers.__version__)" 2>&1 | Select-Object -First 2

Write-Output '=== 权重要在 ==='
$f = Get-ChildItem 'D:\from-laptop\checkpoints\weights' -Filter *.pt -ErrorAction SilentlyContinue
Write-Output ("  {0} 个 .pt" -f $f.Count)
Write-Output '=== 代码要在 ==='
foreach ($p in 'D:\from-laptop\_worker_chat.py','D:\from-laptop\repo\research\pretrain500.py','D:\from-laptop\repo\models\gpt.py','D:\from-laptop\repo\tokenizer65k\tokenizer.json','D:\from-laptop\repo\docs\tok32k\zh32k.json') {
  Write-Output ("  {0}  {1}" -f (Test-Path $p), $p)
}
