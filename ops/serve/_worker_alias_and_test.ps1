#: 给带前缀的权重再补一个「去前缀」的别名（硬链），页面按 r19b / xlv5 这类短名找
$root = 'D:\from-laptop\checkpoints\_sft250m'
$made = 0
Get-ChildItem $root -File -Filter *.pt -ErrorAction SilentlyContinue | ForEach-Object {
  $base = $_.BaseName
  $alias = $base -replace '^(sft250m-|sftXL-)', ''
  if ($alias -ne $base) {
    $dst = Join-Path $root ($alias + '.pt')
    if (-not (Test-Path $dst)) {
      try { New-Item -ItemType HardLink -Path $dst -Target $_.FullName -ErrorAction Stop | Out-Null; $made++ }
      catch { try { Copy-Item $_.FullName $dst -Force; $made++ } catch {} }
    }
  }
}
Write-Output ("补别名 $made 个")
Write-Output '=== 重启页面并测试 ==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -and $c -match 'webchat') { Stop-Process -Id $_.Id -Force }
}
Start-Sleep -Seconds 2
$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'
$p = Start-Process -FilePath $py -ArgumentList 'D:\from-laptop\webchat.py' -WorkingDirectory 'D:\from-laptop' `
      -WindowStyle Hidden -RedirectStandardOutput 'D:\from-laptop\_web.out' -RedirectStandardError 'D:\from-laptop\_web.err' -PassThru
Write-Output ("页面 pid=" + $p.Id)
Start-Sleep -Seconds 30

$body = '{"model":"M500L_S12","prompt":"用一句话解释什么是梯度下降","n":32,"tpl":"qa"}'
[System.IO.File]::WriteAllText('D:\_b.json', $body, (New-Object System.Text.UTF8Encoding($false)))
$t0 = Get-Date
$r = & curl.exe -s --max-time 300 -X POST -H "content-type: application/json" --data-binary "@D:\_b.json" http://127.0.0.1:8765/ask
Write-Output ("/ask 用时 " + [int]((Get-Date) - $t0).TotalSeconds + "s")
Write-Output $r
