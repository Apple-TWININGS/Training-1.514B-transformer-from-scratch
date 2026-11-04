#: 本机 OCR 启动器（由计划任务调用，脱离 pwsh 会话的 job object，不会被连带杀掉）
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\wangx37\AppData\Local\Python\bin\python.exe'
$repo = 'D:\my_projects\Training-a-transformer-from-scratch'
$log = 'D:\my_projects\_dsh_gpu\_ocr_laptop.log'

function Say($m) {
  $line = (Get-Date -Format 'HH:mm:ss') + '  ' + $m
  Add-Content -Path $log -Value $line -Encoding utf8
}

Say '=== 启动器开始 ==='
#: 先清掉旧的 OCR 进程
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -match '_ocr_shard') { try { Stop-Process -Id $_.Id -Force } catch {} }
}
Start-Sleep -Seconds 2

$started = 0
foreach ($k in 4..15) {
  try {
    Start-Process -FilePath $py `
      -ArgumentList (Join-Path $repo 'ops\corpus\_ocr_shard2.py'), '--root',
                    'E:\BaiduNetdiskDownload\_语料_20261027', '--shard', "$k", '--of', '16' `
      -WorkingDirectory $repo -WindowStyle Hidden `
      -RedirectStandardOutput "D:\my_projects\_dsh_gpu\_o$k.out" `
      -RedirectStandardError "D:\my_projects\_dsh_gpu\_o$k.err" -ErrorAction Stop | Out-Null
    $started++
  } catch {
    Say ("  shard $k 启动失败: " + $_.Exception.Message)
  }
}
Say ("已启动 $started / 12 个分片")
Start-Sleep -Seconds 20
$n = 0
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -match '_ocr_shard') { $n++ }
}
Say ("20 秒后存活 $n 个")
Say '=== 启动器结束（进程已在后台独立运行）==='
