#: worker 一键引导：起 OCR 分片 + 起对话页 + 建桌面快捷方式（可重复执行）
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe'
$repo = 'D:\from-laptop'

Write-Output '=== ① 起 OCR（4 分片，--of 16 与本机对齐）==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -match '_ocr_shard') { Stop-Process -Id $_.Id -Force }
}
Start-Sleep -Seconds 2
foreach ($k in 0..3) {
  Start-Process -FilePath $py `
    -ArgumentList 'D:\_ocr_shard2.py', '--root', 'D:\from-laptop\books', '--shard', "$k", '--of', '16' `
    -WindowStyle Hidden `
    -RedirectStandardOutput "D:\_ocr$k.out" -RedirectStandardError "D:\_ocr$k.err" | Out-Null
}
Write-Output '  已启动 4 个'

Write-Output '=== ② 起对话页 ==='
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $_.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -match 'webchat') { Stop-Process -Id $_.Id -Force }
}
Start-Sleep -Seconds 2
Start-Process -FilePath $py -ArgumentList "$repo\webchat.py" -WorkingDirectory $repo `
  -WindowStyle Hidden -RedirectStandardOutput "$repo\_web.out" -RedirectStandardError "$repo\_web.err" | Out-Null
Start-Sleep -Seconds 20
$code = & curl.exe -s -o NUL -w "%{http_code}" --max-time 10 http://127.0.0.1:8765/
Write-Output ("  对话页 HTTP=" + $code)

Write-Output '=== ③ 桌面快捷方式 ==='
$launcher = Join-Path $repo '启动小模型对话.cmd'
$cmd = @"
@echo off
chcp 65001 >nul
cd /d $repo
start "" /min "$py" webchat.py
timeout /t 12 >nul
start "" http://127.0.0.1:8765/
"@
[System.IO.File]::WriteAllText($launcher, $cmd, (New-Object System.Text.UTF8Encoding($false)))
Write-Output ("  启动器: " + $launcher)

$desktop = [Environment]::GetFolderPath('Desktop')
$lnkPath = Join-Path $desktop '小模型对话.lnk'
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut($lnkPath)
$lnk.TargetPath = $launcher
$lnk.WorkingDirectory = $repo
$lnk.Description = '一键启动 88 臂小模型对话页（127.0.0.1:8765）'
$lnk.IconLocation = "$env:SystemRoot\System32\SHELL32.dll,14"
$lnk.Save()
Write-Output ("  桌面快捷方式: " + $lnkPath + "  存在=" + (Test-Path $lnkPath))

Write-Output '=== ④ 状态 ==='
$p = Get-Process python -ErrorAction SilentlyContinue
$ocr = 0
foreach ($x in $p) {
  $c = (Get-CimInstance Win32_Process -Filter ("ProcessId=" + $x.Id) -ErrorAction SilentlyContinue).CommandLine
  if ($c -match '_ocr_shard') { $ocr++ }
}
Write-Output ("  python 进程 " + $p.Count + " 个（其中 OCR " + $ocr + " 个）")
