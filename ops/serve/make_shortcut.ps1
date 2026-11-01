#: 在桌面创建「小模型对话」快捷方式，并在开始菜单也放一份。可重复执行。
$ErrorActionPreference = 'Stop'
$repo = 'D:\my_projects\Training-a-transformer-from-scratch'
$cmd = Join-Path $repo 'ops\serve\启动对话页.cmd'
if (-not (Test-Path $cmd)) { throw "找不到 $cmd" }

$desktop = [Environment]::GetFolderPath('Desktop')
$startmenu = Join-Path ([Environment]::GetFolderPath('Programs')) '小模型对话.lnk'
$ws = New-Object -ComObject WScript.Shell

foreach ($target in @((Join-Path $desktop '小模型对话.lnk'), $startmenu)) {
  $lnk = $ws.CreateShortcut($target)
  $lnk.TargetPath = $cmd
  $lnk.WorkingDirectory = Split-Path $cmd
  $lnk.Description = '一键启动 88 臂小模型对话页（127.0.0.1:8765）'
  $lnk.IconLocation = "$env:SystemRoot\System32\SHELL32.dll,14"
  $lnk.Save()
  Write-Output ("已创建 " + $target)
}
