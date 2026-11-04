$ErrorActionPreference = 'Continue'
Write-Output "== host =="
hostname
Write-Output "== cpu/ram =="
(Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)
Write-Output "== python =="
$cands = @('C:\Users\YAGAMIGSK\AppData\Local\Python\bin\python.exe',
           'C:\ProgramData\miniconda3\python.exe',
           'C:\Users\YAGAMIGSK\miniconda3\python.exe',
           'python')
foreach ($p in $cands) {
  $cmd = Get-Command $p -ErrorAction SilentlyContinue
  if ($cmd) { Write-Output "found: $($cmd.Source)" }
}
Write-Output "== 依赖 =="
foreach ($p in $cands) {
  $cmd = Get-Command $p -ErrorAction SilentlyContinue
  if ($cmd) {
    & $cmd.Source -c "import sys; print('py', sys.version.split()[0]);
mods=[]
for m in ('rapidocr_onnxruntime','pymupdf','numpy','onnxruntime'):
    try:
        __import__(m); mods.append(m)
    except Exception: pass
print('有:', mods)" 2>&1 | Select-Object -First 4
    break
  }
}
Write-Output "== 盘 =="
Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Free -gt 1GB } | Select-Object Name,@{n='FreeGB';e={[math]::Round($_.Free/1GB,1)}} | Format-Table -AutoSize | Out-String
