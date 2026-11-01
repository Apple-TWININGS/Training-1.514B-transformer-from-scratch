$ErrorActionPreference = "Continue"
$py = "D:\\my_projects\\Training-a-transformer-from-scratch\\.venv\\Scripts\\python.exe"
$wd = "D:\\my_projects\\Training-a-transformer-from-scratch"
Set-Location $wd
while ($true) {
  $ts = Get-Date -Format "MM-dd HH:mm"
  $out = & $py -X utf8 "ops\night_watch.py" --quiet 2>&1
  Add-Content -Path "docs\gpu-training\logs\night_hourly.log" -Value "[$ts] $out" -Encoding utf8
  Start-Sleep -Seconds 3600
}
