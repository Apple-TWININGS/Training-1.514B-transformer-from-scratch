$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force -Path D:\_ocr, D:\_ocr\pdf, D:\_ocr\out | Out-Null
Write-Output "dirs:"
Get-ChildItem D:\_ocr | Select-Object Name | Format-Table -AutoSize | Out-String
Write-Output "whoami: $(whoami)"
Write-Output "pwd: $(Get-Location)"
