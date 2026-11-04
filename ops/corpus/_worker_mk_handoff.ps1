$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force -Path 'D:\_ocr\handoff' | Out-Null
New-Item -ItemType Directory -Force -Path 'D:\_ocr\handoff\out' | Out-Null
New-Item -ItemType Directory -Force -Path 'D:\_ocr\handoff\claimed' | Out-Null
Write-Output 'DIRS OK'
Get-ChildItem 'D:\_ocr' | Select-Object Name | Format-Table -AutoSize | Out-String
