param([Parameter(Mandatory=$true)][string]$Q, [int]$Limit = 20, [string]$Filter = "")
$url = "https://huggingface.co/api/datasets?search=$([uri]::EscapeDataString($Q))&limit=$Limit&sort=downloads&direction=-1"
if ($Filter) { $url += "&filter=$([uri]::EscapeDataString($Filter))" }
$j = curl.exe -s -m 60 $url | ConvertFrom-Json
Write-Host "### $Q  (filter=$Filter)"
$j | ForEach-Object { "{0,8}  {1}" -f $_.downloads, $_.id }
