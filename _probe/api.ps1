param([string]$repo,[switch]$tree,[string]$path="",[switch]$carddata)
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[System.Text.Encoding]::UTF8
$u = "https://huggingface.co/api/datasets/$repo"
if($tree){
  $u = "https://huggingface.co/api/datasets/$repo/tree/main"
  if($path -ne ""){ $u = $u + "/" + $path }
  $u = $u + "?recursive=false"
}
$f = Join-Path $env:TEMP ("api_" + [guid]::NewGuid().ToString("N") + ".json")
$code = curl.exe -s -o $f -w "%{http_code}" -L $u
Write-Output "REPO=$repo  URL=$u  HTTP=$code"
$raw = Get-Content $f -Raw -Encoding UTF8
Remove-Item $f -ErrorAction SilentlyContinue
if($code -ne "200"){ Write-Output ("BODY: " + $raw); exit }
if($tree){
  $j = $raw | ConvertFrom-Json
  Write-Output "--- tree entries (type path size) ---"
  $j | ForEach-Object { "$($_.type)`t$($_.path)`t$($_.size)" }
  exit
}
$j = $raw | ConvertFrom-Json
Write-Output ("license(tags): " + (($j.tags | Where-Object { $_ -like 'license:*' }) -join ","))
Write-Output ("license(cardData): " + ($j.cardData.license -join ","))
Write-Output ("lastModified: " + $j.lastModified + "   downloads: " + $j.downloads + "   gated: " + $j.gated)
if($j.cardData.dataset_info){
  Write-Output "--- cardData.dataset_info.features RAW ---"
  $j.cardData.dataset_info.features | ConvertTo-Json -Depth 8
  Write-Output "--- cardData.dataset_info.splits RAW ---"
  $j.cardData.dataset_info.splits | ConvertTo-Json -Depth 8
}
if($j.cardData.configs){
  Write-Output "--- cardData.configs RAW ---"
  $j.cardData.configs | ConvertTo-Json -Depth 8
}
Write-Output "--- siblings (path | size bytes) ---"
$tot=0; $n=0
foreach($s in $j.siblings){ $sz=0; if($s.size){$sz=[int64]$s.size}; $tot+=$sz; $n++; Write-Output ("$($s.rfilename) | $sz") }
Write-Output "SIBLINGS_COUNT=$n  TOTAL_BYTES=$tot  TOTAL_GB=$([math]::Round($tot/1GB,3))"
