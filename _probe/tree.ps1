param([string]$repo,[string]$path="")
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[System.Text.Encoding]::UTF8
$base = "https://huggingface.co/api/datasets/$repo/tree/main"
if($path -ne ""){ $base = $base + "/" + $path }
$url = $base + "?recursive=true&expand=true"
$f = Join-Path $env:TEMP ("tr_" + [guid]::NewGuid().ToString("N") + ".json")
$code = curl.exe -s -o $f -w "%{http_code}" -L $url
Write-Output "REPO=$repo PATH='$path' URL=$url HTTP=$code"
$raw = Get-Content $f -Raw -Encoding UTF8
Remove-Item $f -ErrorAction SilentlyContinue
if($code -ne "200"){ Write-Output ("BODY: " + $raw); exit }
$j = $raw | ConvertFrom-Json
$files = $j | Where-Object { $_.type -eq 'file' }
$tot=0
foreach($x in $files){ if($x.size){ $tot += [int64]$x.size } }
Write-Output "--- entries ---"
foreach($x in $j){ Write-Output ("$($x.type)`t$($x.path)`t$(if($x.size){$x.size}else{'-'})") }
Write-Output ("FILES_COUNT=" + $files.Count + "  TOTAL_BYTES=" + $tot + "  TOTAL_GB=" + [math]::Round($tot/1GB,4))
$pq = $files | Where-Object { $_.path -like '*.parquet' }
$pt=0; foreach($x in $pq){ $pt += [int64]$x.size }
Write-Output ("PARQUET_COUNT=" + $pq.Count + "  PARQUET_BYTES=" + $pt + "  PARQUET_GB=" + [math]::Round($pt/1GB,4))
if($pq.Count -gt 0){ Write-Output ("MAX_SINGLE_PARQUET_BYTES=" + ([int64](($pq | Measure-Object -Property size -Maximum).Maximum)) + "  = " + [math]::Round(([int64](($pq | Measure-Object -Property size -Maximum).Maximum))/1GB,4) + " GB") }
