param([string]$url,[int]$bytes=200000,[int]$lines=3,[int]$clen=400)
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[System.Text.Encoding]::UTF8
$tmp = Join-Path $env:TEMP ("gz_" + [guid]::NewGuid().ToString("N") + ".bin")
curl.exe -s -L -r "0-$bytes" -o $tmp $url
Write-Output ("URL=" + $url)
Write-Output ("downloaded bytes=" + (Get-Item $tmp).Length)
$fs = [System.IO.File]::OpenRead($tmp)
$ms = New-Object System.IO.MemoryStream
$gz = New-Object System.IO.Compression.GzipStream($fs, [System.IO.Compression.CompressionMode]::Decompress)
$buf = New-Object byte[] 65536
try{ while(($n = $gz.Read($buf,0,$buf.Length)) -gt 0){ $ms.Write($buf,0,$n); if($ms.Length -gt 500000){break} } }catch{ Write-Output ("GZERR: " + $_.Exception.Message) }
$gz.Dispose(); $fs.Dispose()
$txt = [System.Text.Encoding]::UTF8.GetString($ms.ToArray())
Write-Output ("decompressed bytes=" + $txt.Length)
$arr = $txt -split "`n"
$i=0
foreach($l in $arr){
  if($i -ge $lines){break}
  if($l.Trim().Length -eq 0){continue}
  $s=$l.Trim()
  if($s.Length -gt $clen){ $s = $s.Substring(0,$clen) + " <TRUNC line_len=$($l.Trim().Length)>" } else { $s = $s + " <line_len=$($l.Trim().Length)>" }
  Write-Output "LINE $i : $s"
  $i++
}
Remove-Item $tmp -ErrorAction SilentlyContinue
