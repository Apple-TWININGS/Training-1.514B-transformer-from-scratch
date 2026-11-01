param([string]$dataset,[string]$config,[string]$split="train",[int]$nrows=2,[int]$clen=300)
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[System.Text.Encoding]::UTF8
$f = Join-Path $env:TEMP ("fr_" + [guid]::NewGuid().ToString("N") + ".json")
$u = "https://datasets-server.huggingface.co/first-rows?dataset=" + [uri]::EscapeDataString($dataset) + "&config=" + [uri]::EscapeDataString($config) + "&split=" + [uri]::EscapeDataString($split)
Write-Output "URL: $u"
$code = curl.exe -s -o $f -w "%{http_code}" $u
Write-Output "HTTP=$code"
$raw = Get-Content $f -Raw -Encoding UTF8
Remove-Item $f -ErrorAction SilentlyContinue
if($code -ne "200"){ Write-Output ("BODY: " + $raw.Substring(0,[Math]::Min(600,$raw.Length))); exit }
$j = $raw | ConvertFrom-Json
Write-Output ("FEATURES: " + (($j.features | ForEach-Object { $t = $_.type; if($t.dtype){ $t.dtype } elseif($t.feature){ "list<" + $t.feature.dtype + ">" } else { ($t | ConvertTo-Json -Compress -Depth 4) } }) -join " | "))
Write-Output ("feature_names: " + (($j.features | ForEach-Object { $_.name }) -join ", "))
Write-Output ("truncated: " + $j.truncated)
$i=0
foreach($row in $j.rows){
  if($i -ge $nrows){break}
  Write-Output "----- ROW idx=$($row.row_idx) -----"
  foreach($p in $row.row.PSObject.Properties){
    $v = $p.Value
    if($null -eq $v){ Write-Output "[$($p.Name)] <null>"; continue }
    if($v -is [System.Array]){
      Write-Output "[$($p.Name)] <ARRAY len=$($v.Count)>"
      $k=0
      foreach($item in $v){
        if($k -ge 4){ Write-Output "   ...(+$($v.Count-4) more)"; break }
        $s = "$item"
        if($s.Length -gt $clen){ $s = $s.Substring(0,$clen) + " <TRUNC total=$($s.Length)>" } else { $s = $s + " <len=$($s.Length)>" }
        Write-Output "   [$k] $s"
        $k++
      }
    } else {
      $s = "$v"
      if($s.Length -gt $clen){ $s = $s.Substring(0,$clen) + " <TRUNC total=$($s.Length)>" } else { $s = $s + " <len=$($s.Length)>" }
      Write-Output "[$($p.Name)] $s"
    }
  }
  $i++
}
