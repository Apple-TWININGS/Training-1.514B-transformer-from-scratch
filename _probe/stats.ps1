param([string]$dataset,[string]$config="default",[string]$split="train",[int]$offset=0,[int]$len=100,[string]$field="")
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[System.Text.Encoding]::UTF8
$u = "https://datasets-server.huggingface.co/rows?dataset=" + [uri]::EscapeDataString($dataset) + "&config=$config&split=$split&offset=$offset&length=$len"
$f = Join-Path $env:TEMP ("rw_" + [guid]::NewGuid().ToString("N") + ".json")
$code = curl.exe -s -o $f -w "%{http_code}" $u
Write-Output "URL=$u  HTTP=$code"
$raw = Get-Content $f -Raw -Encoding UTF8
Remove-Item $f -ErrorAction SilentlyContinue
if($code -ne "200"){ Write-Output ("BODY: " + $raw.Substring(0,[Math]::Min(500,$raw.Length))); exit }
$j = $raw | ConvertFrom-Json
Write-Output ("num_rows_total=" + $j.num_rows_total + "  returned=" + $j.rows.Count)
foreach($fld in @($field)){
  if($fld -eq ""){ continue }
  $lens = @()
  $empty=0; $urlLike=0
  foreach($r in $j.rows){
    $v = $r.row.$fld
    $s = "$v"
    $lens += $s.Length
    if($s.Trim().Length -eq 0){ $empty++ }
    if($s -match '^https?://\S+$'){ $urlLike++ }
  }
  $st = $lens | Measure-Object -Average -Minimum -Maximum
  Write-Output ("FIELD=$fld  n=" + $lens.Count + "  avg_len=" + [math]::Round($st.Average,1) + "  min=" + $st.Minimum + "  max=" + $st.Maximum + "  empty=" + $empty + "  url_only=" + $urlLike)
}
