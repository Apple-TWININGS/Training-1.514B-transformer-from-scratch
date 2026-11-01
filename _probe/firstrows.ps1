param([Parameter(Mandatory=$true)][string]$Repo, [string]$Config = "default", [string]$Split = "train", [int]$Rows = 2)
$u = "https://datasets-server.huggingface.co/first-rows?dataset=$([uri]::EscapeDataString($Repo))&config=$Config&split=$Split"
$raw = curl.exe -s -m 60 $u
try {
  $j = $raw | ConvertFrom-Json
  if ($j.error) { "!! $Repo : $($j.error)"; return }
  "### $Repo  (config=$Config split=$Split)"
  $cols = @($j.features | ForEach-Object { "$($_.name):$($_.type.dtype)" })
  "    features: $($cols -join ', ')"
  for ($i = 0; $i -lt [Math]::Min($Rows, @($j.rows).Count); $i++) {
    $r = $j.rows[$i].row
    foreach ($p in $r.PSObject.Properties) {
      $v = "$($p.Value)"
      if ($v.Length -gt 220) { $v = $v.Substring(0, 220) + '...[TRUNC]' }
      "    [$i].$($p.Name) = $v"
    }
    "    ---"
  }
} catch { "!! $Repo : parse error / $($raw.Substring(0, [Math]::Min(200, $raw.Length)))" }
