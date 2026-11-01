param(
  [Parameter(Mandatory=$true)][string]$Repos,
  [string]$OutFile = "D:\my_projects\Training-a-transformer-from-scratch\_probe\out.jsonl"
)

$list = $Repos -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }
$rows = @()

foreach ($repo in $list) {
  $line = [ordered]@{
    repo = $repo
    ok = $false
    license = $null
    license_tags = @()
    gated = $null
    downloads = $null
    likes = $null
    lastMod = $null
    n_siblings = $null
    total_blob_bytes = $null
    patterns = @()
    size_api = $null
    err = $null
  }

  # ---- full metadata with blobs ----
  $raw = curl.exe -s -m 60 "https://huggingface.co/api/datasets/$repo`?full=true&blobs=true"
  try {
    $j = $raw | ConvertFrom-Json
    if ($j.id) {
      $line.ok = $true
      $line.downloads = $j.downloads
      $line.likes = $j.likes
      $line.lastMod = $j.lastModified
      if ($j.gated -ne $null) { $line.gated = $j.gated }
      if ($j.cardData -and $j.cardData.license) { $line.license = ($j.cardData.license -join '|') }
      if ($j.tags) { $line.license_tags = @($j.tags | Where-Object { $_ -like 'license:*' }) }
      $sib = @($j.siblings)
      $line.n_siblings = $sib.Count
      $tot = 0
      $groups = @{}
      foreach ($s in $sib) {
        $n = $s.rfilename
        if ($n -eq '.gitattributes') { continue }
        if ($s.size) { $tot += [int64]$s.size }
        # normalize digits to # for pattern grouping
        $pat = [regex]::Replace($n, '\d+', '#')
        if (-not $groups.ContainsKey($pat)) { $groups[$pat] = [ordered]@{ n = 0; bytes = [int64]0 } }
        $groups[$pat].n++
        if ($s.size) { $groups[$pat].bytes += [int64]$s.size }
      }
      $line.total_blob_bytes = $tot
      $line.patterns = @($groups.Keys | Sort-Object { -$groups[$_].bytes } | ForEach-Object {
        "$_`tfiles=$($groups[$_].n)`tbytes=$($groups[$_].bytes)"
      })
    }
  } catch { $line.err = "meta: $($_.Exception.Message)" }
  if (-not $line.ok) { $line.err = "meta-fail: $($raw.Substring(0, [Math]::Min(200, $raw.Length)))" }

  # ---- datasets-server size ----
  $sraw = curl.exe -s -m 60 "https://datasets-server.huggingface.co/size?dataset=$repo"
  try {
    $sj = $sraw | ConvertFrom-Json
    if ($sj.size -and $sj.size.dataset) {
      $d = $sj.size.dataset
      $line.size_api = [ordered]@{
        num_rows = $d.num_rows
        bytes_parquet = $d.num_bytes_parquet_files
        bytes_memory = $d.num_bytes_memory
        num_columns = if ($sj.size.configs) { $sj.size.configs[0].num_columns } else { $null }
      }
    } else {
      $line.size_api = "none: $($sraw.Substring(0, [Math]::Min(160, $sraw.Length)))"
    }
  } catch { $line.size_api = "err: $($_.Exception.Message)" }

  $rows += $line
  Write-Host "=== $repo  dl=$($line.downloads)  lic=$($line.license)  rows=$($line.size_api.num_rows)  bytes=$($line.total_blob_bytes)"
}

$rows | ForEach-Object { $_ | ConvertTo-Json -Depth 6 -Compress } | Set-Content -Path $OutFile -Encoding UTF8
Write-Host "`nwrote $($rows.Count) rows -> $OutFile"
