param([Parameter(Mandatory=$true)][string]$File, [int]$Top = 5)
Get-Content $File | ForEach-Object {
  $r = $_ | ConvertFrom-Json
  "### $($r.repo)"
  "    ok=$($r.ok) lic=[$($r.license)] licTags=[$($r.license_tags -join ',')] gated=$($r.gated) dl=$($r.downloads) mod=$($r.lastMod) files=$($r.n_siblings) blobBytes=$($r.total_blob_bytes)"
  if ($r.size_api -is [string]) { "    sizeAPI: $($r.size_api)" }
  else { "    sizeAPI: rows=$($r.size_api.num_rows) parquetBytes=$($r.size_api.bytes_parquet) memBytes=$($r.size_api.bytes_memory) cols=$($r.size_api.num_columns)" }
  if ($r.err) { "    ERR: $($r.err)" }
  $r.patterns | Select-Object -First $Top | ForEach-Object { "      pat: $_" }
  ""
}
