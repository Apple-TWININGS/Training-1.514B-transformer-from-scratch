# Upload v21 new profiles (guten_books 4 shards + guten_phil 1 shard + state) to 002.
# ASCII-only on purpose: PowerShell 5.1 reads .ps1 as ANSI and mangles UTF-8 Chinese.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File ops\corpus\_up_v21.ps1
$ErrorActionPreference = 'Continue'
$py = "C:\Users\wangx37\AppData\Local\Python\bin\python.exe"
$wd = "D:\my_projects\Training-a-transformer-from-scratch"
$envFile = "D:\my_projects\_dsh_gpu\gpu.env.b1b"
$log = "D:\_up_v21.log"

function Say($m) {
    $t = Get-Date -Format 'HH:mm:ss'
    $line = "$t $m"
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding UTF8
}

Say "== upload start =="
& $py "$wd\ops\corpus\ssh_run.py" --env $envFile -f "$wd\ops\corpus\_mk_v21_dir.sh" 2>&1 | Out-Null

$files = @(
    @{ local = "D:\_gut_final\guten_books\guten_books-000.bin"; remote = "/root/autodl-tmp/corpus-v21/guten_books/guten_books-000.bin" },
    @{ local = "D:\_gut_final\guten_books\guten_books-001.bin"; remote = "/root/autodl-tmp/corpus-v21/guten_books/guten_books-001.bin" },
    @{ local = "D:\_gut_final\guten_books\guten_books-002.bin"; remote = "/root/autodl-tmp/corpus-v21/guten_books/guten_books-002.bin" },
    @{ local = "D:\_gut_final\guten_books\guten_books-003.bin"; remote = "/root/autodl-tmp/corpus-v21/guten_books/guten_books-003.bin" },
    @{ local = "D:\_gut_final\guten_books\state.json";           remote = "/root/autodl-tmp/corpus-v21/guten_books/state.json" },
    @{ local = "D:\_gut_final\guten_phil\guten_phil-000.bin";     remote = "/root/autodl-tmp/corpus-v21/guten_phil/guten_phil-000.bin" },
    @{ local = "D:\_gut_final\guten_phil\state.json";             remote = "/root/autodl-tmp/corpus-v21/guten_phil/state.json" }
)

foreach ($f in $files) {
    if (-not (Test-Path $f.local)) { Say ("missing " + $f.local); continue }
    $mb = [math]::Round((Get-Item $f.local).Length / 1MB, 1)
    $name = [IO.Path]::GetFileName($f.local)
    Say ("-> " + $name + " (" + $mb + " MB)")
    $t0 = Get-Date
    & $py "$wd\ops\corpus\ssh_run.py" --env $envFile put $f.local $f.remote 2>&1 | Out-Null
    $dt = ((Get-Date) - $t0).TotalSeconds
    if ($dt -lt 0.1) { $dt = 0.1 }
    Say ("   done in " + [math]::Round($dt, 1) + " s (" + [math]::Round($mb / $dt, 1) + " MB/s)")
}

Say "== verify remote =="
& $py "$wd\ops\corpus\ssh_run.py" --env $envFile -f "$wd\ops\corpus\_verify_v21_002.sh" 2>&1 | ForEach-Object { Say $_ }
Say "== finished =="
