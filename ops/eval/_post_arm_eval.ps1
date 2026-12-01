# 等 002 上 V9 的 610+Mlu 评测跑完，拷回本地，算规则/语义分。
# 用法（本地仓库根目录）：
#   $env:DEEPSEEK_API_KEY="..."; pwsh -File ops/eval/_post_arm_eval.ps1 -Name v9-clean
param(
    [string]$Name = "v9-clean",
    [string]$RemoteHost = "root@connect.nma1.seetacloud.com",
    [int]$Port = 20639,
    [string]$Key = "D:\from-laptop\.ssh\a800",
    [string]$RemoteBoard = "/root/autodl-tmp/eval/board/sft_v9_clean_610.jsonl",
    [string]$RemoteMmlu = "/root/autodl-tmp/eval/mmlu_sft_v9clean.json",
    [int]$TimeoutMin = 150
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$localBoard = Join-Path $repo ".cache\${Name}_610.jsonl"
$localMmlu = Join-Path $repo ".cache\mmlu_${Name}.json"
$sshArgs = @("-i", $Key, "-p", "$Port", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15", $RemoteHost)

function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) }

Say "waiting for remote eval to finish (timeout ${TimeoutMin}m)"
$waitCmd = @"
timeout $($TimeoutMin*60) bash -c '
while pgrep -f "[s]ft_v9-clean-b100" >/dev/null; do sleep 20; done
while pgrep -f "[_]board610_run.py" >/dev/null; do sleep 20; done
for i in `$(seq 1 200); do
  if [ -s $RemoteMmlu ] && [ "`$(wc -l < $RemoteBoard)" -ge 610 ]; then echo READY; exit 0; fi
  sleep 20
done
echo TIMEOUT; exit 2'
"@
$ready = & ssh @sshArgs $waitCmd
Say "remote: $ready"
if ($ready -notcontains "READY") { throw "remote eval did not finish: $ready" }

Say "copying board + mmlu"
& scp -i $Key -P $Port -o StrictHostKeyChecking=no "${RemoteHost}:${RemoteBoard}" $localBoard
& scp -i $Key -P $Port -o StrictHostKeyChecking=no "${RemoteHost}:${RemoteMmlu}" $localMmlu
$n = (Get-Content $localBoard | Measure-Object -Line).Lines
Say "board rows: $n"

Say "rule score (code execution included)"
& python ops/eval/_board610_score.py --answers $localBoard --name $Name |
    Tee-Object -FilePath (Join-Path $repo ".cache\board_${Name}.json") | Out-Null

if (-not $env:DEEPSEEK_API_KEY) { throw "DEEPSEEK_API_KEY not set" }
Say "semantic score (610 + 500)"
& python ops/bench/_score_semantic.py --answers $localBoard --name $Name `
    --json (Join-Path $repo ".cache\sem_${Name}.json")
Say "done: .cache/board_${Name}.json + .cache/sem_${Name}.json + .cache/mmlu_${Name}.json"
