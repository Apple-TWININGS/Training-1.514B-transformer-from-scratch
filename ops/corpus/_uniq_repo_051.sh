#!/bin/bash
set -u
export SSHPASS="${SSHPASS:?set SSHPASS env var}"
T=${CKPT_DIR}
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@<TRAIN_HOST> "$@"; }
cd $T/Training-a-transformer-from-scratch
A=$(find . -type f | sort)
B=$(R "cd $T/Training-a-transformer-from-scratch && find . -type f | sort")
comm -23 <(echo "$A") <(echo "$B") > ${HOME}/_repo_uniq.txt
echo "独有文件 $(wc -l < ${HOME}/_repo_uniq.txt) 个"
echo '=== 按大小排序前 15 ==='
while read -r f; do printf '%12s  %s\n' "$(stat -c %s "$f" 2>/dev/null)" "$f"; done < ${HOME}/_repo_uniq.txt | sort -nr | head -15
echo '=== 独有文件总字节 ==='
while read -r f; do stat -c %s "$f" 2>/dev/null; done < ${HOME}/_repo_uniq.txt | awk '{s+=$1} END {printf "%d (%.2f GB)\n", s, s/1073741824}'
echo '=== 其中 .py/.md/.json/.txt/.sh 的字节 ==='
while read -r f; do stat -c %s "$f" 2>/dev/null; done < <(grep -E '\.(py|md|json|txt|sh|yaml|yml|tex|bib)$' ${HOME}/_repo_uniq.txt) | awk '{s+=$1} END {printf "%d (%.1f MB)\n", s, s/1048576}'
echo '=== .pt/.bin 的字节 ==='
while read -r f; do stat -c %s "$f" 2>/dev/null; done < <(grep -E '\.(pt|bin|safetensors|npy)$' ${HOME}/_repo_uniq.txt) | awk '{s+=$1} END {printf "%d (%.2f GB)\n", s, s/1073741824}'
