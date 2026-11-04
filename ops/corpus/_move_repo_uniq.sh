#!/bin/bash
# 051 仓库里「010 没有」的文件：只搬代码/文本（.pt/.bin 那些旧 run 权重 4.5G 不搬，另报）。
set -u
export SSHPASS='9DiP7xBF7jVv'
T=/root/autodl-tmp
R() { sshpass -e ssh -o StrictHostKeyChecking=no -p 56236 root@connect.nma1.seetacloud.com "$@"; }
SRC=$T/Training-a-transformer-from-scratch
STG=/root/_repo_uniq_stage
rm -rf $STG; mkdir -p $STG

cd $SRC
A=$(find . -type f | sort)
B=$(R "cd $SRC && find . -type f | sort")
comm -23 <(echo "$A") <(echo "$B") | grep -E '\.(py|md|json|jsonl|txt|sh|yaml|yml|tex|bib|cfg|ini|csv|log)$' > /root/_repo_uniq_txt.txt
echo "要搬的文本/代码文件 $(wc -l < /root/_repo_uniq_txt.txt) 个"

while read -r f; do
  mkdir -p "$STG/$(dirname "$f")"
  cp -p "$f" "$STG/$f" 2>/dev/null || true
done < /root/_repo_uniq_txt.txt

echo "暂存 $(find $STG -type f | wc -l) 个 · $(du -sh $STG | cut -f1)"
R "mkdir -p $T/from-051/repo-uniq"
rsync -a -e "sshpass -e ssh -o StrictHostKeyChecking=no -p 56236" $STG/ root@connect.nma1.seetacloud.com:$T/from-051/repo-uniq/ 2>&1 | tail -2
echo "010 收到 $(R "find $T/from-051/repo-uniq -type f | wc -l" | tr -d '\r') 个"
echo '=== 差集核对（应为 0）==='
L=$(cd $STG && find . -type f | sort | md5sum | cut -d' ' -f1)
Rm=$(R "cd $T/from-051/repo-uniq && find . -type f | sort | md5sum" | tr -d '\r' | cut -d' ' -f1)
echo "051 清单md5 $L · 010 清单md5 $Rm"
echo '=== .pt/.bin 不搬的（051 独有，稍后随仓库一起删）==='
comm -23 <(echo "$A") <(echo "$B") | grep -E '\.(pt|bin|safetensors|npy)$' | while read -r f; do printf '%12s %s\n' "$(stat -c %s "$f")" "$f"; done | sort -nr | head -8
rm -rf $STG
