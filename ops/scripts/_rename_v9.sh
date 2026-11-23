#!/bin/bash
# v8.16c 训练/评测结束后，统一改名为 V9
set -u
LOG=/root/_rename_v9.log
exec >> "$LOG" 2>&1
echo "===== 等待 v8.16c 结束 $(date '+%F %T') ====="
for i in $(seq 1 240); do
  [ -f /root/_v816.done ] && break
  sleep 60
done
echo "[$(date '+%F %T')] done 标记: $(ls /root/_v816.done 2>/dev/null || echo 超时)"

D=/root/autodl-tmp/ckpt1p5
E=/root/autodl-tmp/eval

# 1) 权重改名
if [ -f "$D/sft_v816.pt" ] && [ ! -f "$D/sft_v9.pt" ]; then
  mv "$D/sft_v816.pt" "$D/sft_v9.pt" && echo "  权重 → sft_v9.pt"
fi

# 2) 评测产物改名
for pair in "chat37_v816.json:chat37_v9.json" \
            "letter30_v816.json:letter30_v9.json" \
            "v816_610.json:v9_610.json" \
            "v816_610_v3.jsonl:v9_610_v3.jsonl" \
            "v816_610_tool.jsonl:v9_610_tool.jsonl" \
            "v816_610_supp.jsonl:v9_610_supp.jsonl" \
            "v816_610_trick.jsonl:v9_610_trick.jsonl"; do
  src="$E/${pair%%:*}"; dst="$E/${pair##*:}"
  [ -f "$src" ] && [ ! -f "$dst" ] && mv "$src" "$dst" && echo "  $src → $dst"
done

ls -lh "$D/sft_v9.pt" 2>/dev/null
echo "[$(date '+%F %T')] 改名完成"
touch /root/_v9.done
