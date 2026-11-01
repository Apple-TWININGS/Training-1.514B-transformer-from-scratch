#!/bin/bash
set -u
T=/root/autodl-tmp
echo "===== ① 停第二个臂（M500L，锚定匹配，只停它）====="
for p in $(pgrep -f 'pretrain500 .*--tag M500L' || true); do kill "$p" && echo "  killed $p"; done
sleep 8
LEFT=$(pgrep -fc 'pretrain500 .*--tag M500L' 2>/dev/null); LEFT=${LEFT:-0}
if [ "$LEFT" != 0 ]; then for p in $(pgrep -f 'pretrain500 .*--tag M500L'); do kill -9 "$p"; done; sleep 4; fi
echo "  M500L 剩 $(pgrep -fc 'pretrain500 .*--tag M500L' 2>/dev/null || echo 0) 条"
echo "  它停在：$(tail -1 $T/pretrain500/M500L.jsonl 2>/dev/null | cut -c1-150)"
#: 不留半成品权重
ls -la $T/pretrain500/M500L*.pt 2>/dev/null | sed 's/^/    /' || echo "    没有 M500L 的 .pt（没到 ckpt 点，好事）"

echo
echo "===== ② 第一臂还在跑 ====="
echo "  M500：$(tail -1 $T/pretrain500/M500.jsonl 2>/dev/null | cut -c1-170)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/    /'

echo
echo "===== ③ 语料 wave5 进度（还差 ic2_tech / ic2_film）====="
tail -6 $T/_supplement5.log | sed 's/^/    /'
echo "  当前进程：$(pgrep -af '_corpus_src.py|_clean_shards.py|_append_tok65k.py' | cut -c1-110 | tr '\n' ' ')"
echo
echo "  现在的语料台账（24 路）："
/root/miniconda3-py311/bin/python - <<'PY'
import json, pathlib
m = json.loads(pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json").read_text(encoding="utf-8"))
P = m["profiles"]
print(f"    合计 {sum(v['train_tokens'] for v in P.values())/1e9:.3f}B · {len(P)} 路")
for k in ("tool", "tool2", "mathwp", "math2", "ic2_tech", "ic2_film", "ic2_code", "ic2_news", "math"):
    v = P.get(k)
    print(f"    {k:10} " + (f"{v['train_tokens']/1e6:8.1f}M" if v else "   未落盘"))
PY
df -h $T | tail -1