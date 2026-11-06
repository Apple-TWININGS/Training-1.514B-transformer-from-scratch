#!/bin/bash
# 重启前快照 + 完整性检查（**不改任何东西**）
set -u
PY=/root/miniconda3/bin/python
CK=/root/autodl-tmp/ckpt_31b_v2
SRC=/root/autodl-tmp/corpus-v21/qa_v2
CLEAN=/root/autodl-tmp/new4/qa_v2_clean

echo "=========== 1. 当前训练状态 ==========="
date '+%F %T'
PID=$(ps aux | grep -m1 'python.*_train_1b_v2' | awk '{print $2}')
echo "训练 PID = $PID"
ps -o etime= -p "$PID" 2>/dev/null | sed 's/^/  已运行 /'
tail -1 "$CK/log.jsonl"

echo
echo "=========== 2. checkpoint 完整性 ==========="
ls -la --time-style=+%F_%T "$CK"/latest.pt
echo "  字节数期望 18163940451，实际 $(stat -c %s "$CK/latest.pt")"
[ "$(stat -c %s "$CK/latest.pt")" = "18163940451" ] && echo "  ✅ 大小一致" || echo "  ❌ 大小不一致"
ls "$CK"/*.tmp 2>/dev/null && echo "  ⚠️ 有残留 .tmp" || echo "  ✅ 无残留 .tmp"

echo
echo "=========== 3. 旧数据（训练正在用） ==========="
echo "  目录 $SRC"
ls "$SRC"/*.bin 2>/dev/null | wc -l | sed 's/^/  分片数 /'
du -sh "$SRC" 2>/dev/null

echo
echo "=========== 4. 新数据（待换上） ==========="
echo "  目录 $CLEAN"
ls "$CLEAN"/*.bin 2>/dev/null | wc -l | sed 's/^/  分片数 /'
du -sh "$CLEAN" 2>/dev/null
echo "  小于 1MiB 的片（会被 sampler 跳过）："
find "$CLEAN" -name '*.bin' -size -1M | wc -l
echo "  state.json 摘要："
"$PY" - <<'PYEOF'
import json, pathlib
p = pathlib.Path("/root/autodl-tmp/new4/qa_v2_clean/state.json")
if p.is_file():
    d = json.loads(p.read_text(encoding="utf-8"))
    print("    篇 %d -> %d · token %.2fM -> %.2fM · 格式 %s"
          % (d["docs_in"], d["docs_out"], d["tok_in"] / 1e6, d["tok_out"] / 1e6, d["fmt"]))
else:
    print("    ❌ 缺 state.json")
PYEOF

echo
echo "=========== 5. 新数据抽样自检（EOS 数与可解码） ==========="
"$PY" - <<'PYEOF'
import pathlib
import numpy as np
from tokenizers import Tokenizer

CLEAN = pathlib.Path("/root/autodl-tmp/new4/qa_v2_clean")
tk = Tokenizer.from_file("/root/autodl-tmp/tok65k/tokenizer.json")
sh = sorted(CLEAN.glob("*.bin"))[0]
a = np.asarray(np.memmap(sh, dtype=np.uint16, mode="r"), dtype=np.int64)
print("  首片 %s · %d token · dtype uint16" % (sh.name, len(a)))
print("  EOS(=1) 数 = %d · 全零数 = %d · max id = %d"
      % (int((a == 1).sum()), int((a == 0).sum()), int(a.max())))
ids = [int(x) for x in a[:300] if x not in (0, 1)]
print("  前 300 token 解码：", tk.decode(ids).replace("\n", " ⏎ ")[:200])
PYEOF

echo
echo "=========== 6. 磁盘与显存 ==========="
df -h /root/autodl-tmp | tail -1
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

echo
echo "=========== 7. 端口占用 ==========="
ss -ltnp 2>/dev/null | grep 29860 || echo "  29860 空闲/未监听"
