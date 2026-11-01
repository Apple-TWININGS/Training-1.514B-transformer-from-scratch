#!/bin/bash
# 校验 + 启动 v4 链。
set -u
T=/root/autodl-tmp
D=$T/sft250m
PY=/root/miniconda3/bin/python3.12

echo "=== 1) 语法与 BOM ==="
bash -n "$T/_chain_v4.sh" && echo "  ✓ 语法通过"
printf "  首3字节 = "; head -c3 "$T/_chain_v4.sh" | od -An -tx1 | tr -d ' \n'; echo

echo
echo "=== 2) 语料身份 ==="
for f in sft-qa5-v4xl.json sft-qa5-v4.json; do
  $PY - "$D/$f" <<'PYJ'
import json, hashlib, pathlib, sys, collections
p = pathlib.Path(sys.argv[1]); b = p.read_bytes()
d = json.loads(b.decode("utf-8"))["sft"]
c = collections.Counter(x["source"] for x in d)
new = {k: c[k] for k in ("corpus:place","corpus:home","corpus:placelist","corpus:meme",
                          "corpus:bjfood","corpus:m250voice","corpus:m250voicec",
                          "corpus:kaomoji") if c.get(k)}
print(f"  {p.name:<22} N={len(d):,}  md5={hashlib.md5(b).hexdigest()[:12]}  epoch@60k={60000*32/len(d):.2f}")
print(f"      新批 8 个 source 合计 {sum(new.values()):,} = {100*sum(new.values())/len(d):.2f}% of N")
PYJ
done

echo
echo "=== 3) 确认那 7 条 30k 真的都停了 ==="
for n in 8 9 10 11 12 13 14; do
  alive=$(pgrep -f "^bash /root/autodl-tmp/_chain$n\.sh$" >/dev/null && echo "还在" || echo "已停")
  printf "  chain%-3s %s\n" "$n" "$alive"
done
echo "  正在跑的进程："
ps -eo pid,etime,cmd | grep -E '_chain[0-9]+\.sh|_chain_v4|_xl_arm|_eval_' | grep -v grep | cut -c1-120

echo
echo "=== 4) 启动 v4 链 ==="
nohup setsid bash "$T/_chain_v4.sh" > "$D/xl_chain_v4.nohup.log" 2>&1 &
echo "  pid=$!"
sleep 10
tail -3 "$D/xl_chain_v4.log"

echo
echo "=== 5) 全景 ==="
echo "  还在的链："
ps -eo pid,cmd | grep -E '_chain[0-9_]*\.sh' | grep -v grep | sed 's/^/    /'
echo
echo "  链日志末行："
for f in "$D"/xl_chain*.log; do
  b=$(basename "$f"); case "$b" in *nohup*) continue;; esac
  printf "    %-22s %s\n" "$b" "$(tail -1 "$f" | cut -c1-86)"
done
echo
echo "=== 6) 磁盘（砍掉 7 条臂的收益要等它们本来要产出的权重没产出）==="
df -h /root/autodl-tmp | tail -1
date '+%F %T'
