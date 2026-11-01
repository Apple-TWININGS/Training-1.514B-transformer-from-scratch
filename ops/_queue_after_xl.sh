#!/bin/bash
# ============================================================================
#  队列：等两支 SFT 臂跑完 → **验它们** → 接着把 ab336 跑足（60,000 步 / 2e9 token）
# ============================================================================
#  用户排的顺序：V16/V17 训完 → 继续 ab336 → A1/A2 补齐 → 再决定 B1/B2。
#  这个脚本负责中间那一步，并且**不让卡空着**（用户明确不喜欢闲着）。
#
#  ## ab336 为什么要改动
#  它原来 `--tokens 3e8` ⇒ 9,155 步 ⇒ 0.9:1，脚本自己写着"明确欠训 ⇒ 只能看方向"。
#  用户要的是"跑足"：**60,000 步 × 32,768 tok/step = 2e9 token（≈6:1）**，约 13.8 小时。
#  ⚠️ 令牌数**只在 `_ab336_launch.sh` 里改一处**（把 `--tokens 3e8` 参数化），
#     绝不在这里另抄一份配方 —— 同一个规则写两处必然分叉（见 traps 第 18 条）。
#
#  ## 为什么先验 SFT 臂
#  xlv16/xlv17 这两个名字上一轮就是坏的（日志正常、权重不是那个模型）。
#  新臂跑完必须先量一遍（体积/可加载/日志末值），验完再往下走 —— 但**不阻塞**：
#  验的结论写进日志，ab336 照常起（卡不能空等）。
set -u
T=/root/autodl-tmp
D=$T/sftnb
PY=/root/miniconda3-py311/bin/python
LOG=$T/_queue_after_xl.log
say() { echo "[$(date +%m-%d\ %H:%M:%S)] $*" | tee -a "$LOG"; }

say "==== 队列启动：等两支 SFT 臂 ===="
#: 判据：两个产物文件都在，且没有 sft 训练进程
for i in $(seq 1 300); do            #: 最多等 5 小时（每 60 秒一次）
  a=$([ -f "$D/sftXL-xlv16.pt" ] && echo 1 || echo 0)
  b=$([ -f "$D/sftXL-xlv17.pt" ] && echo 1 || echo 0)
  run=$(pgrep -f '^/root/miniconda3-py311/bin/python .*sft_eos|^/root/miniconda3-py311/bin/python .*posttrain' | wc -l)
  if [ "$a" = 1 ] && [ "$b" = 1 ] && [ "$run" = 0 ]; then
    say "两臂产物都在、训练进程为 0 ⇒ 收工（第 $i 次检查）"
    break
  fi
  [ $((i % 10)) = 0 ] && say "  等：xlv16=$a xlv17=$b 训练进程=$run · $(tail -1 "$D/xl_xlv16.log" 2>/dev/null | tr -d '\n' | cut -c1-60)"
  sleep 60
done

say "---- 验两支新臂（体积 / 可加载 / 日志末值）----"
for t in xlv16 xlv17; do
  f="$D/sftXL-$t.pt"
  if [ -f "$f" ]; then
    say "  $t: $(stat -c %s "$f") B · mtime $(stat -c %y "$f" | cut -c1-19)"
    say "      日志末 3 行：$(tail -3 "$D/xl_$t.log" 2>/dev/null | tr '\n' '|' | cut -c1-200)"
  else
    say "  ✗ $t: **没有产物**（日志末：$(tail -2 "$D/xl_$t.log" 2>/dev/null | tr '\n' '|' | cut -c1-160)）"
  fi
done
$PY - <<'PY' 2>&1 | tee -a "$LOG"
import pathlib, torch
for t in ("xlv16", "xlv17"):
    p = pathlib.Path(f"/root/autodl-tmp/sftnb/sftXL-{t}.pt")
    if not p.is_file():
        print(f"  {t}: 没有文件，跳过"); continue
    try:
        d = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        keys = sorted(d.keys()) if isinstance(d, dict) else []
        m = d.get("model") if isinstance(d, dict) else None
        print(f"  {t}: 能加载 ✓ keys={keys} 张量数={len(m) if m else '?'}")
    except Exception as e:
        print(f"  {t}: ✗ 加载失败 {type(e).__name__}: {str(e)[:70]}")
PY

say "---- 把 ab336 的 token 数参数化（只改启动器里的那一处）----"
if grep -q 'TOKENS' "$T/_ab336_launch.sh"; then
  say "  已经参数化过了"
else
  $PY - <<'PY'
import pathlib
p = pathlib.Path("/root/autodl-tmp/_ab336_launch.sh")
s = p.read_text(encoding="utf-8")
old = "--tokens 3e8"
assert old in s, "锚点没找到（配方变了？）没改"
s = s.replace(old, "--tokens ${TOKENS:-3e8}", 1)
p.write_text(s, encoding="utf-8")
print("  ✓ 已把 --tokens 3e8 改成 ${TOKENS:-3e8}（默认不变，跑足时传 TOKENS=2e9）")
PY
  bash -n "$T/_ab336_launch.sh" && say "  语法 OK"
fi
say "  现在的配方行：$(grep -n -- '--tokens' "$T/_ab336_launch.sh" | head -2 | tr '\n' '|')"

say "---- 归档上一轮 ab336 的产物（跑足版要干净的一轮）----"
mkdir -p "$T/ab336/_round1"
for f in ab-old ab-new; do
  for suf in best.pt latest.pt jsonl; do
    [ -f "$T/ab336/$f.$suf" ] && mv "$T/ab336/$f.$suf" "$T/ab336/_round1/$f.$suf" && say "  归档 $f.$suf"
  done
done
[ -f "$T/ab336/ab-old.best.json" ] && mv "$T/ab336/ab-old.best.json" "$T/ab336/_round1/" && say "  归档 ab-old.best.json"
[ -f "$T/ab336/ab-new.best.json" ] && mv "$T/ab336/ab-new.best.json" "$T/ab336/_round1/" && say "  归档 ab-new.best.json"

say "---- 检查 ab 语料是否就绪 ----"
$PY - <<'PY' 2>&1 | tee -a /root/autodl-tmp/_queue_after_xl.log
import pathlib, sys
sys.path.insert(0, "/root/autodl-tmp/Training-a-transformer-from-scratch")
from research.pretrain500 import Shards
ok = 0
for name in ("oldbpe", "newbpe"):
    root = pathlib.Path("/root/autodl-tmp/ab-corpus") / name
    try:
        s = Shards(root)
        tr = {p: sum(len(a) for a in ar) for p, ar in s.profiles.items()}
        va = {p: len(v) for p, v in s.val.items()}
        good = all(v >= 3.0e8 for v in tr.values()) and bool(va)
        ok += good
        print(f"  {'✓' if good else '✗'} {name}: train={{{', '.join(f'{k}:{v/1e6:.0f}M' for k,v in tr.items())}}} "
              f"val={{{', '.join(f'{k}:{v/1e6:.1f}M' for k,v in va.items())}}}")
    except Exception as e:
        print(f"  ✗ {name}: {type(e).__name__}: {str(e)[:70]}")
print(f"  ⇒ 语料就绪 {ok}/2")
raise SystemExit(0 if ok == 2 else 1)
PY
#: ⚠️ 管道后面 `$?` 取到的是 **`tee`** 的退出码（永远 0）—— 这正是 `_xl_arm_share.sh`
#:    那个"失败也写 DONE"的同型 bug。必须用 `PIPESTATUS[0]` 取 python 那一段。
prep_rc=${PIPESTATUS[0]}
if [ "$prep_rc" != 0 ]; then
  say "⚠️ ab 语料没就绪（rc=$prep_rc）⇒ **不起 ab336**（宁可空着，也不在缺数据时瞎跑）"
  say "   语料重建：bash $T/_prep_ab_force.sh"
  exit 0
fi

say "---- 起 ab336 跑足版（TOKENS=2e9 ⇒ 60,000 步）----"
TOKENS=2e9 setsid nohup bash "$T/_ab336_launch.sh" >> "$T/_ab336.log" 2>&1 </dev/null &
sleep 120
say "  起的进程：$(pgrep -f 'pretrain500 --tag ab-' | wc -l) 个"
tail -6 "$T/_ab336.log" | sed 's/^/    /' | tee -a "$LOG"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/    /' | tee -a "$LOG"
say "==== 队列完成 ===="
