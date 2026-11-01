#!/bin/bash
# ============================================================================
#  代码续拉 +1.5B token（append-only，不重切已有 bin）
# ============================================================================
#  为什么分批：每片清洗后 ≈106M token、原料 349MB。7 片 ≈740M token，
#  峰值占用（原料 + 清洗产物 + 新增 bin）≈5.9G；一次拉 14 片会顶爆 13G 的可用盘，
#  而两条 500M 臂正在写 checkpoint。
#
#  为什么必须显式 --start 8：`_corpus_src.py` 的断点写在 `corpus-raw/<profile>/_state.json`，
#  而原料在追加成功后被删掉了 ⇒ 断点也没了。不给 --start 就会从第 0 片重下（重复数据）。
#
#  安全：`corpus-65k/code` 的 bin 在训练启动时就被 memmap 住（长度固定），
#  所以**往尾巴追加对在跑的两条臂不可见**；manifest 变更也不会影响已启动的进程。
#  追加器自带字节对账（新增 token × 2 == 文件增长），对不上会报错。
# ============================================================================
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python
LOG=$T/_code_topup.log
CAP_TOTAL=3950000000      #: 最终 code 上限（现有 849M + 目标 1.5B，留余量）
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
free_gb() { df -BG "$T" | tail -1 | awk '{print $4}' | tr -d 'G'; }

say "===== 代码续拉开始 · 盘 $(free_gb)G · code 现在 $(grep -o '"train_tokens":[0-9]*' $T/corpus-65k/manifest.json | head -1) ====="

#: 起点：第 8 个源文件（前 8 个已消费）
START=8
BATCH=7
for ROUND in 1 2; do
  say "---- 第 $ROUND 批：源文件 [$START, $((START+BATCH-1))] ----"
  if [ "$(free_gb)" -lt 4 ]; then say "✗ 盘 $(free_gb)G < 4G ⇒ 停"; break; fi

  #: ① 抓
  rm -rf $T/corpus-raw/code
  say "① 抓取 7 片（HF_HUB_DISABLE_XET=1，避免 xethub 卡死）"
  HF_HUB_DISABLE_XET=1 $PY -u $T/_corpus_src.py --profile code \
    --start "$START" --max-files "$BATCH" --floor-gb 4 >>"$LOG" 2>&1
  RC=$?
  N=$(ls $T/corpus-raw/code/*.zst 2>/dev/null | wc -l)
  say "   抓完 rc=$RC · 原料 $N 片 · 盘 $(free_gb)G"
  if [ "$N" -eq 0 ]; then say "   没有原料 ⇒ 收工"; break; fi

  #: ② 洗
  say "② 清洗"
  $PY -u $T/_clean_shards.py --profile code >>"$LOG" 2>&1
  C=$(ls $T/corpus-clean/code/*.txt.zst 2>/dev/null | wc -l)
  say "   洗完产物 $C 片 · 盘 $(free_gb)G"
  if [ "$C" -eq 0 ]; then say "   清洗产物为空 ⇒ 不追加，保留原料"; break; fi

  #: ③ 追加（带上限；追加器自己做字节对账）
  say "③ 追加进 corpus-65k/code（总上限 $((CAP_TOTAL/1000000))M token）"
  $PY -u $T/_append_tok65k.py --profile code \
    --caps "code:$CAP_TOTAL" --shards $T/corpus-clean/code/*.txt.zst >>"$LOG" 2>&1
  ARC=$?
  NOW=$($PY - <<'PY'
import json, pathlib
m = json.loads(pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json").read_text(encoding="utf-8"))
print(int(m["profiles"]["code"]["train_tokens"]))
PY
)
  say "   追加 rc=$ARC · manifest 里 code = $((NOW/1000000))M token · 盘 $(free_gb)G"

  #: ④ 成功才删原料与清洗产物
  if [ "$ARC" = 0 ] && [ "$NOW" -gt 0 ]; then
    rm -rf $T/corpus-raw/code $T/corpus-clean/code
    say "   ④ ✓ 已删原料与清洗产物 · 盘 $(free_gb)G"
  else
    say "   ④ ✗ 追加没成功 ⇒ 保留中间产物（可重跑）"
    break
  fi

  START=$((START + BATCH))
  if [ "$NOW" -ge 2300000000 ]; then say "   已达目标（>2.3B）⇒ 收尾"; break; fi
done

say "===== 代码续拉结束 ====="
$PY - <<'PY' 2>&1 | tee -a /root/autodl-tmp/_code_topup.log
import json, pathlib
m = json.loads(pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json").read_text(encoding="utf-8"))
P = {k: v["train_tokens"] for k, v in m["profiles"].items()}
tot = sum(P.values())
print(f"  语料：{len(P)} 源 · {tot:,} token = {tot/1e9:.3f}B")
print(f"  code：{P['code']:,} token = {P['code']/1e9:.3f}B（起始 849M）")
print(f"  code 新增：+{(P['code']-849075054)/1e9:.3f}B")
PY
df -h $T | tail -1 | sed 's/^/  /'
