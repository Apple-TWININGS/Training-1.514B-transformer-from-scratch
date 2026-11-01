#!/bin/bash
# ============================================================================
#  补语料第一波（**零下载**）：把盘上现成的 stepdata 追加成两个新 profile
#    · tool   = 工具调用（glaive 271MB + hermes + when2call）
#    · mathwp = 应用题/推理（gsm8k + orca-math 20 万条 + MATH-500）
#
#  只新建 profile 目录，**绝不碰 zh/en/code/novel… 的 bin**
#  （A1c/A2c 那条队列会吃 zh/en/code，改那些字节等于让训练静默读错数据）
#
#  三道闸沿用老 Agent 的规矩：
#    ① 清洗产物为空 ⇒ 不调追加
#    ② 追加完回读 manifest，train_tokens 必须 > 0
#    ③ 盘低于 FLOOR_GB 就不开始
# ============================================================================
set -u
T=/root/autodl-tmp
PY=/root/miniconda3-py311/bin/python
LOG=$T/_wave_stepdata.log
FLOOR_GB=${FLOOR_GB:-6}

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
free_gb() { df -BG "$T" | tail -1 | awk '{print $4}' | tr -d 'G'; }

say "===== 补语料第一波（零下载）开始 · 盘 $(free_gb)G ====="

if [ "$(free_gb)" -lt "$FLOOR_GB" ]; then
  say "✗ 盘 $(free_gb)G < ${FLOOR_GB}G ⇒ 不开始"; exit 3
fi

#: ---- ① 摊平成 raw 分片 ----
say "① 摊平 stepdata → corpus-raw/{tool,mathwp}"
$PY -u $T/_build_stepdata_profiles.py all 2>&1 | tee -a "$LOG"
if [ ! -s $T/corpus-raw/tool/part-00000.txt.zst ] && [ ! -s $T/corpus-raw/mathwp/part-00000.txt.zst ]; then
  say "✗ 两个 raw 分片都没出来 ⇒ 停手"; exit 4
fi

#: ---- ② 逐个追加（每个 profile 都过两道闸）----
for spec in "tool:200000000" "mathwp:200000000"; do
  prof=${spec%%:*}
  cap=${spec##*:}
  shard=$T/corpus-raw/$prof/part-00000.txt.zst

  say "②-$prof 追加（上限 $((cap/1000000))M token）"
  if [ ! -s "$shard" ]; then
    say "  ⚠️ $prof 没有 raw 分片，跳过"; continue
  fi
  #: 已经加过就跳过（可反复跑）
  have=$($PY - "$prof" <<'PY'
import json, pathlib, sys
m = json.loads(pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json").read_text(encoding="utf-8"))
print(int((m.get("profiles", {}).get(sys.argv[1]) or {}).get("train_tokens", 0)))
PY
)
  if [ "$have" -gt 0 ]; then
    say "  $prof 已有 $((have/1000000))M token ⇒ 跳过（不重复加）"; continue
  fi

  $PY -u $T/_append_tok65k.py --profile "$prof" --shards "$shard" \
      --caps "$prof:$cap" --threads 16 2>&1 | tee -a "$LOG"
  rc=$?

  #: ---- 闸②：回读 manifest ----
  now=$($PY - "$prof" <<'PY'
import json, pathlib, sys
m = json.loads(pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json").read_text(encoding="utf-8"))
print(int((m.get("profiles", {}).get(sys.argv[1]) or {}).get("train_tokens", 0)))
PY
)
  if [ "$rc" != 0 ] || [ "$now" -le 0 ]; then
    say "  ✗ $prof 追加失败或 manifest 里仍是 0（rc=$rc, tokens=$now）⇒ 撤掉这个 profile 目录"
    rm -rf "$T/corpus-65k/$prof"
    $PY - "$prof" <<'PY'
import json, pathlib, sys
p = pathlib.Path("/root/autodl-tmp/corpus-65k/manifest.json")
m = json.loads(p.read_text(encoding="utf-8"))
m.get("profiles", {}).pop(sys.argv[1], None)
p.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
print("  manifest 已回滚")
PY
    continue
  fi
  say "  ✓ $prof 现在是 $((now/1000000))M token · 盘 $(free_gb)G"
done

#: ---- ③ 全量对账 ----
say "③ 现在的台账"
$PY - <<'PY' 2>&1 | tee -a "$LOG"
import json, pathlib
T = pathlib.Path("/root/autodl-tmp/corpus-65k")
m = json.loads((T / "manifest.json").read_text(encoding="utf-8"))
prof = m.get("profiles") or {}
tot = sum(v.get("train_tokens", 0) for v in prof.values()) or 1
print(f"  {'profile':12}{'train_tokens':>15}{'占比':>8}{'片数':>5}{'磁盘MB':>9}")
for k, v in sorted(prof.items(), key=lambda kv: -kv[1].get("train_tokens", 0)):
    d = T / k
    du = sum(f.stat().st_size for f in d.glob("*.bin")) if d.is_dir() else 0
    print(f"  {k:12}{v.get('train_tokens',0):15,}{v.get('train_tokens',0)/tot*100:7.2f}%"
          f"{len(v.get('shards') or []):5}{du/1e6:9.1f}")
print(f"  {'合计':12}{tot:15,}")
print(f"  磁盘 {sum(f.stat().st_size for f in T.rglob('*.bin'))/1e9:.2f} GB")
PY

say "===== 第一波完成 · 盘 $(free_gb)G ====="
