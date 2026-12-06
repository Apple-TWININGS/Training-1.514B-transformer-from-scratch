#!/bin/bash
# =============================================================================
# 31B 主训练启动器 v2 —— 从零启动（不续训，不读 latest.pt）
#
# 生成：2026-11-05（就绪度终检时写入，见 docs/训练启动就绪报告-20261105.md）
#
# 用法：
#   bash ops/train/_launch31b_v2.sh
#
# 环境变量（可选）：
#   SAVE_EVERY=500   覆盖 checkpoint 间隔（31B 单次 ckpt 约 18GB，500 步 ≈ 6.4 分钟存一次，
#                    每月写盘量很大；想省 IO 可设 2000）
#   PORT=29860       torchrun master port
#
# 设计要点：
#   1) 预算/步数不再在脚本里硬编码成第二份 —— 由 config 唯一决定，脚本只做"断言"。
#      日志里会同时打印 config 值与 CLI 值，二者不一致直接拒跑。
#   2) 预检把「config 关键值 / BUCKETS 桶数 / QUOTA 桶数 / 配额-桶失配」打进日志，
#      日志本身就是启动自证。
#   3) watcher 读 out/log.jsonl 的 step（不 torch.load 18GB 的 ckpt），每 5 分钟一次，
#      到 1,173,096（93%）原子 cp 出 ckpt_stable_31B_v2.pt。
#   4) 从零启动：OUT 里已有 latest.pt 就退出，避免"以为是重启、其实续训"。
# =============================================================================
set -u
set -o pipefail
cd /root/repo || { echo "❌ 进不去 /root/repo"; exit 1; }

PY=/root/miniconda3/bin/python
CONFIG=config-1_5b.yaml
QUOTA=/root/v21/v21_quota_ACTIVE.json     #: 2026-11-05 18:0x 改名后同步；预检会断言它 == 训练器里的 QUOTA
TRAINER=ops/train/_train_1b_v2.py
OUT=${OUT:-/root/autodl-tmp/ckpt_31b_v2}
LOG=${LOG:-/root/_train31b_v2.log}
PORT=${PORT:-29860}
SAVE_EVERY=${SAVE_EVERY:-500}
FULL_STEPS=1261393                 # 仅作文档/预检对照；实际步数由训练器从 config 推导
STABLE_STEP=1173096                # = 93% × 1,261,393

export PYTHONUNBUFFERED=1
export PREFETCH_DEPTH=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRAIN_COMPILE=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

echo "########## 31B v2 启动 $(date '+%F %T')  ##########" | tee -a "$LOG"
echo "  config=$CONFIG  quota=$QUOTA  out=$OUT  log=$LOG" | tee -a "$LOG"

# ── 从零启动保护 ─────────────────────────────────────────────────────────────
if [ -f "$OUT/latest.pt" ]; then
  echo "❌ 发现 $OUT/latest.pt —— 本脚本是【从零启动】，不做续训。" | tee -a "$LOG"
  echo "   要续训请直接跑 torchrun（训练器会自动 load latest.pt）；" | tee -a "$LOG"
  echo "   要重来请先 mv $OUT ${OUT}.old.\$(date +%s)" | tee -a "$LOG"
  exit 2
fi
mkdir -p "$OUT"

# ── 预检：config 关键值 / 桶数 / 配额-桶对齐（不通过就拒跑）──────────────────
"$PY" - "$CONFIG" "$QUOTA" "$TRAINER" <<'PYEOF' 2>&1 | tee -a "$LOG"
import json, sys
import yaml

cfg_path, quota_path, trainer = sys.argv[1:4]
d = yaml.safe_load(open(cfg_path, encoding="utf-8"))
t, m = d["train"], d["model"]
per = t["micro"] * t["seq"] * t["accum"] * 2        # world=2（双卡）
steps = int(t["tokens"] // per)
print(f"[preflight] config：tokens={t['tokens']:,} · micro={t['micro']} · seq={t['seq']} · "
      f"max_seq={m['max_seq']} · params={d['meta']['params']:,}")
print(f"[preflight] 派生：每步 {per:,} token · 步数 {steps:,} · 数据比 "
      f"{t['tokens'] / d['meta']['params']:.2f}×")

sys.path.insert(0, "/root/repo")
import ops.train._train_1b_v2 as T
q = json.load(open(quota_path, encoding="utf-8"))["by_bucket"]
print(f"[preflight] BUCKETS={len(T.BUCKETS)} 个桶 · QUOTA={len(q)} 个桶 · "
      f"配额合计 {sum(q.values()) / 1e9:.3f}B token")

fail = []
#: 2026-11-05 18:0x：训练器 QUOTA 已改名 ACTIVE，脚本若还指旧文件，预检就会"检 A 跑 B"。
#: 这里直接把训练器里的常量与脚本的路径对齐，任何一边漂移都拒跑。
if str(getattr(T, "QUOTA", "")) != quota_path:
    fail.append(f"脚本 QUOTA={quota_path} ≠ 训练器 QUOTA={getattr(T, 'QUOTA', None)}")
if t["tokens"] != 31_000_000_000:
    fail.append(f"config.tokens={t['tokens']:,} ≠ 31,000,000,000")
if steps != 1_261_393:
    fail.append(f"派生步数 {steps:,} ≠ 1,261,393")
if abs(sum(q.values()) - t["tokens"]) > 1e6:
    fail.append(f"配额合计 {sum(q.values()):,} ≠ 预算 {t['tokens']:,}")
missing = sorted(set(q) - set(T.BUCKETS))
if missing:
    fail.append(f"配额里有桶没有 BUCKETS 映射（权重会空转）：{missing}")

#: 数据可用性 + 重复曝光（按分片字节/2 估 token；这是可达上限，故轮数是下限）
import pathlib
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
avail = {}
for b in q:
    tb = 0
    for p in T.BUCKETS.get(b, []):
        for r in (NEW, V20):   #: 2026-11-05 修：原顺序让 v20 遮蔽 v21
            dd = r / p
            if dd.is_dir():
                tb += sum(x.stat().st_size for x in dd.glob("*.bin") if x.stat().st_size > (1 << 20)) // 2
                break
    avail[b] = tb
nodata = [b for b in q if avail[b] == 0]
if nodata:
    fail.append(f"配额桶没有可用分片（权重会空转）：{nodata}")
else:
    hot = sorted(((q[b] / avail[b], b) for b in q), reverse=True)
    hot = [(e, b) for e, b in hot if e > 1.5]
    print("[preflight] 重复曝光 >1.5 轮（按分片字节估，轮数为下限）：",
          [f"{b} {e:.2f}x" for e, b in hot] or "无")
    print(f"[preflight] 全局：配额 {sum(q.values()) / 1e9:.2f}B / 分片 {sum(avail.values()) / 1e9:.2f}B "
          f"= {sum(q.values()) / max(sum(avail.values()), 1):.2f} 轮")
if fail:
    for f in fail:
        print("[preflight] ❌ " + f)
    raise SystemExit(1)
print("[preflight] ✅ tokens/步数/配额/桶 全部对齐")
PYEOF
PRE_RC=${PIPESTATUS[0]}
if [ "$PRE_RC" -ne 0 ]; then
  echo "❌ 预检不通过，拒跑（修完再启动）" | tee -a "$LOG"
  exit 3
fi
if [ "${PREFLIGHT_ONLY:-0}" = "1" ]; then
  echo "preflight-only 模式：预检通过，按 PREFLIGHT_ONLY=1 不启动训练" | tee -a "$LOG"
  exit 0
fi

# ── 阶段配比：从 config 读，不在脚本里抄第二份 ────────────────────────────────
#: 2026-11-05 发现：训练器只认 --mix / --stages，**不读 config 的 train.mix**。
#: 旧脚本没传 --mix → 日志里「配比乘数 {}」→ mid/decay 的倍率（cot_math 1.5、
#: books/wiki 1.5、ultrafine 2.0、instr_seed 4.0 等）全部静默失效。
MIX=$("$PY" -c "import json,yaml;print(json.dumps((yaml.safe_load(open('$CONFIG'))['train'].get('mix') or {}),ensure_ascii=False))") || exit 4
STAGES=$("$PY" -c "import yaml;print(str(yaml.safe_load(open('$CONFIG'))['train'].get('stages') or ''))") || exit 4
if [ -z "$MIX" ] || [ "$MIX" = "{}" ]; then
  echo "❌ config 里没有 train.mix（阶段配比会全部失效），拒跑" | tee -a "$LOG"; exit 4
fi
echo "阶段配比：stages=$STAGES · mix=$MIX" | tee -a "$LOG"

# ── watcher：每 5 分钟看 log.jsonl 的 step，到 93% 原子保存 stable ─────────────
(
  while true; do
    st=0
    if [ -s "$OUT/log.jsonl" ]; then
      st=$("$PY" -c "import json,sys;ls=[l for l in open('$OUT/log.jsonl') if l.strip()];print(int(json.loads(ls[-1])['step']) if ls else 0)" 2>/dev/null || echo 0)
    fi
    if [ "${st:-0}" -ge "$STABLE_STEP" ] && [ ! -f "$OUT/ckpt_stable_31B_v2.pt" ]; then
      echo "[$(date '+%F %T')] watcher：step=$st ≥ $STABLE_STEP → 存 stable" 
      tmp="$OUT/ckpt_stable_31B_v2.pt.tmp"
      if cp "$OUT/latest.pt" "$tmp"; then
        mv "$tmp" "$OUT/ckpt_stable_31B_v2.pt"
        echo "[$(date '+%F %T')] stable 已存（$(du -h "$OUT/ckpt_stable_31B_v2.pt" | cut -f1)）"
      else
        echo "[$(date '+%F %T')] stable 拷贝失败（latest.pt 可能正在替换）" 
      fi
    fi
    sleep 300
  done
) >> "$LOG" 2>&1 &
WATCHER=$!
trap 'kill "$WATCHER" 2>/dev/null || true' EXIT INT TERM
echo "  watcher pid=$WATCHER（每 5 分钟查一次，step ≥ $STABLE_STEP 自动存 stable）" | tee -a "$LOG"

# ── 主训练（前台；全量日志进 LOG，不做 grep 过滤，OOM/NameError 才看得到）──
#: 2026-11-05 18:1x：**不再传 --tokens/--steps**。预算的唯一来源 = config，
#: 日志才会打「预算：31.0B token（来源：config）」；预检已断言 config 派生值 =
#: 31,000,000,000 / 1,261,393，任何一边漂移都会拒跑，所以不需要在脚本里再抄一份数字。
#: 冒烟时才传 --steps（SMOKE_STEPS=100），此时 token 预算仍来自 config。
STEPS_ARG=()
if [ -n "${SMOKE_STEPS:-}" ]; then STEPS_ARG=(--steps "$SMOKE_STEPS"); fi
echo "########## torchrun 开始 $(date '+%F %T') · steps=${SMOKE_STEPS:-（由 config 推导）} ##########" | tee -a "$LOG"
/root/miniconda3/bin/torchrun --nproc_per_node=2 --master_port="$PORT" \
  "$TRAINER" \
  "${STEPS_ARG[@]}" \
  --micro 3 --seq 4096 --out "$OUT" \
  --stages "$STAGES" --mix "$MIX" \
  --save-every "$SAVE_EVERY" --log-every 50 \
  2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}

echo "########## 训练结束 $(date '+%F %T') rc=$RC ##########" | tee -a "$LOG"
ls -lh "$OUT"/*.pt 2>/dev/null | tee -a "$LOG"
exit "$RC"
