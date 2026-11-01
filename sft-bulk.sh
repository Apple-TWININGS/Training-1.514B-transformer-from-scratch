#!/bin/bash
# 批量 SFT 的 GPU 排队与执行。**默认不跑训练** —— 只做预检 + 显存实测，然后停下等人点头。
#
# 四条硬约束，每条都对应本项目的一次实测：
#
#   1. **起之前先确认卡上没别人。** 容器 OOM 杀的是**最大消费者**，所以问题不是
#      「我占多少」而是「我会不会把别人变成第二名」。判据要按**卡上实际有几个进程**
#      来算，不能只看 GPU_OWNER —— 实测卡上出现过三个进程而这个文件根本不存在。
#   2. **GPU_OWNER 的写与清两处都要复核。** 实测「杀外层 shell 不会杀掉已 detach 的
#      子进程」—— 只靠脚本退出清文件，会留下「文件说有人、实际没人」的假占用，
#      把后面所有任务永久卡死。清之前核 `kill -0` **且** `/proc/<pid>/cmdline`。
#   3. **pid 复用**：`kill -0` 对复用的 pid 也返回 0，所以必须连带核 cmdline。
#   4. **训练开关是显式的 `--go`。** 不给就只跑到显存实测那一步。
#
# 用法：
#   bash sft_bulk_run.sh                 # 预检 + 显存实测（20 步 @ batch 48），然后退出
#   bash sft_bulk_run.sh --go            # 预检通过后跑完两个臂 + 四项评测
#   bash sft_bulk_run.sh --preflight     # 只预检，不占显存
#   bash sft_bulk_run.sh --preflight --allow-others   # 明知有别的进程仍要看预检结论
set -u
export PATH=/root/miniconda3/bin:$PATH
export PYTHONIOENCODING=utf-8

T=/root/autodl-tmp
R=$T/Training-a-transformer-from-scratch
OUT=$T/sft-bulk
OWNER=$T/GPU_OWNER
QID=$(cat $T/l-s2/queue.pid 2>/dev/null || echo "")
BASE=checkpoints/runs/e1e04d0216beee28.pt
EVAL=research/results/pilot-l-cloze-val.json
LOG=$OUT/run-sft.log
mkdir -p "$OUT"
cd "$R" || exit 1
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# pid 真的还活着吗：kill -0 + cmdline 双核（防 pid 复用）
alive_with() {
  [ -n "${1:-}" ] || return 1
  kill -0 "$1" 2>/dev/null || return 1
  tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -qE -- "$2"
}
owner_pid(){ [ -f "$OWNER" ] && grep -o 'pid=[0-9]*' "$OWNER" | head -1 | cut -d= -f2; }

preflight() {
  local bad=0
  echo "──── 预检 ────" | tee -a "$LOG"
  if alive_with "$QID" "l_s2_queue|research\.sweep"; then
    echo "  X L 档队列(pid=$QID)仍在跑 —— 不许起" | tee -a "$LOG"; bad=1
  else
    echo "  OK L 档队列不在（pid=$QID 已失效）" | tee -a "$LOG"
  fi
  if [ -f "$OWNER" ]; then
    local op; op=$(owner_pid)
    if alive_with "$op" "sft_bulk_run|research\."; then
      echo "  X GPU_OWNER 非空且 pid=$op 还活着 —— 不许起" | tee -a "$LOG"; bad=1
    else
      echo "  ! GPU_OWNER 是假占用（pid=$op 已死/已复用）—— 人工确认后可 rm" | tee -a "$LOG"
    fi
  else
    echo "  OK GPU_OWNER 不存在" | tee -a "$LOG"
  fi
  local others
  others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ' | grep -v "^$QID$" | grep -c . || true)
  if [ "${others:-0}" -gt 0 ] && [ "${ALLOW_OTHERS:-0}" != "1" ]; then
    echo "  X 卡上除 L 档队列外还有 $others 个 GPU 进程 —— 不许起（要强行起请显式给 --allow-others）" | tee -a "$LOG"; bad=1
  else
    echo "  OK 除 L 档外没有别的 GPU 进程（others=$others allow=$ALLOW_OTHERS）" | tee -a "$LOG"
  fi
  {
    echo "  卡上现有进程："
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | sed 's/^/    /'
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader | sed 's/^/    /'
  } | tee -a "$LOG"
  return $bad
}

claim_owner() {
  cat > "$OWNER" <<EOF
pid=$$
name=$1
started=$(date '+%F %T')
cmdline_hint=sft_bulk_run.sh
note=清文件前必须 kill -0 且核 /proc/<pid>/cmdline，两条都对才清
EOF
  say "已占用 GPU_OWNER（pid=$$ name=$1）"
}

release_owner() {
  [ -f "$OWNER" ] || return 0          # 从没占过卡（例如只跑 --preflight）就别吭声
  local op; op=$(owner_pid)
  if [ "$op" != "$$" ]; then
    say "GPU_OWNER 的 pid=$op 不是本进程($$)，**不清理**（避免清掉别人的占用）"; return
  fi
  if alive_with "$op" "sft_bulk_run.sh"; then
    rm -f "$OWNER"; say "GPU_OWNER 已清（pid=$op 双核通过）"
  else
    say "! pid=$op 的 cmdline 已不是本脚本，**不清理**，留人工确认"
  fi
}
trap 'release_owner' EXIT

MODE=probe
ALLOW_OTHERS=0
for a in "$@"; do case "$a" in
  --go) MODE=full;;
  --preflight) MODE=preflight;;
  --allow-others) ALLOW_OTHERS=1;;
esac; done

if ! preflight; then say "预检未过 —— 退出"; exit 2; fi
[ "$MODE" = "preflight" ] && { say "只预检，未占卡。"; exit 0; }

claim_owner "sft-bulk-$MODE"
say "==== 显存实测：batch 48 / seq_len 512 / 20 步（单进程）===="
python - >> "$LOG" 2>&1 <<'PY'
import json, pathlib, sys
sys.path.insert(0, ".")
import torch
from research import posttrain as PT
from research.sample import resolve_tokenizer

OUT = pathlib.Path("/root/autodl-tmp/sft-bulk")
pairs = json.loads((OUT / "sft-bulk-data.json").read_text(encoding="utf-8"))["sft"]
torch.cuda.reset_peak_memory_stats()
ck, meta = PT.load_ckpt(pathlib.Path("checkpoints/runs/e1e04d0216beee28.pt"), "cuda:0")
bundle = resolve_tokenizer(meta)
r = PT.run_sft(ck, pairs, bundle, steps=20, batch=48, seq_len=512, lr=1e-4,
               warmup=5, device="cuda:0", amp="bf16", log_every=10)
res = {"config": {"batch": 48, "seq_len": 512, "steps": 20, "lr": 1e-4},
       "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
       "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
       "wall_s": r["wall_s"], "final_loss": r["final_loss"],
       "note": "单进程峰值；正式起全量前必须写清「L 档占 27.9 GB 时本进程会不会成为第二名」"}
(OUT / "vram-probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
print("  峰值 allocated %.1f MiB / reserved %.1f MiB / %.1f s / 末步 loss %.4f"
      % (res["peak_allocated_mib"], res["peak_reserved_mib"], r["wall_s"], r["final_loss"]))
PY
cat "$OUT/vram-probe.json" | tee -a "$LOG"

if [ "$MODE" != "full" ]; then
  say "显存实测完成。**训练未开始** —— 等人工点头后加 --go 重跑。"
  exit 0
fi

say "臂 A：27,406 条，batch 48，10 epoch = 5,709 步（9.999 epoch）"
python -m research.posttrain sft --init "$BASE" --out "$OUT/sft-A.pt" \
  --data "$OUT/sft-bulk-data.json" --steps 5709 --batch 48 --seq-len 512 \
  --lr 1e-4 --warmup 500 --amp bf16 --corpus corpus/wiki-330m \
  --tokenized-name char-pad32000 --eval-items "$EVAL" --device cuda:0 \
  --report "$OUT/1-sft-A.report.json" > "$OUT/sft-A.log" 2>&1
say "臂 A 结束 rc=$?；$(tail -1 "$OUT/sft-A.log")"

say "臂 B：52,406 条，batch 48，10 epoch = 10,917 步（9.999 epoch）"
python -m research.posttrain sft --init "$BASE" --out "$OUT/sft-B.pt" \
  --data "$OUT/sft-bulk-data-wiki.json" --steps 10917 --batch 48 --seq-len 512 \
  --lr 1e-4 --warmup 500 --amp bf16 --corpus corpus/wiki-330m \
  --tokenized-name char-pad32000 --eval-items "$EVAL" --device cuda:0 \
  --report "$OUT/2-sft-B.report.json" > "$OUT/sft-B.log" 2>&1
say "臂 B 结束 rc=$?；$(tail -1 "$OUT/sft-B.log")"

say "笔记探针评测（232 成品多选，走 notes_probe.score_mc_items）"
# ⚠️ 产物名必须带 sft-bulk- 前缀：同名的 notes-probe-eval.json 在仓库里是**笔记线**
#    的 5 档产物，两条线撞名时没有任何东西会报错，报告会静默读错那份。
python -m research.notes_probe_eval run --items research/results/notes-probe.json \
  --stage base="$BASE" --stage sft_bulk_A="$OUT/sft-A.pt" --stage sft_bulk_B="$OUT/sft-B.pt" \
  --device cuda:0 --amp bf16 --out-json "$OUT/sft-bulk-probe-eval.json" >> "$LOG" 2>&1
python -m research.notes_probe_eval report --eval-json "$OUT/sft-bulk-probe-eval.json" \
  --out-json "$OUT/sft-bulk-probe-mc.json" --out-md "$OUT/sft-bulk-probe-mc.md" >> "$LOG" 2>&1
say "探针评测结束 rc=$?"

say "面板拆解 + 原样样本 + 对话演示"
python -m research.sft_bulk_eval panel \
  --stage base="$BASE" --stage sft_bulk_A="$OUT/sft-A.pt" --stage sft_bulk_B="$OUT/sft-B.pt" \
  --items "$EVAL" --corpus corpus/wiki-330m --tokenized-name char-pad32000 \
  --device cuda:0 --max-new 24 --samples 6 --demo-tokens 96 \
  --train-data "$OUT/sft-bulk-data-wiki.json" \
  --out-json "$OUT/panel.json" >> "$LOG" 2>&1
say "面板结束 rc=$?"

say "ALL DONE（产物在 $OUT：1-sft-A.report.json / 2-sft-B.report.json / sft-bulk-probe-eval.json / sft-bulk-probe-mc.md / panel.json / sft-*.log / vram-probe.json）"
