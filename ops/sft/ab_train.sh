#!/bin/bash
# A/B 训练 + 对比（2026-11-12）
#
# 目的：验证「115 万条（A）vs 精选 75 万条（B）」哪个更好。
# 除数据外，两次跑法**完全一致**：同一个 init、同一套超参、同样 LoRA、同样回放。
#
# 用法：
#   bash ops/sft/ab_train.sh /root/autodl-tmp/ckpt_31b_v2/latest.pt
#   bash ops/sft/ab_train.sh <ckpt> --arm b      # 只跑 B
#   bash ops/sft/ab_train.sh <ckpt> --dry        # 只打印命令
#
set -u
INIT="${1:-/root/autodl-tmp/ckpt_31b_v2/latest.pt}"
ARM="ab"
DRY=0
shift || true
for arg in "$@"; do
  case "$arg" in
    --arm=*) ARM="${arg#*=}" ;;
    --dry) DRY=1 ;;
  esac
done

OUT=/root/autodl-tmp/sft_ab
SFT_A=/root/autodl-tmp/sft/sft_general_v3.json     # 115 万条（含全部）
SFT_B=/root/autodl-tmp/sft/sft_general_v5.json     # 精选 ~70 万条
REPLAY=/root/autodl-tmp/corpus-v21/mnbvc_clean/mnbvc_a_000.bin
MIX='{"tool":2.0,"format":3.0,"refusal":3.0,"safety":2.0,"eq":2.0,
      "cot_math":1.0,"cot_zh*":1.5,"logic_cot_zh":1.5,"code*":1.5,
      "law_qa":0.25,"contract":0.5,"medical*":0.5,"baike_qa":1.2,
      "novel_persona":1.0,"tsinghua*":1.5,"default":1.0}'
COMMON="--epochs 1 --batch 48 --seq 384 --lr 1e-5 --warmup 200 \
        --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
        --replay-bin $REPLAY --replay-ratio 0.12 \
        --eval-every 2000 --eval-rows 2000 --log-every 50"

run_one() {
  local name="$1" sft="$2"
  if [ ! -f "$sft" ]; then
    echo "❌ 缺数据 $sft"
    return 1
  fi
  local cmd="/root/miniconda3/bin/python -u /root/repo/ops/train/_sft_ab_train.py \
      --init $INIT --sft $sft --out $OUT/${name}.pt \
      --mix '$MIX' $COMMON"
  echo "── $name ──"
  echo "$cmd"
  if [ "$DRY" = "1" ]; then return 0; fi
  mkdir -p "$OUT"
  eval "$cmd" 2>&1 | tee "$OUT/${name}.train.log"
}

if [ "$ARM" = "ab" ] || [ "$ARM" = "a" ]; then run_one A_full_1150k "$SFT_A"; fi
if [ "$ARM" = "ab" ] || [ "$ARM" = "b" ]; then run_one B_curated_700k "$SFT_B"; fi

if [ "$DRY" = "1" ]; then echo "（dry，未训练）"; exit 0; fi

#: 评测：严格 + 宽松（内容分）两套口径
for n in A_full_1150k B_curated_700k; do
  [ -f "$OUT/$n.pt" ] || continue
  echo "── 评测 $n ──"
  /root/miniconda3/bin/python -u /root/repo/ops/eval/bench_v3.py \
      --ckpt "$OUT/$n.pt" --out "$OUT/$n.strict.json" 2>&1 | tail -5
  BENCH_IGNORE_LEN=1 BENCH_IGNORE_FMT=1 BENCH_CODE_RELAXED=1 \
    /root/miniconda3/bin/python -u /root/repo/ops/eval/bench_v3.py \
      --ckpt "$OUT/$n.pt" --out "$OUT/$n.relaxed.json" 2>&1 | tail -5
done

#: 对比表
/root/miniconda3/bin/python - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]
rows = []
for p in sorted(glob.glob(os.path.join(out, "*.relaxed.json"))):
    n = os.path.basename(p).replace(".relaxed.json", "")
    rel = json.load(open(p, encoding="utf-8"))
    stp = os.path.join(out, f"{n}.strict.json")
    st = json.load(open(stp, encoding="utf-8")) if os.path.isfile(stp) else {}
    rows.append((n, st.get("score"), rel.get("score"),
                 st.get("dims") or {}, rel.get("dims") or {}))
print(f"{'实验':<18}{'严格':>8}{'内容':>8}")
for n, s1, s2, _d1, _d2 in rows:
    print(f"{n:<18}{s1 if s1 is not None else '-':>8}{s2 if s2 is not None else '-':>8}")
json.dump([{"name": n, "strict": s1, "relaxed": s2} for n, s1, s2, _a, _b in rows],
          open(os.path.join(out, "compare.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"\n写入 {out}/compare.json")
PY
