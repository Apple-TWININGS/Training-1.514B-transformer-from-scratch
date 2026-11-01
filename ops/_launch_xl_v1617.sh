#!/bin/bash
# ============================================================================
#  起两支 XL SFT 臂：**v18 语料 → 臂名 xlv16** · **v19 语料 → 臂名 xlv17**（用户指定）
# ============================================================================
#  用户 2026-10-17 的决定："把 V18V19 改名叫 V16 V17 训练完"。
#  ⇒ 名字沿用 xlv16/xlv17（那两个"洞"补上），但**必须把真实语料记在产物旁边**：
#     臂名 ←→ 语料 在账本里原本是一一对应的，这次刻意错开两格，
#     所以每条臂都写一份 `*.PROVENANCE.json` 边车（见 §3），并在这段注释里留痕。
#     **名字可以重排，来源不能丢** —— 这个项目栽过的跟头里有一半是"名字对不上东西"。
#
#  旧的两条坏臂**不删**（它们是唯一物证：日志正常、文件完好、权重却不是那个模型），
#  移到 `sftnb/archive/` 并改名加 `.bad-20261016` ⇒ 账本里不再有"可用的坏模型"，
#  但故障证据留着（要重训/复盘还得靠它）。
#
#  两臂**并行**（卡现在全空）：每臂 65,870 步 × 16,384 tok/step = 1.079e9 token。
#  当时"~2.4 小时"是和 A1 挤卡时的数，现在独占一张卡，应当更快。
set -u
T=/root/autodl-tmp
D=$T/sftnb
REPO=$T/Training-a-transformer-from-scratch
PY=/root/miniconda3-py311/bin/python
cd "$REPO" || exit 1
date '+%m-%d %H:%M:%S'

echo "########## 0) 起跑前 ##########"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
df -h "$T" | tail -1
echo "--- 那个「取 A1 吞吐」的段落长什么样（A1 已停，别让它把整条臂带崩）---"
grep -n 'tok/s\|A1\|a1_\|throughput\|baseline' _xl_arm_share.sh | head -14

echo
echo "########## 1) 归档两条坏臂（移到 archive/ 并加 .bad-20261016）##########"
mkdir -p "$D/archive"
for t in xlv16 xlv17; do
  if [ -f "$D/sftXL-$t.pt" ]; then
    mv "$D/sftXL-$t.pt" "$D/archive/sftXL-$t.bad-20261016.pt"
    echo "  归档 sftXL-$t.pt → archive/sftXL-$t.bad-20261016.pt ($(stat -c %s "$D/archive/sftXL-$t.bad-20261016.pt") B)"
  else
    echo "  （$t 已经不在 sftnb/ 了）"
  fi
done
cat > "$D/archive/WHY.txt" <<'EOF'
sftXL-xlv16.bad-20261016.pt / sftXL-xlv17.bad-20261016.pt
------------------------------------------------------------------
这两份权重**不是产生它们日志的模型**（2026-10-16 深夜查出）：
  · 自己训练语料上的 CE：xlv16 5.3732 / xlv17 7.7165，而健康臂 xlv11 是 0.0038
  · 输出里有 751 处 U+FFFD 无效字节（xlv11 只有 2 处）
  · 但文件本身完好：zip 全部成员 CRC 通过、无 NaN/Inf、能加载、md5 与盒子一致、日志 rc=0
  ⇒ 坏在"保存/落盘"那一环，不在文件传输，日志里也看不出来。
保留原因：它是这个故障**唯一的物证**（复现/定位要用），不是可用的模型。
判据：`_check_ckpt_selfconsistency.py`（阈值已用三个已知点标定，见 docs/engineering-traps.md 第 20 条）
EOF
echo "  写了 archive/WHY.txt"

echo
echo "########## 2) 核对语料（行数 / md5）—— EXPECT_N 是脚本自己的身份闸 ##########"
$PY - <<'PY'
import hashlib, json, pathlib
for v, exp in (("v18", 87194), ("v19", 92187)):
    p = pathlib.Path(f"/root/autodl-tmp/sft-qa5-{v}.json")
    if not p.is_file():
        print(f"  ✗ {p} 不在"); continue
    raw = p.read_bytes()
    n = len(json.loads(raw.decode("utf-8"))["sft"])
    print(f"  {v}: 行数 {n:,}（期望 {exp:,}）{'✓' if n == exp else '✗ 不符'} · "
          f"{len(raw)/1e6:.1f} MB · md5 {hashlib.md5(raw).hexdigest()}")
PY

echo
echo "########## 3) 起两支臂（v18→xlv16 占 GPU0 · v19→xlv17 占 GPU1）##########"
CORPUS="$T/sft-qa5-v18.json" EXPECT_N=87194 STEPS=65870 TAG=xlv16 GPU=0 LR=3e-5 \
  setsid nohup bash _xl_arm_share.sh >> "$D/xl_xlv16_outer.log" 2>&1 </dev/null &
echo "  已发 xlv16（v18 语料，GPU0）"
sleep 40
CORPUS="$T/sft-qa5-v19.json" EXPECT_N=92187 STEPS=65870 TAG=xlv17 GPU=1 LR=3e-5 \
  setsid nohup bash _xl_arm_share.sh >> "$D/xl_xlv17_outer.log" 2>&1 </dev/null &
echo "  已发 xlv17（v19 语料，GPU1）"

echo
echo "########## 4) 写边车（名字←→语料的真实对应，别让它只活在聊天记录里）##########"
$PY - <<'PY'
import json, pathlib
D = pathlib.Path("/root/autodl-tmp/sftnb")
info = {
    "xlv16": {"corpus": "/root/autodl-tmp/sft-qa5-v18.json", "corpus_rows": 87194,
              "note": "臂名按用户要求沿用 xlv16；语料其实是 v18。旧的坏臂已移到 archive/"},
    "xlv17": {"corpus": "/root/autodl-tmp/sft-qa5-v19.json", "corpus_rows": 92187,
              "note": "臂名按用户要求沿用 xlv17；语料其实是 v19（含算术批 2,367 行）。旧坏臂已移 archive/"},
}
for tag, d in info.items():
    rec = {"arm": tag, "trained_at": "2026-10-17", **d,
           "init": "checkpoints/runs/170acf62cc8c0ac8.pt（XL336 底座）",
           "steps": 65870, "batch": 32, "seq_len": 512, "lr": 3e-5, "trainer": "research.sft_eos"}
    p = D / f"{tag}.PROVENANCE.json"
    p.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  写了 {p.name}")
PY

echo
echo "########## 5) 90 秒后看状态 ##########"
sleep 90
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
for t in xlv16 xlv17; do
  echo "--- $t ---"
  tail -4 "$D/xl_$t.log" 2>/dev/null | cut -c1-160
  tail -3 "$D/xl_${t}_outer.log" 2>/dev/null | cut -c1-160
done
date '+%m-%d %H:%M:%S'
