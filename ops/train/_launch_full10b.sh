#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════
# 在 b1b 上起 **10B token 正式训练**（从零，500M，平衡配比）
#
# 语料来源（**都在 b1b 本地，不用传**）：
#   · corpus-smoke   3.049B  我们清洗过的中文（44.9% 留存 + 篇内重复闸 12%）
#   · corpus-65k    47   GB  原有的 40 profile（选好的那几路，软链，不复制）
#
# 排除（今天验证过的毒药）：
#   · code     —— 压缩成一行的 JS（换行 0、括号 3.85%）
#   · tool2    —— 模板化增广，篇内 4-gram 重复 100%
#
# 配比（--mix 显式指定，不用存量比例）：
#   中文 40% · 代码 28% · 英文 20% · 数学 8% · 小说/对话 4%
#
# 检查点：每 1B token 一次，保留 10 个（10B 正好 10 个，约 20 GB）
#   ⚠️ 磁盘 69 GB 空闲，够
# ═══════════════════════════════════════════════════════════════════════════
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python
OUT=$T/corpus-full

echo "════ ① 建 corpus-full（软链，不复制）════"
$PY - <<'PY'
import json, pathlib

T = pathlib.Path("/root/autodl-tmp")
OUT = T / "corpus-full"
OUT.mkdir(exist_ok=True)

#: 文体 → 目标占比
TARGET = {"zh": 0.40, "code": 0.28, "en": 0.20, "math": 0.08, "aux": 0.04}

#: (来源目录, profile 名, 文体)。**排除 code 和 tool2**
PLAN = []
for p in ["novel", "news", "dialogue", "ic2_lit", "ic2_film", "ic2_tech", "ic2_news"]:
    PLAN.append((T / "corpus-65k", p, "aux" if p == "dialogue" else "zh"))
for p in ["zh"]:
    PLAN.append((T / "corpus-65k", p, "zh"))
for p in ["en"]:
    PLAN.append((T / "corpus-65k", p, "en"))
for p in ["code_plus", "cpp_plus", "java_plus", "go_plus"]:
    PLAN.append((T / "corpus-65k", p, "code"))
for p in ["math_plus"]:
    PLAN.append((T / "corpus-65k", p, "math"))

profs: dict[str, dict] = {}
by_genre: dict[str, list[str]] = {}

#: ① 我们自己的干净中文（corpus-smoke 里 28 个 profile）
for d in sorted((T / "corpus-smoke").iterdir()):
    if not d.is_dir():
        continue
    bins = [b for b in sorted(d.glob("*.bin")) if b.is_file() or b.is_symlink()]
    if not bins:
        continue
    shards = []
    tot = 0
    for b in bins:
        n = b.stat().st_size // 2
        shards.append({"file": b.name, "tokens": n})
        tot += n
    profs[d.name] = {"train_tokens": tot, "shards": shards}
    by_genre.setdefault("zh", []).append(d.name)

#: ② corpus-65k 里选定的 profile（软链整个目录）
for root, name, genre in PLAN:
    sdir = root / name
    if not sdir.is_dir():
        print(f"  ⚠️ 跳过 {name}（{sdir} 不存在）")
        continue
    bins = [b for b in sorted(sdir.glob("*.bin")) if b.is_file()]
    if not bins:
        print(f"  ⚠️ 跳过 {name}（没有 bin）")
        continue
    d = OUT / name
    d.mkdir(exist_ok=True)
    shards = []
    tot = 0
    for b in bins:
        link = d / b.name
        if not link.exists():
            link.symlink_to(b)
        n = b.stat().st_size // 2
        shards.append({"file": b.name, "tokens": n})
        tot += n
    profs[name] = {"train_tokens": tot, "shards": shards}
    by_genre.setdefault(genre, []).append(name)

#: ③ corpus-smoke 的 profile 也要把 bin 软链进 OUT
for d in sorted((T / "corpus-smoke").iterdir()):
    if not d.is_dir():
        continue
    dst = OUT / d.name
    dst.mkdir(exist_ok=True)
    for b in d.glob("*.bin"):
        link = dst / b.name
        if not link.exists():
            link.symlink_to(b)

total = sum(v["train_tokens"] for v in profs.values())
gsum = {g: sum(profs[n]["train_tokens"] for n in ns if n in profs)
        for g, ns in by_genre.items()}

#: ④ 算 --mix 权重：让每个文体的总权重 = TARGET[genre]
mix = {}
for g, ns in by_genre.items():
    tgt = TARGET.get(g, 0.04)
    gtok = gsum.get(g, 0)
    if gtok <= 0:
        continue
    for n in ns:
        if n not in profs:
            continue
        mix[n] = tgt * profs[n]["train_tokens"] / gtok
s = sum(mix.values())
mix = {k: v / s for k, v in mix.items()}

man = {"eos": 1, "vocab_size": 65536,
       "tokenizer": str(T / "tokenizer65k" / "tokenizer.json"),
       "profiles": profs, "total_train_tokens": total, "total_bytes": total * 2,
       "mix_actual": {k: round(v, 4) for k, v in mix.items()},
       "note": "从零训 10B：自有干净中文 + corpus-65k 选好的 en/code/math/novel；"
               "排除 code(压缩JS) 与 tool2(模板)"}
(OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
print(f"  {len(profs)} profile · **{total/1e9:.3f}B token**")
print("  按文体:")
for g, v in sorted(gsum.items(), key=lambda kv: -kv[1]):
    print(f"    {g:5s} {v/1e9:6.3f}B ({v/max(total,1)*100:5.1f}%) 目标 {TARGET.get(g,0)*100:.0f}%")
bad = 0
for p, info in profs.items():
    for sh in info["shards"]:
        if not (OUT / p / sh["file"]).exists():
            bad += 1
print(f"  路径自检: {'✓ 全通' if bad == 0 else f'✗ {bad} 个坏'}")
#: --mix 字符串落盘，供 shell 读
(T / "_mix.txt").write_text(",".join(f"{k}:{v:.5f}" for k, v in mix.items()),
                            encoding="utf-8")
PY

echo
echo "════ ② 起 10B 训练（每 1B token 存一次，保留 10）════"
MIX=$(cat $T/_mix.txt)
echo "  mix 长度 ${#MIX} 字符"
mkdir -p $T/pretrain500/full
rm -f $T/_full.log
cd $T
setsid nohup env CUDA_VISIBLE_DEVICES=0 \
  /root/miniconda3/bin/torchrun --nproc_per_node=1 --master_port=29531 \
  $T/_continue_train_ddp.py --scratch --corp $OUT --mix "$MIX" \
  --tokens 10e9 --lr 3e-4 --warmup 2000 \
  --seq 2048 --batch 4 --accum 2 \
  --save-every 999999 --save-every-tokens 1e9 --keep 10 \
  --ckpt-prompts 5 --tag FULL10B --out-dir $T/pretrain500/full \
  > $T/_full.log 2>&1 < /dev/null &
sleep 100
echo "--- 日志 ---"
grep -vE 'torch.distributed.run|OMP_NUM|^\s*$' $T/_full.log | tail -18
echo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
df -h $T | tail -1
