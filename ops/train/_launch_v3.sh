#!/bin/bash
# 最终：重建 corpus-v3（30 profile + 自有中文）→ 起 10B 训练
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python
OUT=$T/corpus-v3

echo "════ ① 重建 corpus-v3 ════"
$PY - <<'PY'
import json, pathlib

T = pathlib.Path("/root/autodl-tmp")
OUT = T / "corpus-v3"
OUT.mkdir(exist_ok=True)

#: 文体归类
GEN = {
    "code_plus":"code","cpp_plus":"code","cpp_plus3":"code","java_plus":"code",
    "java_plus3":"code","go_plus":"code","jihu_java":"code","jihu_cpp":"code",
    "jihu_c":"code",
    "en":"en","en_plus3":"en","cosmopedia":"en",
    "math_plus":"math","math2":"math","mathwp":"math","math_numina":"math",
    "math_mdmath":"math",
    "novel":"zh","news":"zh","ic2_lit":"zh","ic2_film":"zh","ic2_tech":"zh",
    "ic2_news":"zh","wiki_zh":"zh","wiki2":"zh","qa":"zh","qa2":"zh",
    "dialogue":"zh","forum":"zh","med":"zh","med2":"zh","tool":"zh",
    "zh_extra":"zh",
}
TARGET = {"zh":0.40, "code":0.28, "en":0.20, "math":0.08}

profs: dict[str, dict] = {}
by_genre: dict[str, list[str]] = {}

#: ① corpus-clean（过滤后，扁平 <name>.bin）
for f in sorted((T / "corpus-clean").glob("*.bin")):
    name = f.stem
    d = OUT / name
    d.mkdir(exist_ok=True)
    link = d / f.name
    if not link.exists():
        link.symlink_to(f)
    n = f.stat().st_size // 2
    profs[name] = {"train_tokens": n, "shards": [{"file": f.name, "tokens": n}]}
    by_genre.setdefault(GEN.get(name, "zh"), []).append(name)

#: ② 自有干净中文（corpus-smoke，目录结构 root/<prof>/<bin>）
for d0 in sorted((T / "corpus-smoke").iterdir()):
    if not d0.is_dir():
        continue
    bins = [b for b in sorted(d0.glob("*.bin"))]
    if not bins:
        continue
    d = OUT / d0.name
    d.mkdir(exist_ok=True)
    shards, tot = [], 0
    for b in bins:
        link = d / b.name
        if not link.exists():
            link.symlink_to(b)
        n = b.stat().st_size // 2
        shards.append({"file": b.name, "tokens": n})
        tot += n
    profs[d0.name] = {"train_tokens": tot, "shards": shards}
    by_genre.setdefault("zh", []).append(d0.name)

total = sum(v["train_tokens"] for v in profs.values())
gsum = {g: sum(profs[n]["train_tokens"] for n in ns if n in profs)
        for g, ns in by_genre.items()}

mix = {}
for g, ns in by_genre.items():
    tgt = TARGET.get(g, 0.04)
    gtok = max(gsum.get(g, 0), 1)
    for n in ns:
        if n in profs:
            mix[n] = tgt * profs[n]["train_tokens"] / gtok
s = sum(mix.values())
mix = {k: v / s for k, v in mix.items()}

man = {"eos": 1, "vocab_size": 65536,
       "tokenizer": str(T / "tokenizer65k" / "tokenizer.json"),
       "profiles": profs, "total_train_tokens": total, "total_bytes": total * 2,
       "mix_actual": {k: round(v, 4) for k, v in mix.items()},
       "note": "v3：30 profile，全部过文体判据 + 跨集 MinHash；zh 偏科由 --mix 压到 40%"}
(OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
print(f"  {len(profs)} profile · **{total/1e9:.3f}B token**")
for g, v in sorted(gsum.items(), key=lambda kv: -kv[1]):
    actual = sum(mix[n] for n in by_genre[g] if n in mix) * 100
    print(f"    {g:5s} 存量 {v/1e9:6.3f}B ({v/max(total,1)*100:5.1f}%) "
          f"→ 训练 {actual:4.1f}% (目标 {TARGET.get(g,0)*100:.0f}%)")
bad = sum(1 for p, info in profs.items() for sh in info["shards"]
          if not (OUT / p / sh["file"]).exists())
print(f"  路径自检: {'✓ 全通' if bad == 0 else f'✗ {bad} 坏'}")
(T / "_mix_v3.txt").write_text(",".join(f"{k}:{v:.5f}" for k, v in mix.items()),
                               encoding="utf-8")
PY

echo
echo "════ ② 起训练 ════"
MIX=$(cat $T/_mix_v3.txt)
TOKS=$($PY -c "
import json
m=json.load(open('$OUT/manifest.json'))
print(f'{min(m[\"total_train_tokens\"], int(10e9)):.0f}')")
echo "  预算 $TOKS token · mix ${#MIX} 字符"
mkdir -p $T/pretrain500/v3 && rm -f $T/_v3.log
cd $T
setsid nohup env CUDA_VISIBLE_DEVICES=0 \
  /root/miniconda3/bin/torchrun --nproc_per_node=1 --master_port=29541 \
  $T/_continue_train_ddp.py --scratch --corp $OUT --mix "$MIX" \
  --tokens "$TOKS" --lr 3e-4 --warmup 2000 \
  --seq 2048 --batch 4 --accum 2 \
  --save-every 999999 --save-every-tokens 1e9 --keep 10 \
  --ckpt-prompts 5 --tag V3 --out-dir $T/pretrain500/v3 \
  > $T/_v3.log 2>&1 < /dev/null &
sleep 110
echo "--- 日志 ---"
grep -vE 'torch.distributed.run|OMP_NUM|^\s*$' $T/_v3.log | grep -E '语料|从零|每步|基线|step [0-9,]+/' | head -10
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
df -h $T | tail -1
