#!/bin/bash
# 合并 v10-t050 + v11 的 8 个 md_* + v12 的 3 个 ML profile → corpus-v13
#
# 为什么只建软链：三个源目录里的 bin 都已经过各自的闸，
# v11/v12 本身就是「软链 + manifest」，合并只是把三份清单拼起来。
# **不复制任何字节**，磁盘 15 GB 够用（软链几乎不占空间）。
set -u
T=/root/autodl-tmp
PY=/root/miniconda3/bin/python
OUT=$T/corpus-v13

echo "════ ① 建目录 + 软链 ════"
rm -rf $OUT
mkdir -p $OUT

$PY - <<'PY'
import json, pathlib, os

T = pathlib.Path("/root/autodl-tmp")
OUT = T / "corpus-v13"

#: 三份源清单
srcs = [
    T / "corpus-v10-t050" / "manifest.json",   # 53 profile 基础
    T / "corpus-v11" / "manifest.json",         # 61 = 53 + 8 md_*
    T / "corpus-v12" / "manifest.json",         # 56 = 53 + 3 ml
]
man = {}
for s in srcs:
    m = json.loads(s.read_text(encoding="utf-8"))
    for name, info in m["profiles"].items():
        #: 同一个 profile 在三份清单里重复出现时，取第一份（内容相同）
        if name not in man:
            man[name] = info

print(f"  合并后 profile 数: {len(man)}")

#: 找出每个 profile 的实际 shard 路径（优先 v11，再 v12，最后 v10-t050）
def find_bins(name):
    for d in ("corpus-v10-t050", "corpus-v11", "corpus-v12"):
        p = T / d / name
        if p.is_dir():
            bs = sorted(p.glob("*.bin"))
            if bs:
                return bs
    return []

made = 0
missing = []
for name in sorted(man):
    d = OUT / name
    d.mkdir(exist_ok=True)
    bins = find_bins(name)
    if not bins:
        missing.append(name)
        continue
    for b in bins:
        link = d / b.name
        if not link.exists():
            link.symlink_to(os.path.realpath(b))
        made += 1
print(f"  建软链 {made} 个 · 找不到 bin 的 profile: {missing if missing else '无'}")

#: 写合并 manifest
tot = sum(v["train_tokens"] for v in man.values())
payload = {
    "eos": 1, "vocab_size": 65536,
    "tokenizer": "/root/autodl-tmp/tokenizer65k/tokenizer.json",
    "profiles": man,
    "total_train_tokens": tot,
    "total_bytes": tot * 2,
    "dedup_method": ("组合：v10-t050（16-gram 内容定址 + 贪婪孪生修正 + 段级去重）"
                     " + v11（corpus-md 8 类，分文体判据，R1 2.0969%）"
                     " + v12（ML 知识 3 类，内容验证通过）"),
    "dedup_residual_rate": ("v11 侧 R1 2.0969%（1/64 口径）；"
                            "v12 侧 arxiv_ml/ml_en/ml_zh 均为 0.000000%/0.010000%；"
                            "三份合并后**未重跑联合闸**"),
    "note": ("corpus-v13 = v10-t050 ⊕ v11(md_* 8类) ⊕ v12(ML 3类)。"
             "**只建软链，未复制字节。** "
             "⚠️ 三份之间的跨组重复未测（v11 与 v12 各自与 v10-t050 比过，但没互相比）。"),
    "dedup_checked": None,
}
payload.pop("dedup_checked")   #: 明确不写这个字段
(OUT / "manifest.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"  → {OUT}/manifest.json  {len(man)} profile · {tot/1e9:.4f}B token")

#: 新增的 11 个 profile
base = set(json.loads((T / "corpus-v10-t050" / "manifest.json")
                      .read_text(encoding="utf-8"))["profiles"])
new = sorted(set(man) - base)
print(f"\n  新增 {len(new)} 个 profile:")
for n in new:
    print(f"    {n:14s} {man[n]['train_tokens']/1e6:9.1f}M token")
PY

echo
echo "════ ② 验收 ════"
$PY - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp")
OUT = T / "corpus-v13"
m = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
bad = dangling = zero = 0
tot = 0
for name, info in m["profiles"].items():
    d = OUT / name
    links = list(d.glob("*.bin"))
    act = 0
    for x in links:
        if x.exists():
            act += x.stat().st_size
        else:
            dangling += 1
    act //= 2
    tot += act
    if act == 0:
        zero += 1
    elif abs(act - info["train_tokens"]) > max(1000, act * 0.001):
        bad += 1
        print(f"  ❌ {name}: 记 {info['train_tokens']:,} 实 {act:,}")
print(f"  账目：记 {m['total_train_tokens']/1e9:.4f}B · 实 {tot/1e9:.4f}B · "
      f"{'✅' if abs(tot-m['total_train_tokens']) < tot*0.001 else '❌'}")
print(f"  空 profile {zero} · 账目不符 {bad} · 悬空软链 {dangling}")
print(f"  dedup_checked: {'有（不应该）' if 'dedup_checked' in m else '✅ 没有'}")
PY

echo
df -h $T | tail -1

