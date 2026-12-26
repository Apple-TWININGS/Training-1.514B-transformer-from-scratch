#!/bin/bash
#: 逐 profile 起独立进程算篇哈希（内存用完即随进程回收），然后统一找跨 profile 重复。
set -u
T=${CKPT_DIR}/corpus-v20
W=${HOME}/xdedup
PY=${HOME}/miniconda3/bin/python
LOG=${HOME}/_xdedup_driver.log
: > "$LOG"

echo "[$(date +%H:%M:%S)] 开始逐个 profile 哈希" | tee -a "$LOG"
n=0
for prof in $(ls -d $T/*/ | xargs -n1 basename | sort); do
  [ -d "$T/$prof" ] || continue
  n=$((n+1))
  $PY ${HOME}/_hash_one.py "$prof" >> "$LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "  ❌ $prof rc=$rc（内存不足？跳过）" | tee -a "$LOG"
    rm -f "$W/$prof.npy" "$W/$prof.ntok.npy"
  fi
done
echo "[$(date +%H:%M:%S)] 哈希完成，共 $n 个 profile" | tee -a "$LOG"

echo "[$(date +%H:%M:%S)] 找跨 profile 重复" | tee -a "$LOG"
$PY - <<'PY' 2>&1 | tee -a ${HOME}/_xdedup_driver.log
import json, pathlib, time
import numpy as np
W = pathlib.Path("${HOME}/xdedup")
js = sorted(W.glob("*.json"))
profs = [p.stem for p in js]
print(f"可用的 profile：{len(profs)} 个")
Hs, Ps, offs = [], [], {}
pos = 0
for i, p in enumerate(profs):
    h = np.load(W / f"{p}.npy")
    Hs.append(h)
    Ps.append(np.full(len(h), i, dtype=np.int16))
    offs[p] = (pos, int(len(h)))
    pos += len(h)
H = np.concatenate(Hs); P = np.concatenate(Ps)
print(f"总计 {len(H):,} 篇 · 排序中…")
t0 = time.time()
order = np.argsort(H, kind="stable")
Hs2, Ps2 = H[order], P[order]
dup = np.zeros(len(Hs2), dtype=bool)
dup[1:] = (Hs2[1:] == Hs2[:-1])
print(f"重复篇 {int(dup.sum()):,} ({dup.sum()/max(1,len(Hs2))*100:.2f}%) · {time.time()-t0:.0f}s")

#: 跨 profile 组合统计
cross = {}
i, n = 0, len(Hs2)
while i < n:
    j = i + 1
    while j < n and Hs2[j] == Hs2[i]:
        j += 1
    if j - i > 1:
        ps = sorted({int(x) for x in Ps2[i:j]})
        if len(ps) > 1:
            key = "|".join(profs[x] for x in ps[:2])
            cross[key] = cross.get(key, 0) + (j - i - 1)
    i = j
dup_g = order[dup]
from collections import Counter
cnt = Counter(int(P[g]) for g in dup_g)
per = {profs[k]: int(v) for k, v in cnt.items()}
rep = {"total_docs": int(n), "dup_docs": int(dup.sum()),
       "dup_pct": round(float(dup.sum()) / max(1, n) * 100, 3),
       "per_profile_drop": dict(sorted(per.items(), key=lambda kv: -kv[1])),
       "cross_pairs_top": sorted(cross.items(), key=lambda kv: -kv[1])[:15]}
(W / "xdrop.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
np.save(W / "dup_global.npy", dup_g)
print("\n跨 profile 重复最多的组合：")
for k, v in rep["cross_pairs_top"][:10]:
    print(f"   {k:44s} {v:,} 篇")
print("\n按 profile 删除量（前 10）：")
for k, v in list(rep["per_profile_drop"].items())[:10]:
    print(f"   {k:22s} {v:,} 篇")
PY
echo "[$(date +%H:%M:%S)] DONE" | tee -a "$LOG"
