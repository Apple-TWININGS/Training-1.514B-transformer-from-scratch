"""对旧语料（这些臂实际训练用的那批）跑与 v20 完全相同的度量，做直接对比。

要回答的问题
------------
用户记得「预训练阶段就检出重复」——那不是 SFT 的问题，是上游语料的问题。
所以拿旧语料（corpus-65k / corpus-clean）与 v20 用**同一口径**量：

    · 8-gram 唯一率（1 - 该值 = 复读率）
    · 段落级/文档级精确重复（这里用「分片内 2KB 窗口」粗代）

抽样方式与 audit_v20 一致：每分片 6 个 2000-token 窗口。
"""
from __future__ import annotations

import json
import pathlib
import random
import time

import numpy as np

OUT = pathlib.Path("/root/audit_old.json")
WIN = 2000
WINS = 6
SEED = 20261028
TARGETS = [
    ("旧 corpus-65k", pathlib.Path("/root/autodl-tmp/corpus-65k")),
    ("旧 corpus-clean", pathlib.Path("/root/autodl-tmp/corpus-clean")),
    ("旧 skypile_worker", pathlib.Path("/root/autodl-tmp/skypile_worker")),
]


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def audit(path: pathlib.Path, rng):
    bins = sorted(path.rglob("*.bin"))
    if not bins:
        return None
    wins = []
    for b in bins[:60]:
        try:
            n = b.stat().st_size // 2
            if n < WIN + 2:
                continue
            mm = np.memmap(b, dtype=np.uint16, mode="r")
            for _ in range(WINS):
                off = rng.randrange(0, n - WIN - 1)
                wins.append(mm[off:off + WIN].astype(np.uint64))
            del mm
        except Exception:  # noqa: BLE001
            continue
    if not wins:
        return None
    arr = np.concatenate(wins)
    g = arr[0:len(arr) - 8]
    h = np.zeros(len(g), dtype=np.uint64)
    for k in range(8):
        h = h * np.uint64(1000003) + arr[k:k + len(h)]
    uniq = float(np.unique(h).size / max(1, len(h)))
    return {"bins": len(bins), "sampled_tokens": int(len(arr)),
            "uniq8": round(uniq, 4), "rep_rate_pct": round((1 - uniq) * 100, 2)}


def main():
    rng = random.Random(SEED)
    out = {}
    for name, p in TARGETS:
        if not p.is_dir():
            continue
        r = audit(p, rng)
        if r:
            out[name] = r
            say(f"  {name:18s} 分片 {r['bins']:3d} · 采样 {r['sampled_tokens']:7,d} tok · "
                f"唯一8g {r['uniq8']:.4f} → 复读率 {r['rep_rate_pct']:.1f}%")
    #: v20 的数字（上一轮审计结果）
    try:
        v20 = json.load(open("/root/audit_v20.json"))
        out["v20（新）"] = {"uniq8": v20["cross_prof_uniq8"],
                            "rep_rate_pct": round((1 - v20["cross_prof_uniq8"]) * 100, 2)}
        say(f"  {'v20（新）':18s} 唯一8g {v20['cross_prof_uniq8']:.4f} → "
            f"复读率 {(1-v20['cross_prof_uniq8'])*100:.1f}%（上一轮抽样）")
    except Exception:  # noqa: BLE001
        pass
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"写出 {OUT}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
