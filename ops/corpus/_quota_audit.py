"""配额达成审计：每个桶「掩码后可用 token」vs「配额」，算缺口。

回答的问题只有一个：**30B 这 30.02B token，按现在的语料能不能真的凑出来、配比能不能兑现。**

    python _quota_audit.py --out <HOME>/repo/docs/_quota_audit.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "<HOME>/repo")
from ops.corpus._masked_sampler import NEW, V20, _load_mask  # noqa: E402

EOS = 1
MIN_LEN = 64
QUOTA = pathlib.Path("<HOME>/v21/v21_quota_30B.json")
PROF = pathlib.Path("<HOME>/v21/v21_profiles.json")
EXTRA = {"ind": ["ind"], "stem_text": ["stem_text"], "instr_seed": ["instr_seed"]}


def shards_of(prof: str) -> list[pathlib.Path]:
    out = []
    for root in (V20, NEW):
        d = root / prof
        if d.is_dir():
            out += [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
    return out


def masked_tokens(shard: pathlib.Path, prof: str) -> int:
    data = np.memmap(shard, dtype=np.uint16, mode="r")
    ends = np.flatnonzero(data == EOS)
    if ends.size == 0:
        return 0
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts
    ok = lengths >= MIN_LEN
    starts, lengths = starts[ok], lengths[ok]
    m = _load_mask(prof)
    if m is not None:
        n = min(len(m), len(starts))
        starts, lengths = starts[:n][m[:n]], lengths[:n][m[:n]]
    del data
    return int(lengths.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="<HOME>/repo/docs/_quota_audit.json")
    a = ap.parse_args()

    q = json.loads(QUOTA.read_text())
    quota = q["by_bucket"]
    buckets = json.loads(PROF.read_text())
    by_bucket: dict[str, list[str]] = {}
    for p, info in buckets.items():
        b = info.get("bucket")
        if b:
            by_bucket.setdefault(b, []).append(p)

    total_q = sum(quota.values())
    rows, tot_avail = {}, 0
    for b, tok in sorted(quota.items(), key=lambda x: -x[1]):
        names = by_bucket.get(b) or EXTRA.get(b, [])
        av = 0
        for n in names:
            for s in shards_of(n):
                av += masked_tokens(s, n)
        tot_avail += av
        rows[b] = {"quota": tok, "avail": av, "cover": av / tok if tok else 0,
                   "profiles": len(names)}
        flag = "" if av >= tok else "  ← 不够"
        print(f"{b:12s} 配额 {tok/1e9:6.3f}B  可用 {av/1e9:6.3f}B  "
              f"覆盖 {av/tok*100:6.1f}%{flag}")

    print(f"\n合计  配额 {total_q/1e9:.3f}B  可用 {tot_avail/1e9:.3f}B  "
          f"覆盖 {tot_avail/total_q*100:.1f}%")
    short = [b for b, r in rows.items() if r["avail"] < r["quota"]]
    print("凑不满的桶:", short or "无")

    out = {"total_quota": total_q, "total_avail": tot_avail,
           "coverage": tot_avail / total_q, "short": short, "buckets": rows}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("→", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
