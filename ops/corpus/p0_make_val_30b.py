"""P0 重建验证集：按 **30B 训练口径**（v21_quota_30B.json 的 by_bucket）对齐。

为什么重做
----------
worker 的 `p0_make_val_masked.py` 用的是 `v21_plan.json`（10 桶 / 28.31B 旧口径），
而 30B 训练用的是 `v21_quota_30B.json`（13 桶 / 30.02B）。两套口径的差别：
  · en_other：val 2.61% vs 训练 7.72%（**少 3 倍**）
  · zh_web  ：val 45.21% vs 训练 38.64%（高 6.6 个点）
  · ind / instr_seed / stem_text：val 里**完全没有**（训练占 1.79%）
用旧 val 量英文/增量桶的 loss，等于用错的尺子。

另一个缺陷：旧脚本桶内按 profile **顺序吃满**（谁在列表前面谁全占），
不是按 kept_tokens 加权 → 桶内偏科。这里改成每个 profile 独立设阈值。

    python p0_make_val_30b.py \
        --quota /root/v21/v21_quota_30B.json \
        --profiles /root/v21/v21_profiles.json \
        --out /root/autodl-tmp/val/v21b --tokens 100000000 --seed 20261102
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "/root/repo")
from ops.corpus._masked_sampler import NEW, V20, _load_mask  # noqa: E402

EOS = 1
MIN_LEN = 64


def shards_of(prof: str) -> list[pathlib.Path]:
    out = []
    for root in (V20, NEW):
        d = root / prof
        if d.is_dir():
            out += [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
    return out


def index_of(shard: pathlib.Path, prof: str):
    data = np.memmap(shard, dtype=np.uint16, mode="r")
    ends = np.flatnonzero(data == EOS)
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts
    ok = lengths >= MIN_LEN
    starts, lengths = starts[ok], lengths[ok]
    mask = _load_mask(prof)
    if mask is not None:
        n = min(len(mask), len(starts))
        starts, lengths = starts[:n][mask[:n]], lengths[:n][mask[:n]]
    return starts, lengths, data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota", required=True)
    ap.add_argument("--profiles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=100_000_000)
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--slack", type=float, default=1.02)
    a = ap.parse_args()

    qj = json.loads(pathlib.Path(a.quota).read_text())
    quota = qj["by_bucket"]
    avail = qj.get("available", {})
    prof = json.loads(pathlib.Path(a.profiles).read_text())
    total_quota = sum(quota.values())
    assert abs(total_quota - 30.02e9) < 1e9, f"quota 口径不对: {total_quota:,}"

    by_bucket: dict[str, list[str]] = {}
    for p, info in prof.items():
        b = info.get("bucket")
        if b:
            by_bucket.setdefault(b, []).append(p)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "val.bin", "wb")
    index, stats = [], {}

    #: 桶内按各 profile 的 kept_tokens 分配份额
    for bname in quota:
        profiles = sorted(by_bucket.get(bname, []))
        if not profiles:
            #: v21_profiles.json 是增量桶（ind / stem_text / instr_seed）加进来之前生成的，
            #: 这几桶没有 profile→bucket 映射。桶名与 profile 同名时就地兜住。
            if shards_of(bname):
                profiles = [bname]
                prof.setdefault(bname, {"bucket": bname,
                                        "kept_tokens": int(avail.get(bname) or 1)})
                print(f"[info] 桶 {bname} 用同名 profile 兜底（权重 {avail.get(bname, 0):,}）")
        if not profiles:
            print(f"[warn] 桶 {bname} 找不到任何 profile，跳过")
            stats[bname] = {"target": 0, "got": 0, "docs": 0, "profiles": 0}
            continue
        wsum = sum(max(1, int(prof[p].get("kept_tokens", 1))) for p in profiles)
        btarget = int(a.tokens * quota[bname] / total_quota)
        got = docs = 0
        for p in profiles:
            wt = max(1, int(prof[p].get("kept_tokens", 1)))
            ptarget = max(1, int(btarget * wt / wsum))
            rate = min(1.0, ptarget / max(wt, 1) * a.slack)
            thr = max(1, int(rate * 10_000))
            pgot = 0
            taken: set[int] = set()
            #: 第一遍按配比分位抽；抽不满（kept_tokens 与真实掩码后有差）就原样补满
            for attempt in (0, 1):
                if pgot >= ptarget:
                    break
                for shard in shards_of(p):
                    if pgot >= ptarget:
                        break
                    starts, lengths, data = index_of(shard, p)
                    for s, ln in zip(starts.tolist(), lengths.tolist()):
                        if pgot >= ptarget:
                            break
                        doc = np.asarray(data[s:s + ln])
                        h = hashlib.blake2b(doc.tobytes(), digest_size=8).digest()
                        hk = int.from_bytes(h, "little")
                        if attempt == 0:
                            if hk % 10_000 >= thr:
                                continue
                        elif hk in taken:
                            continue
                        taken.add(hk)
                        fh.write(doc.astype("<u2").tobytes())
                        fh.write(np.array([EOS], dtype="<u2").tobytes())
                        index.append({"bucket": bname, "profile": p, "shard": str(shard),
                                      "off": int(s), "n_tokens": int(ln), "hash": h.hex()})
                        pgot += int(ln)
                        docs += 1
                    del data
            got += pgot
            flag = "" if pgot >= ptarget * 0.97 else "  <<< 不足"
            print(f"  {bname}/{p}: 目标 {ptarget:,} 实得 {pgot:,} "
                  f"(kept_tokens {wt:,} rate {rate:.3f}){flag}")
        stats[bname] = {"target": btarget, "got": got, "docs": docs,
                        "profiles": len(profiles)}
        print(f"{bname}: 目标 {btarget:,} 实得 {got:,} 篇 {docs:,}")

    fh.close()
    (out / "val_index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")

    total = sum(v["got"] for v in stats.values())
    md = ["# 验证集构造（P0，30B 口径）", "",
          f"- 目标 {a.tokens:,} token · 实得 **{total:,}** · 篇数 **{len(index):,}**",
          f"- 口径：`{pathlib.Path(a.quota).name}`（{len(quota)} 桶 / {total_quota:,.0f}）",
          "- 与训练同源同掩码（`_masked_sampler._load_mask`：keep.npy ∩ dedup_keep.npy）",
          "- 桶内按 profile 的 kept_tokens 加权，每个 profile 独立阈值（不再顺序吃满）", "",
          "| 桶 | 目标 | 实得 | 篇数 | profile 数 |", "|---|---|---|---|---|"]
    for k, v in stats.items():
        md.append(f"| {k} | {v['target']:,} | {v['got']:,} | {v['docs']:,} | {v['profiles']} |")
    (out / "val_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"合计 {total:,} token / {len(index):,} 篇 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
