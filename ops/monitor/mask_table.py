# -*- coding: utf-8 -*-
"""掩码口径核对表：逐 profile 扫分片 + 掩码，算「真实可采量」与「真实轮数」。

为什么需要它
------------
`v21_profiles_v3.json` 的 `masked_tokens` 已经证实不可靠（`docs/掩码审计_20261106.md`）：
  megamath   表 750.0M  ·  实际 3338.4M（无掩码目录，全量注入）
  md_math    表  14.6M  ·  实际    2.8M（掩码 mean 0.1114）
  novel      表 149.3M  ·  实际  502.3M（表只算了一个分片）
  math_numina 表 356.8M ·  实际   58.4M（掩码 mean 0.1504）
所以轮数必须以**扫出来的**可用量为分母，不能用表。

口径
----
可用量 = Σ(各分片里 length>=64 的篇，在 keep.npy × dedup_keep.npy 之后)的 token 数
        （没有掩码目录的 profile 视为全量注入，与 `_masked_sampler._load_mask` 一致）
轮数   = 配额 / 可用量；profile 份额 = 桶配额 × pw_p / Σpw_p

用法
  python ops/monitor/mask_table.py            # 打印 + 写 /root/_mask_table.json
  python ops/monitor/mask_table.py --jobs 2   # 并行度（默认 2，避免饿死训练的数据预取）
"""
import argparse
import ast
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
MASKS = pathlib.Path("/root/v21/masks")
QUOTA = pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
PROF_F = pathlib.Path("/root/v21/v21_profiles_v3.json")
TRAINER = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
OUT = pathlib.Path("/root/_mask_table.json")
MIN_LEN = 64


def shards_of(p):
    for root in (NEW, V20):
        d = root / p
        if d.is_dir():
            ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > (1 << 20)]
            if ss:
                return ss, root.name
    return [], "?"


def load_mask(p):
    m = None
    used = []
    for name in ("keep.npy", "dedup_keep.npy"):
        f = MASKS / p / name
        if f.is_file():
            a = np.asarray(np.load(f, mmap_mode="r"), dtype=bool)
            if m is None:
                m = a
            else:
                n = min(len(m), len(a))
                m = m[:n] & a[:n]
            used.append(name)
    return m, used


def scan_profile(p):
    ss, root = shards_of(p)
    if not ss:
        return {"profile": p, "root": root, "shards": 0, "docs": 0,
                "raw_tokens": 0, "kept_tokens": 0, "mask": [], "note": "无分片"}
    mask, used = load_mask(p)
    docs = raw = kept = 0
    for sh in ss:
        data = np.memmap(sh, dtype=np.uint16, mode="r")
        ends = np.flatnonzero(data == 1)
        starts = np.concatenate(([0], ends[:-1] + 1))
        ln = ends - starts
        ok = ln >= MIN_LEN
        ln = ln[ok]
        docs += len(ln)
        raw += int(ln.sum())
        if mask is None:
            kept += int(ln.sum())
        elif len(mask) >= len(ln):
            kept += int(ln[mask[:len(ln)]].sum())
        else:
            kept += int(ln.sum())          #: 与采样器一致：掩码不够长就整片跳过
        del data, ends
    return {"profile": p, "root": root, "shards": len(ss), "docs": docs,
            "raw_tokens": raw, "kept_tokens": kept,
            "mask": used, "note": "全量注入" if mask is None else ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()

    q = json.loads(QUOTA.read_text(encoding="utf-8"))["by_bucket"]
    pw = {k: float(v.get("masked_tokens") or v.get("kept_tokens") or 0)
          for k, v in json.loads(PROF_F.read_text(encoding="utf-8")).items()}
    BUCKETS = None
    for n in ast.parse(TRAINER.read_text(encoding="utf-8")).body:
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
            BUCKETS = ast.literal_eval(n.value)
            break
    if BUCKETS is None:
        raise SystemExit("找不到 BUCKETS")

    profs = sorted({p for ps in BUCKETS.values() for p in ps})
    print("扫 %d 个 profile（%d 并发）…" % (len(profs), a.jobs), flush=True)
    res = {}
    if a.jobs <= 1:
        for i, p in enumerate(profs, 1):
            res[p] = scan_profile(p)
            print("  [%2d/%2d] %-16s 可用 %8.1fM"
                  % (i, len(profs), p, res[p]["kept_tokens"] / 1e6), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            futs = {ex.submit(scan_profile, p): p for p in profs}
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                res[r["profile"]] = r
                print("  [%2d/%2d] %-16s 可用 %8.1fM %s"
                      % (i, len(profs), r["profile"], r["kept_tokens"] / 1e6,
                         r["note"]), flush=True)

    print("\n" + "=" * 96)
    print("## 桶级")
    print("  %-16s %10s %12s %12s %8s %8s"
          % ("bucket", "配额", "原始token", "掩码后可采", "原始轮数", "掩码轮数"))
    tot_q = sum(q.values())
    tot_raw = tot_kept = 0
    bad = []
    for b, qt in sorted(q.items(), key=lambda kv: -kv[1]):
        ps = BUCKETS.get(b, [])
        raw = sum(res[p]["raw_tokens"] for p in ps if p in res)
        kept = sum(res[p]["kept_tokens"] for p in ps if p in res)
        tot_raw += raw
        tot_kept += kept
        e_raw = qt / raw if raw else float("inf")
        e_kept = qt / kept if kept else float("inf")
        if e_kept > 2:
            bad.append((e_kept, b))
        print("  %-16s %9.1fM %11.1fM %11.1fM %8.2f %8.2f%s"
              % (b, qt / 1e6, raw / 1e6, kept / 1e6, e_raw, e_kept,
                 "  ⚠️" if e_kept > 2 else ""))
    print("  %-16s %9.1fM %11.1fM %11.1fM %8.2f %8.2f"
          % ("全局", tot_q / 1e6, tot_raw / 1e6, tot_kept / 1e6,
             tot_q / tot_raw, tot_q / tot_kept))

    print("\n## profile 级（桶内按 pw 分份额；仅列 >1.5 轮）")
    print("  %-16s %-14s %10s %10s %8s" % ("profile", "bucket", "份额", "实际可用", "轮数"))
    hot = []
    for b, qt in q.items():
        ps = BUCKETS.get(b, [])
        s = sum(pw.get(p, 0) for p in ps) or 1
        for p in ps:
            share = qt * pw.get(p, 0) / s
            av = res.get(p, {}).get("kept_tokens", 0)
            if not av:
                continue
            ep = share / av
            if ep > 1.5:
                hot.append((ep, b, p, share, av))
    for ep, b, p, share, av in sorted(hot, reverse=True):
        print("  %-16s %-14s %9.1fM %9.1fM %8.2f%s"
              % (p, b, share / 1e6, av / 1e6, ep, "  🔴" if ep > 4 else "  🟡"))
    if not hot:
        print("  （无）")

    print("\n## 无掩码（全量注入）的 profile")
    nm = [(p, res[p]["kept_tokens"]) for p in res if not res[p]["mask"] and res[p]["shards"]]
    for p, t in sorted(nm, key=lambda x: -x[1]):
        print("  %-18s %9.1fM" % (p, t / 1e6))
    print("\n## 权重表为 0 但盘上有数据的 profile（1e-9 饿死 = 从未被抽）")
    z = [(p, res[p]["raw_tokens"]) for p in res
         if pw.get(p, 0) <= 0 and res[p].get("shards", 0) > 0]
    for p, t in sorted(z, key=lambda x: -x[1]):
        print("  %-18s 原始 %9.1fM" % (p, t / 1e6))
    if not z:
        print("  （无）")

    OUT.write_text(json.dumps({"quota": q, "profiles": res},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n写出 %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
