# -*- coding: utf-8 -*-
"""为每个 profile 生成掩码偏移表，并同时算出「正确切片口径」下的可用量。

为什么需要偏移表
----------------
`_load_mask()` 每个 profile 只有一份掩码，长度 = **全部分片篇数之和**；
而 `_index_of()` 是按分片调用的，现在写成 `mask[:len(starts)]` —— 每片都取同一段前缀。
除了第 0 片，其余分片拿到的是**别人篇的去重结论**，等价于「随机保留 p%」。

三种情形（本脚本自动判定并写进 offsets.json 的 mode）
  global      : len(mask) == Σ各片篇数           -> 按全局偏移切片（正确）
  single_shard: len(mask) == 某一个分片的篇数      -> 只对该分片生效，其余全量
  mismatch    : 其它                              -> 由采样器回退到旧行为并告警

产物
  /root/v21/masks/<profile>/offsets.json
  /root/_mask_offsets_summary.json   {profile: {mode, mask_len, total_docs, shards:{...},
                                              kept_tokens_prefix, kept_tokens_correct}}
"""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
MASKS = pathlib.Path("/root/v21/masks")
OUT = pathlib.Path("/root/_mask_offsets_summary.json")
MIN_LEN = 64


def load_mask(p):
    m = None
    used = []
    for name in ("keep.npy", "dedup_keep.npy"):
        f = MASKS / p / name
        if f.is_file():
            a = np.asarray(np.load(f, mmap_mode="r"), dtype=bool)
            m = a if m is None else (lambda n: (m[:n] & a[:n]))(min(len(m), len(a)))
            used.append(name)
    return m, used


def shards_of(p):
    for root in (NEW, V20):
        d = root / p
        if d.is_dir():
            ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > (1 << 20)]
            if ss:
                return ss
    return []


def work(p):
    ss = shards_of(p)
    if not ss:
        return None
    lens = []
    for sh in ss:
        data = np.memmap(sh, dtype=np.uint16, mode="r")
        ends = np.flatnonzero(data == 1)
        starts = np.concatenate(([0], ends[:-1] + 1))
        ln = ends - starts
        lens.append(ln[ln >= MIN_LEN])
        del data, ends
    total = sum(len(x) for x in lens)
    mask, used = load_mask(p)
    rec = {"profile": p, "shards": [s.name for s in ss], "docs": [len(x) for x in lens],
           "total_docs": total, "mask": used, "mask_len": int(len(mask)) if mask is not None else 0}

    def kept(tag):
        t = 0
        for i, x in enumerate(lens):
            if mask is None:
                t += int(x.sum())
            elif tag == "prefix":
                t += int(x[mask[:len(x)]].sum()) if len(mask) >= len(x) else int(x.sum())
            else:                                  # correct
                if rec["mode"] == "global":
                    off = rec["offsets"][i]
                    t += int(x[mask[off:off + len(x)]].sum())
                elif rec["mode"] == "single_shard":
                    t += int(x[mask[:len(x)]].sum()) if i == rec["single_idx"] else int(x.sum())
                else:
                    t += int(x[mask[:len(x)]].sum()) if len(mask) >= len(x) else int(x.sum())
        return t

    if mask is None:
        rec["mode"] = "none"
        rec["offsets"] = [0] * len(ss)
    elif len(mask) == total:
        rec["mode"] = "global"
        off, acc = [], 0
        for x in lens:
            off.append(acc)
            acc += len(x)
        rec["offsets"] = off
    else:
        hit = [i for i, x in enumerate(lens) if len(x) == len(mask)]
        if len(hit) == 1:
            rec["mode"] = "single_shard"
            rec["single_idx"] = hit[0]
            rec["offsets"] = [0] * len(ss)
        else:
            rec["mode"] = "mismatch"
            rec["offsets"] = [0] * len(ss)

    rec["kept_tokens_prefix"] = kept("prefix")
    rec["kept_tokens_correct"] = kept("correct")
    rec["raw_tokens"] = int(sum(int(x.sum()) for x in lens))
    if mask is not None:
        (MASKS / p / "offsets.json").write_text(json.dumps({
            "mode": rec["mode"], "mask_len": rec["mask_len"], "total_docs": total,
            "shards": {s.name: {"docs": n, "offset": o}
                       for s, n, o in zip(ss, rec["docs"], rec["offsets"])},
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def main() -> int:
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    import ast
    SRC = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
    BUCKETS = None
    for n in ast.parse(SRC.read_text(encoding="utf-8")).body:
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
            BUCKETS = ast.literal_eval(n.value)
            break
    profs = sorted({p for ps in BUCKETS.values() for p in ps})
    print("扫 %d 个 profile（%d 并发）…" % (len(profs), jobs), flush=True)
    out = {}
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(work, p) for p in profs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if not r:
                continue
            out[r["profile"]] = r
            d = r["kept_tokens_correct"] - r["kept_tokens_prefix"]
            print("  [%2d/%2d] %-16s %-12s 篇 %9d  可用 %9.1fM%s"
                  % (i, len(profs), r["profile"], r["mode"], r["total_docs"],
                     r["kept_tokens_correct"] / 1e6,
                     "  (旧口径 %.1fM, 差 %+.1fM)" % (r["kept_tokens_prefix"] / 1e6, d / 1e6)
                     if abs(d) > 1e6 else ""), flush=True)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    c = Counter(v["mode"] for v in out.values())
    print("\n模式分布：%s" % dict(c))
    mis = [p for p, v in out.items() if v["mode"] == "mismatch"]
    if mis:
        print("⚠️ mismatch（回退旧行为）：%s" % mis)
    dsum = sum(v["kept_tokens_correct"] - v["kept_tokens_prefix"] for v in out.values())
    print("正确口径 vs 旧前缀口径 总差：%+.1fM token" % (dsum / 1e6))
    print("写出 %s 与各 profile 的 offsets.json" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
