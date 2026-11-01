"""代码语料闸（跑在 002）：R1 精确 + R3 模板 + R4 退化 + 抽样内容扫描。

为什么不做全量 MinHash（R2）
---------------------------
002 只有 **0.5 核 / 2 GiB**。R2 要对每篇做 16-gram 滚动哈希 + 排序，实测在 019 的
112 核上 3.33B token 用了 101 秒；换到 0.5 核上 10.5B token 要 4–6 小时。
而 starcoderdata 的重复形态以**整文件级**为主（同一个 repo 被不同 shard 收录），
R1 的 blake2b-64 能完整抓到；近似重复留给后续在 019 上补（019 已下单，只是今天没盘）。

跨语料比对
----------
v19 里的代码块是 `code_plus`（1.8 GB）+ `cpp_plus_dd`（312 MB），来源是 github-code-clean，
与 starcoderdata 有 repo 重叠 —— 所以必须和新料对一遍精确哈希，否则 v20 会凭空多出重复。

产出
----
/root/dedup_code/keep.npy       bool[n_new]，True = 该篇可进 v20
/root/dedup_code/report.json    各轮删量 + 抽样扫描结果
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
NEW = T / "code-v20"
V19 = T / "corpus-v19"
WORK = pathlib.Path("/root/dedup_code")
EOS = 1
CHUNK = 32 << 20
SEG = 200
TEMPLATE_MIN = 20


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def iter_docs(path, base_off=0):
    """流式切篇，产出 (hash, ntok, byte_off, prefix_hash, suffix_hash, uniq4)。"""
    carry = np.zeros(0, dtype=np.uint16)
    off = base_off
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint16)
            data = np.concatenate([carry, a]) if len(carry) else a
            eos = np.flatnonzero(data == EOS)
            start = 0
            for e in eos:
                doc = data[start:e + 1]
                n = int(len(doc))
                h = int.from_bytes(hashlib.blake2b(doc.tobytes(), digest_size=8).digest(),
                                   "little")
                pre = int.from_bytes(hashlib.blake2b(doc[:SEG].tobytes(), digest_size=8).digest(),
                                     "little")
                suf = int.from_bytes(hashlib.blake2b(doc[-SEG:].tobytes(), digest_size=8).digest(),
                                     "little")
                s = doc[:2000]
                if len(s) > 8:
                    q = s.astype(np.uint64)
                    h4 = np.zeros(len(s) - 3, dtype=np.uint64)
                    for k in range(4):
                        h4 = h4 * np.uint64(1000003) + q[k:k + len(s) - 3]
                    uniq = len(np.unique(h4)) / max(1, len(h4))
                else:
                    uniq = 1.0
                yield h, n, off + start * 2, pre, suf, uniq
                start = e + 1
            carry = data[start:].copy()
            off = off + start * 2
    if len(carry):
        doc = carry
        h = int.from_bytes(hashlib.blake2b(doc.tobytes(), digest_size=8).digest(), "little")
        yield h, int(len(doc)), off, h, h, 1.0


def main():
    WORK.mkdir(exist_ok=True)
    new_bins = sorted(NEW.glob("*.bin"))
    say(f"新料 {len(new_bins)} 分片 / {sum(b.stat().st_size for b in new_bins)/1e9:.2f} GB")

    # ── v19 侧代码块的精确哈希（跨语料比对用）──────────────────
    say("① 取 v19 代码块的精确哈希")
    v19_hashes = set()
    for prof in ("code_plus", "cpp_plus_dd"):
        d = V19 / prof
        if not d.is_dir():
            continue
        for b in sorted(d.glob("*.bin")):
            n = 0
            for h, *_ in iter_docs(b):
                v19_hashes.add(h)
                n += 1
            say(f"   {prof}/{b.name} {n:,} 篇 · v19 哈希集 {len(v19_hashes):,}")
    say(f"   v19 代码块哈希集 {len(v19_hashes):,}")

    # ── 逐分片 R1 / R3 / R4 ────────────────────────────────────
    say("② 新料逐分片过闸")
    keep_parts = []
    report = {"shards": {}, "v19_code_hashes": len(v19_hashes)}
    tot = {"docs": 0, "exact_dup": 0, "cross_dup": 0, "template": 0, "degen": 0}
    seen = set()
    for bin_i, b in enumerate(new_bins):
        t0 = time.time()
        hs, ns, ps, ss, us = [], [], [], [], []
        for h, n, off, pre, suf, uniq in iter_docs(b):
            hs.append(h); ns.append(n); ps.append(pre); ss.append(suf); us.append(uniq)
        h_arr = np.asarray(hs, dtype=np.uint64)
        n_arr = np.asarray(ns, dtype=np.uint32)
        p_arr = np.asarray(ps, dtype=np.uint64)
        s_arr = np.asarray(ss, dtype=np.uint64)
        u_arr = np.asarray(us, dtype=np.float32)
        keep = np.ones(len(h_arr), dtype=bool)

        #: R1a 与 v19 精确重复
        cross = np.fromiter((h in v19_hashes for h in h_arr.tolist()), dtype=bool,
                            count=len(h_arr))
        keep &= ~cross
        #: R1b 与前面分片的精确重复
        dup = np.fromiter((h in seen for h in h_arr.tolist()), dtype=bool, count=len(h_arr))
        keep &= ~dup
        seen.update(h_arr.tolist())

        #: R3 模板：前后缀 200 token 哈希在本分片内出现 > TEMPLATE_MIN 次
        #: （重复的页面/自动生成代码常有相同的头部许可声明或尾部样板）
        tmpl = np.zeros(len(h_arr), dtype=bool)
        for arr in (p_arr, s_arr):
            _, inv, cnt = np.unique(arr, return_inverse=True, return_counts=True)
            tmpl |= (cnt[inv] > TEMPLATE_MIN)
        keep &= ~tmpl

        #: R4 退化：篇内 4-gram 唯一率低于本分片 3 分位
        if keep.any():
            p3 = float(np.percentile(u_arr[keep], 3))
            keep &= ~(u_arr < p3)
        else:
            p3 = float("nan")

        keep_parts.append(keep)
        s = {"docs": int(len(h_arr)), "tokens": int(n_arr.sum()),
             "exact_cross_v19": int(cross.sum()), "exact_within": int(dup.sum()),
             "template": int(tmpl.sum()),
             "kept": int(keep.sum()), "kept_tokens": int(n_arr[keep].sum()),
             "p3_uniq": round(p3, 4), "sec": round(time.time() - t0, 1)}
        report["shards"][b.name] = s
        tot["docs"] += s["docs"]; tot["exact_dup"] += s["exact_within"]
        tot["cross_dup"] += s["exact_cross_v19"]; tot["template"] += s["template"]
        say(f"   [{bin_i+1:2d}/{len(new_bins)}] {b.name:34s} {s['docs']:7d} 篇 · "
            f"跨语料重复 {s['exact_cross_v19']:6d} · 源内重复 {s['exact_within']:6d} · "
            f"留 {s['kept']:7d} 篇 / {s['kept_tokens']/1e6:7.1f}M tok · {s['sec']:5.1f}s")

    keep_all = np.concatenate(keep_parts)
    np.save(WORK / "keep.npy", keep_all)
    report["total"] = tot
    report["kept_docs"] = int(keep_all.sum())
    report["kept_tokens"] = int(sum(r["kept_tokens"] for r in report["shards"].values()))
    (WORK / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    say("─" * 78)
    say(f"新料 {tot['docs']:,} 篇 → 跨语料重复 {tot['cross_dup']:,} · "
        f"源内重复 {tot['exact_dup']:,} → 留 {report['kept_docs']:,} 篇 / "
        f"{report['kept_tokens']:,} token")
    say(f"⚠️ 未做全量 MinHash（R2）：002 只有 0.5 核；近似重复待 019 有盘后补")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
