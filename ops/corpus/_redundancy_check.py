"""判断 019 上哪些旧语料目录是 v18 的子集（可以安全删）。

方法
----
v18 的 64,774,637 篇 doc_hash 已经在 `/root/dedup5/v18_hash.npz` 里。
对一个候选目录：按 EOS 切篇、每篇算同样的 blake2b-64，查它是否在 v18 里。
抽样 2 万篇/目录就足够定案 —— 如果 99.9% 以上命中，说明这个目录的语料已经在 v18 里，
删掉不影响语料（原始材料另有来源）。

注意：只对**已经 tokenize 成 uint16 分片**的目录有意义（例如 corpus-clean、zh-65k）。
对原始 jsonl.gz（corpus-md）无法这样判，只能按来源判断，脚本会跳过。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import numpy as np

WORK = pathlib.Path("/root/dedup5")
T = pathlib.Path("/root/autodl-tmp")
EOS = 1
PER_DIR = 20000
CANDS = ["corpus-clean", "zh-65k", "zh-new-65k", "mnbvc-65k", "corpus-new",
         "corpus-add-1026", "public-domain", "zh-more-65k"]


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    z = np.load(WORK / "v18_hash.npz")
    vh = z["doc_hash"]
    del z
    order = np.argsort(vh, kind="stable")
    vs = vh[order]
    del vh
    say(f"v18 哈希 {len(vs):,} 篇就位")

    rows = []
    for name in CANDS:
        d = T / name
        if not d.is_dir():
            continue
        bins = sorted(d.rglob("*.bin"))
        if not bins:
            rows.append({"dir": name, "note": "无 .bin（可能是原始文件，跳过）"})
            continue
        total_bytes = sum(b.stat().st_size for b in bins)
        #: 均匀抽样：每个分片取 PER_DIR/len(bins) 篇
        per_bin = max(1, PER_DIR // max(1, len(bins)))
        got = hit = 0
        for b in bins:
            try:
                raw = b.read_bytes()
            except Exception:
                continue
            data = np.frombuffer(raw, dtype=np.uint16)
            eos = np.flatnonzero(data == EOS)
            if len(eos) == 0:
                continue
            step = max(1, len(eos) // per_bin)
            start = 0
            k = 0
            for i, e in enumerate(eos):
                if i % step:
                    continue
                doc = data[start:e + 1]
                start = e + 1
                h = int.from_bytes(hashlib.blake2b(doc.tobytes(), digest_size=8).digest(),
                                   "little")
                got += 1
                p = np.searchsorted(vs, h, side="left")
                if p < len(vs) and vs[p] == h:
                    hit += 1
                k += 1
                if k >= per_bin:
                    break
            del raw, data
        rate = hit / max(1, got)
        rows.append({"dir": name, "bytes": total_bytes, "sampled": got,
                     "in_v18": hit, "rate": round(rate, 5)})
        say(f"  {name:20s} {total_bytes/1e9:6.2f} GB · 抽样 {got:6d} 篇 · "
            f"在 v18 里 {hit:6d} = {rate*100:6.2f}%")

    (WORK / "redundancy.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    say("结论：rate ≥ 99.5% 的目录，其语料已在 v18 内，删除不影响语料完整")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
