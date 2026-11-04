r"""按 LOC 大类+字符上限，把 Gutenberg 37 个 parquet 切成「按配额挑选」的书库子集。

为什么不是全量
--------------
用户口径（原文）：「先补缺口（要补 但不要下载太多 磁盘装不下）再一起砍 保证一定的好配比」。
6.6B 全量书籍里，文学(P) 就占 52%，宗教(B) 占 6% 且体量 214M token；全量入账既浪费磁盘
（1B token = 2 GB）也拉歪配比。所以这里按 **LOC 大类 + 字符上限** 只挑 ~1.7B token。

LOC 首字母含义（美国国会分类法，Gutenberg 自带）
    P 语言文学 52.3%   D 世界史 9.6%   B 哲学宗教 6.0%   A 总类 5.5%
    Q 科学 4.0%        E 美国史 3.9%   F 地方史 2.9%     H 社科 2.8%
    T 技术 2.6%        G 地理人类学 2.0%  N 美术 1.5%    S 农业 1.3%
    R 医学 1.0%        Z 目录学 0.8%   M 音乐 0.7%       C/K/J/L/U/V 其余

用法
----
    python ops/corpus/_gut_locc_split.py --dry-run           # 只统计每个大类有多少字符
    python ops/corpus/_gut_locc_split.py --caps "P:800M,D:600M,Q:260M,G:130M,T:170M,B：30M"
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq

COLS = ["TEXT", "SOURCE", "METADATA"]
BATCH = 64
CHARS_PER_TOKEN = 3.34  # 实测口径：core 桶 209.85M 字符 → 62.8M token


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def locc_letter(meta: str) -> str:
    try:
        d = json.loads(meta)
    except Exception:
        return "?"
    v = d.get("locc") or ""
    if isinstance(v, list):
        v = v[0] if v else ""
    v = str(v).strip().upper()
    return v[:1] if v else "?"


def parse_caps(spec: str) -> dict[str, int]:
    """'P:800M,D:600M' → {'P': 800_000_000, ...}（K/M/B 后缀）。"""
    out: dict[str, int] = {}
    for part in spec.split(","):
        part = part.strip().replace("：", ":")
        if not part:
            continue
        k, v = part.split(":", 1)
        v = v.strip().upper()
        mul = 1
        if v.endswith("K"):
            mul, v = 1_000, v[:-1]
        elif v.endswith("M"):
            mul, v = 1_000_000, v[:-1]
        elif v.endswith("B"):
            mul, v = 1_000_000_000, v[:-1]
        out[k.strip().upper()[:1]] = int(float(v) * mul)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Gutenberg 按 LOC 大类 + 字符上限挑子集")
    ap.add_argument("--dir", default=r"D:\_gut_parquet")
    ap.add_argument("--out", default=r"D:\_gut_sel")
    ap.add_argument("--caps", default="", help="每个大类的字符上限，如 P:800M,D:600M")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个 parquet（试跑）")
    args = ap.parse_args()

    files = sorted(pathlib.Path(args.dir).glob("*.parquet"))
    if args.limit:
        files = files[:args.limit]
    caps = parse_caps(args.caps) if args.caps else {}
    outd = pathlib.Path(args.out)
    if not args.dry_run:
        for letter in caps or ["ALL"]:
            (outd / letter).mkdir(parents=True, exist_ok=True)

    got: dict[str, dict] = collections.defaultdict(lambda: {"rows": 0, "chars": 0})
    seen: dict[str, dict] = collections.defaultdict(lambda: {"rows": 0, "chars": 0})
    writers: dict[str, pa.ParquetWriter] = {}
    t0 = time.time()

    for i, p in enumerate(files, 1):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=BATCH, columns=COLS):
            tbl = pa.Table.from_batches([batch])
            texts = tbl.column("TEXT").to_pylist()
            metas = tbl.column("METADATA").to_pylist()
            srcs = tbl.column("SOURCE").to_pylist()
            groups: dict[str, list[int]] = {}
            for r, m in enumerate(metas):
                letter = locc_letter(m or "")
                ln = len(texts[r] or "")
                seen[letter]["rows"] += 1
                seen[letter]["chars"] += ln
                if not caps or letter not in caps:
                    continue
                if got[letter]["chars"] >= caps[letter]:
                    continue
                groups.setdefault(letter, []).append(r)
                got[letter]["rows"] += 1
                got[letter]["chars"] += ln
            if args.dry_run:
                continue
            for letter, idx in groups.items():
                if letter not in writers:
                    dst = outd / letter / f"part-{len(writers):03d}-{p.stem[:12]}.parquet"
                    writers[letter] = pq.ParquetWriter(
                        dst, schema=pa.schema([("TEXT", pa.string()), ("SOURCE", pa.string()),
                                               ("METADATA", pa.string())]), compression="zstd")
                writers[letter].write_table(pa.table({
                    "TEXT": [texts[j] for j in idx],
                    "SOURCE": [srcs[j] for j in idx],
                    "METADATA": [metas[j] for j in idx],
                }))
        if i % 6 == 0 or i == len(files):
            say(f"  {i}/{len(files)} · 已挑 "
                + " ".join(f"{k}={v['chars']/1e6:.0f}M" for k, v in sorted(got.items())))
    for w in writers.values():
        w.close()

    say("== 全库按 LOC 大类 ==")
    for k, v in sorted(seen.items(), key=lambda kv: -kv[1]["chars"]):
        say(f"  {k}  {v['rows']:>6} 本 · {v['chars']:>13,} 字符 · "
            f"≈{v['chars'] / CHARS_PER_TOKEN / 1e6:>7.1f}M token")
    if caps:
        say("== 按上限挑出来的 ==")
        tot = 0
        for k in sorted(got, key=lambda x: -got[x]["chars"]):
            v = got[k]
            tot += v["chars"]
            say(f"  {k}  {v['rows']:>6} 本 · {v['chars']:>13,} 字符 · "
                f"≈{v['chars'] / CHARS_PER_TOKEN / 1e6:>7.1f}M token"
                f"（上限 {caps[k] / 1e6:.0f}M 字符）")
        say(f"  合计 {tot:,} 字符 ≈ {tot / CHARS_PER_TOKEN / 1e9:.2f}B token")
    if not args.dry_run:
        (outd / "_stats.json").write_text(json.dumps(
            {"caps": caps, "got": got, "seen": seen, "seconds": round(time.time() - t0, 1)},
            ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"用时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
