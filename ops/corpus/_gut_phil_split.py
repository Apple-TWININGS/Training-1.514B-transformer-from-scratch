r"""按国会分类号（LOC）把 Gutenberg 的 37 个 parquet 切成学科子集，哲学/逻辑单独成桶。

为什么这么做
------------
用户问「逻辑推理辩论哲学要不要有」。Gutenberg 的 `METADATA.locc` 自带 LC 分类号：
    B     哲学总类        BC  逻辑学        BD  认识论/本体论
    BH    美学            BJ  伦理学        BL-BX 宗教
这比我们自己按书名猜主题靠谱得多，而且是**零采集成本**（37 个 parquet 已经在本地）。

产物（每桶一个目录，直接喂 `_gut_hf.py --work <dir> --no-download`）
    D:\_gut_phil\logic\*.parquet       BC（逻辑学）—— 最想要的那一小撮
    D:\_gut_phil\core\*.parquet        B/BD/BH/BJ 等哲学本体（不含宗教）
    D:\_gut_phil\religion\*.parquet    BL-BX（宗教，单独限比，别跟哲学混）
    D:\_gut_phil\other\*.parquet       其他 B 开头
    D:\_gut_phil\_stats.json           逐桶书数/字符数

用法
----
    python ops/corpus/_gut_phil_split.py                 # 全量切
    python ops/corpus/_gut_phil_split.py --limit 3       # 先切 3 个文件试跑
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq

COLS = ["TEXT", "SOURCE", "METADATA"]
OUT = pathlib.Path(r"D:\_gut_phil")
BATCH = 64  # 每次读多少行，避免一个 row group 的 TEXT 撑爆内存（单组解压后曾到 467 MB）


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def locc_of(meta: str) -> str:
    try:
        d = json.loads(meta)
    except Exception:
        return ""
    v = d.get("locc") or ""
    if isinstance(v, list):
        v = v[0] if v else ""
    return str(v).strip().upper().replace(" ", "")


def bucket_of(locc: str) -> str | None:
    if not locc.startswith("B"):
        return None
    two = locc[:2]
    if two == "BC":
        return "logic"
    if two in ("BL", "BM", "BP", "BQ", "BR", "BS", "BT", "BV", "BW", "BX"):
        return "religion"
    if two in ("BD", "BH", "BJ", "BF", "BG"):
        return "core"
    if two == "B":
        return "other"
    # B1..B9 这种纯数字（哲学总类细分）也算 core
    if len(locc) > 1 and locc[1].isdigit():
        return "core"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser(description="Gutenberg 按 LOC 切哲学/逻辑子集")
    ap.add_argument("--dir", default=r"D:\_gut_parquet")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个 parquet（试跑）")
    args = ap.parse_args()

    files = sorted(pathlib.Path(args.dir).glob("*.parquet"))
    if args.limit:
        files = files[:args.limit]
    outd = pathlib.Path(args.out)
    buckets = ("logic", "core", "religion", "other")
    for b in buckets:
        (outd / b).mkdir(parents=True, exist_ok=True)

    stats = {b: {"books": 0, "chars": 0, "files": []} for b in buckets}
    writers: dict[str, tuple[pa.ParquetWriter, pathlib.Path]] = {}
    t0 = time.time()

    def writer_for(b: str, src: pathlib.Path):
        if b in writers:
            return writers[b][0], writers[b][1]
        dst = outd / b / src.name
        w = pq.ParquetWriter(dst, schema=pa.schema([("TEXT", pa.string()),
                                                    ("SOURCE", pa.string()),
                                                    ("METADATA", pa.string())]),
                             compression="zstd")
        writers[b] = (w, dst)
        return w, dst

    for i, p in enumerate(files, 1):
        pf = pq.ParquetFile(p)
        kept = 0
        for batch in pf.iter_batches(batch_size=BATCH, columns=COLS):
            tbl = pa.Table.from_batches([batch])
            metas = tbl.column("METADATA").to_pylist()
            texts = tbl.column("TEXT").to_pylist()
            srcs = tbl.column("SOURCE").to_pylist()
            groups: dict[str, list[int]] = {}
            for r, m in enumerate(metas):
                b = bucket_of(locc_of(m or ""))
                if b:
                    groups.setdefault(b, []).append(r)
            for b, idx in groups.items():
                w, dst = writer_for(b, p)
                sub = pa.table({
                    "TEXT": [texts[j] for j in idx],
                    "SOURCE": [srcs[j] for j in idx],
                    "METADATA": [metas[j] for j in idx],
                })
                w.write_table(sub)
                stats[b]["books"] += len(idx)
                stats[b]["chars"] += sum(len(texts[j] or "") for j in idx)
                if str(dst) not in stats[b]["files"]:
                    stats[b]["files"].append(str(dst))
                kept += len(idx)
        say(f"  {i}/{len(files)} {p.name}: 留下 B 类 {kept} 本")

    for w, _ in writers.values():
        w.close()

    (outd / "_stats.json").write_text(json.dumps(
        {"source": str(args.dir), "files": len(files), "seconds": round(time.time() - t0, 1),
         "buckets": stats}, ensure_ascii=False, indent=2), encoding="utf-8")

    say("== 完成 ==")
    tot_chars = sum(s["chars"] for s in stats.values())
    for b in buckets:
        s = stats[b]
        # 英文 4.2 字符/token 经验值；中文不涉及
        say(f"  {b:<9} {s['books']:>6} 本 · {s['chars']:>13,} 字符 · ≈{s['chars'] / 4.2 / 1e6:>7.1f}M token")
    say(f"  合计 B 类 {sum(s['books'] for s in stats.values())} 本 / {tot_chars:,} 字符")
    return 0


if __name__ == "__main__":
    sys.exit(main())
