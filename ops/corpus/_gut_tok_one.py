r"""单文件分词（带进度打印），用于排查/补跑 P 这种大桶。

`_gut_tok_files.py` 走 ProcessPoolExecutor，子进程被 OOM 或异常时父进程会一直等，
外面看不到任何进度。这个版本：**单进程、每 200 本打一次进度、每 200 本 flush 一次**，
一眼就能看出是卡在第几本。

口径与 `_gut_tok_files.py` 完全一致（EOS 前缀、丢 <1000 字符、uint16 LE）。

用法：
    python ops/corpus/_gut_tok_one.py --src "D:\_gut_sel\P" --out "D:\_gut_sel_bins\P"
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

EOS = 1
TOK = r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\_sft250m\n336\tokenizer65k\tokenizer.json"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="parquet 目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default=TOK)
    ap.add_argument("--max-chars", type=int, default=0,
                    help="每本超过这么多字符就截断（防病态长书；0=不截）")
    args = ap.parse_args()

    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415

    srcd = pathlib.Path(args.src)
    outd = pathlib.Path(args.out)
    outd.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_file(args.tok)

    for p in sorted(srcd.glob("*.parquet")):
        binp = outd / f"{p.stem}.bin"
        jsonp = outd / f"{p.stem}.json"
        if jsonp.is_file() and binp.is_file():
            try:
                st0 = json.loads(jsonp.read_text(encoding="utf-8"))
                if binp.stat().st_size == st0["tokens"] * 2:
                    log(f"{p.stem} 已完成，跳过")
                    continue
            except Exception:
                pass
        pf = pq.ParquetFile(p)
        cols = [c for c in ("text", "content", "body", "TEXT") if c in pf.schema_arrow.names]
        col = cols[0]
        st = {"rows": 0, "docs": 0, "chars": 0, "tokens": 0}
        buf: list[int] = []
        tmp = binp.with_suffix(".bin.part")
        t0 = time.time()
        log(f"{p.name}: {pf.metadata.num_rows:,} 本 / {pf.metadata.num_row_groups} 个 row group")
        with open(tmp, "wb") as fh:
            for rg in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg, columns=[col])
                try:
                    for i in range(0, tbl.num_rows, 4):
                        for text in tbl.slice(i, 4).column(0).to_pylist():
                            st["rows"] += 1
                            if not text or len(text) < 1000:
                                continue
                            if args.max_chars and len(text) > args.max_chars:
                                text = text[: args.max_chars]
                            st["chars"] += len(text)
                            ids = tk.encode(text).ids
                            buf.append(EOS)
                            buf.extend(ids)
                            st["tokens"] += len(ids) + 1
                            st["docs"] += 1
                            if len(buf) >= 4_000_000:
                                fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
                                buf = []
                                fh.flush()
                finally:
                    del tbl
                    pa.default_memory_pool().release_unused()
                if (rg + 1) % 10 == 0:
                    el = time.time() - t0
                    log(f"  rg {rg + 1}/{pf.metadata.num_row_groups} · {st['docs']:,} 本 · "
                        f"{st['tokens'] / 1e6:.0f}M token · {el / 60:.1f} min")
            if buf:
                fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
        tmp.replace(binp)
        jsonp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"{p.stem} 完成：{st['docs']:,} 本 · {st['tokens']:,} token "
            f"({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
