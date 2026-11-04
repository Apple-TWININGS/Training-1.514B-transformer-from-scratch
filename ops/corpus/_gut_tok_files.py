r"""按 parquet 文件逐个分词（可断点续跑），替代会丢进度的 `_gut_par_local.py`。

为什么要重写
------------
旧的 4 路脚本把多个 parquet 的 token 流**合并写进 400M token 的分片**，一旦进程被杀
（2026-10-30 09:40 那批就是这样，跑了 3.5 小时、7.86 GB bins 白扔），就再也无法知道
「哪个文件已经完成」——分片边界落在文件中间，续跑只能靠猜，猜错就是重复或缺口。

新脚本的口径（与 `_gut_hf.py` **完全一致**，别改）
--------------------------------------------------
* 每篇先写 `EOS = 1` 再写正文（EOS 前缀约定，v20 口径）；
* 丢掉 `len(text) < 1000` 的短篇（Gutenberg 的版权页/目录碎片）；
* uint16 LE 落盘。
唯一区别：**一个 parquet 一个 bin**（`<stem>.bin`），旁边放 `<stem>.json` 记录
rows/docs/chars/tokens。`<stem>.json` 存在且字节数对得上 ⇒ 视为完成，跳过。

用法
----
    python ops/corpus/_gut_tok_files.py                       # 4 路，处理 D:\_gut_parquet 全部
    python ops/corpus/_gut_tok_files.py --workers 3 --limit 2  # 试跑
    python ops/corpus/_gut_tok_files.py --src D:\_gut_phil\core --out D:\_gut_phil_bins\core
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

EOS = 1
TOK = r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\_sft250m\n336\tokenizer65k\tokenizer.json"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def tokenize_file(args: tuple[str, str, str]) -> dict:
    """把一个 parquet 分词成一个 bin。返回统计。"""
    src, out_dir, tok_path = args
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415

    srcp = pathlib.Path(src)
    stem = srcp.stem
    outp = pathlib.Path(out_dir)
    binp = outp / f"{stem}.bin"
    jsonp = outp / f"{stem}.json"
    if jsonp.is_file():
        try:
            st0 = json.loads(jsonp.read_text(encoding="utf-8"))
            if binp.is_file() and binp.stat().st_size == st0["tokens"] * 2:
                return {"file": stem, "skipped": True, **st0}
        except Exception:
            pass

    tk = Tokenizer.from_file(tok_path)
    pf = pq.ParquetFile(srcp)
    cols = [c for c in ("text", "content", "body", "TEXT") if c in pf.schema_arrow.names]
    if not cols:
        raise SystemExit(f"{srcp.name}: 找不到文本列，实际列 {pf.schema_arrow.names}")
    col = cols[0]
    st = {"rows": 0, "docs": 0, "chars": 0, "tokens": 0}
    buf: list[int] = []
    tmp = binp.with_suffix(".bin.part")
    with open(tmp, "wb") as fh:
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[col])
            n = tbl.num_rows
            try:
                for i in range(0, n, 4):
                    for text in tbl.slice(i, 4).column(0).to_pylist():
                        st["rows"] += 1
                        if not text or len(text) < 1000:
                            continue
                        st["chars"] += len(text)
                        ids = tk.encode(text).ids
                        buf.append(EOS)
                        buf.extend(ids)
                        st["tokens"] += len(ids) + 1
                        st["docs"] += 1
                        if len(buf) >= 4_000_000:
                            fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
                            buf = []
            finally:
                del tbl
                pa.default_memory_pool().release_unused()
        if buf:
            fh.write(np.asarray(buf, dtype=np.uint16).tobytes())
    os.replace(tmp, binp)
    jsonp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"file": stem, "skipped": False, **st}


def main() -> int:
    ap = argparse.ArgumentParser(description="per-file Gutenberg 分词（可断点续跑）")
    ap.add_argument("--src", default=r"D:\_gut_parquet")
    ap.add_argument("--out", default=r"D:\_gut_tok")
    ap.add_argument("--tok", default=TOK)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    srcd = pathlib.Path(args.src)
    outd = pathlib.Path(args.out)
    outd.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in srcd.glob("*.parquet"))
    if args.limit:
        files = files[:args.limit]
    todo = []
    for p in files:
        j = outd / f"{p.stem}.json"
        b = outd / f"{p.stem}.bin"
        if j.is_file() and b.is_file():
            try:
                st0 = json.loads(j.read_text(encoding="utf-8"))
                if b.stat().st_size == st0["tokens"] * 2:
                    continue
            except Exception:
                pass
        todo.append(str(p))
    log(f"{len(files)} 个 parquet，待做 {len(todo)} 个，{args.workers} 路 → {outd}")
    if not todo:
        log("都做完了")
        return 0

    t0 = time.time()
    done_tokens = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(tokenize_file, (p, str(outd), args.tok)): p for p in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                log(f"  !! {pathlib.Path(futs[fut]).stem} 失败 {type(e).__name__}: {e}")
                continue
            done_tokens += r["tokens"]
            el = time.time() - t0
            log(f"  [{k}/{len(todo)}] {r['file'][:40]} {r['docs']:,} 本 "
                f"{r['tokens'] / 1e6:.1f}M token（累计 {done_tokens / 1e9:.2f}B, {el / 60:.1f} min）")
    log(f"完成 · {done_tokens / 1e9:.2f}B token · {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
