"""把 Gutenberg 英文公版书按「作者年代 × 文体」分桶后分词（本机跑）。

为什么要分桶
------------
一个 66 亿 token 的 `gutenberg_en` 单 profile，训练时只能整体加权：想多喂一点
19 世纪小说、少喂一点法律文书，就只能一起调。而这份语料里同时躺着
狄更斯、莎士比亚、美国法典、农学手册 —— 它们的语言分布差得远。
分桶之后 `--mix` 可以按桶加权，等于把「文学语感」和「说明文语感」拆开。

分桶规则
--------
维度一 · 年代：优先用 METADATA 里 `authors` 字段的**生卒年**
（如 `Dickens, Charles, 1812-1870`）；没有年份就退到 `issued`（Gutenberg
的电子书发布日，多在 1971–2020，只能算兜底），仍没有就 `unknown`。

维度二 · 文体：`locc`（美国国会图书馆分类号）以 `P` 开头的是语言文学
（小说/诗歌/戏剧），其余算非文学（历史、法律、科学、宗教……），缺失记 `misc`。

→ profile 名形如 `guten_lit_era1800`、`guten_nonlit_era1900`、`guten_misc_erana`。

同时落一份索引 `index.jsonl`（每篇一行：text_id / bucket / tokens / author / locc），
以后想改成按作者或按学科分组，不用重新分词。

用法
----
    python ops/corpus/_gut_bucket.py --work D:\\_gut_parquet --out D:\\_gut_buckets
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from array import array

import numpy as np

FLUSH = 4_000_000          #: 每个桶攒到 4M token 就落盘
YR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def era_of(authors: str, issued: str) -> str:
    """返回 era 桶名。作者生卒年优先，`issued` 兜底。"""
    ys = [int(y) for y in YR.findall(authors or "")]
    #: `Dickens, Charles, 1812-1870`：取最后一个年份当「这个人活动到的年代」。
    y = max(ys) if ys else 0
    if not y:
        m = re.match(r"(\d{4})", issued or "")
        y = int(m.group(1)) if m else 0
    if not y:
        return "erana"
    if y < 1800:
        return "era1800"
    if y < 1850:
        return "era1850"
    if y < 1900:
        return "era1900"
    if y < 1950:
        return "era1950"
    return "era1950p"


def kind_of(locc: str) -> str:
    s = (locc or "").strip().upper()
    if not s:
        return "misc"
    return "lit" if s[0] == "P" else "nonlit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=r"D:\_gut_parquet")
    ap.add_argument("--out", default=r"D:\_gut_buckets")
    ap.add_argument("--tok", default=str(pathlib.Path(__file__).resolve().parents[2]
                                        / "checkpoints" / "_sft250m" / "n336"
                                        / "tokenizer65k" / "tokenizer.json"))
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--files", type=int, default=0)
    a = ap.parse_args()
    work, out = pathlib.Path(a.work), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tok)
    eos = tk.token_to_id("</s>") or 1

    paths = sorted(work.glob("*.parquet"))[a.skip:]
    if a.files:
        paths = paths[:a.files]
    say(f"{len(paths)} 个 parquet · 分词器 {a.tok}")

    bufs: dict[str, array] = {}
    fhs: dict[str, object] = {}
    st: dict[str, dict] = {}
    idx = open(out / "index.jsonl", "w", encoding="utf-8")
    t0 = time.time()
    try:
        for path in paths:
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["TEXT", "METADATA"])
                rows = tbl.to_pylist()
                del tbl
                for r in rows:
                    text = r.get("TEXT") or ""
                    if len(text) < 1000:
                        continue
                    try:
                        meta = json.loads(r.get("METADATA") or "{}")
                    except json.JSONDecodeError:
                        meta = {}
                    b = f"guten_{kind_of(meta.get('locc'))}_" \
                        f"{era_of(meta.get('authors') or '', meta.get('issued') or '')}"
                    ids = tk.encode(text).ids
                    buf = bufs.setdefault(b, array("H"))
                    buf.append(eos)
                    buf.extend(ids)
                    s = st.setdefault(b, {"docs": 0, "chars": 0, "tokens": 0, "files": 0})
                    s["docs"] += 1
                    s["chars"] += len(text)
                    idx.write(json.dumps({"text_id": meta.get("text_id"),
                                          "bucket": b,
                                          "tokens": len(ids) + 1,
                                          "author": (meta.get("authors") or "")[:120],
                                          "title": (meta.get("title") or "")[:120],
                                          "locc": meta.get("locc") or "",
                                          "issued": meta.get("issued") or ""},
                                         ensure_ascii=False) + "\n")
                    if len(buf) >= FLUSH:
                        if b not in fhs:
                            fhs[b] = open(out / f"{b}-000.bin", "ab")
                        fhs[b].write(np.frombuffer(buf, dtype=np.uint16).tobytes())
                        s["tokens"] += len(buf)
                        bufs[b] = array("H")
            say(f"  {path.name} 处理完 · 累计 "
                f"{sum(x['tokens'] for x in st.values())/1e6:.0f}M token"
                f"（{(time.time()-t0)/60:.1f} 分钟）")
    finally:
        for b, buf in bufs.items():
            if buf:
                if b not in fhs:
                    fhs[b] = open(out / f"{b}-000.bin", "ab")
                fhs[b].write(np.frombuffer(buf, dtype=np.uint16).tobytes())
                st[b]["tokens"] += len(buf)
        for fh in fhs.values():
            fh.close()
        idx.close()

    say("─" * 70)
    for b in sorted(st):
        s = st[b]
        say(f"  {b:24s} {s['docs']:7,d} 本 · {s['chars']:14,d} 字 · "
            f"{s['tokens']:14,d} token")
    (out / "buckets_state.json").write_text(
        json.dumps({"buckets": st, "total_tokens": sum(x["tokens"] for x in st.values()),
                    "stamped_at": time.strftime("%Y-%m-%d %H:%M:%S")},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"合计 {sum(x['tokens'] for x in st.values()):,} token · "
        f"{(time.time()-t0)/60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
