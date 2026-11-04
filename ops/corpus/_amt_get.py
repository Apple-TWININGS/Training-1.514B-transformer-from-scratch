"""AutoMathText-2.5 子集入库：流式下载 → 过滤 → 分词 → 只留 token bin。

公式保真只能靠源头：这里的公式是网页上原本的 LaTeX，`∫`、分式、上下标没丢过。

⚠️ 内存铁律（002 只有 2 GiB，被 OOM 杀过一次）
------------------------------------------------
不用 Python `list[int]` 攒 token（每个 int 28 字节，5 亿 token 要 14 GB）。
改成 `array('H')`（每 token 2 字节）+ **每 8M token 冲刷一次**到当前分片，
分片满 5 亿 token 换文件。峰值内存 ≈ 8M × 2 B = 16 MB。

过滤（实测 math_web 混着 gcc 源码，不过滤会污染）
------------------------------------------------
1. `score >= --min_score`（该子集实测 max≈0.47、P50≈0.43 → 默认 0.35）
2. 长度 >= --min_chars
3. **含 LaTeX 标记**（实测只占 20.7%，这正是我们要的那部分）
4. 去代码：`{}` `;` `->` `#include` 密度过高
5. 去模板垃圾：cookie/订阅/版权所有
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import time
from array import array

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "math-ai/AutoMathText-2.5"
WORK = pathlib.Path("/root/amt")
SHARD_TOKENS = 500_000_000
FLUSH_TOKENS = 8_000_000


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


TEX = re.compile(r"\$[^$]{2,}|\\(frac|begin|sum|int|sqrt|alpha|beta|theta|lambda|mathbf|mathbb)")
JUNK = re.compile(r"(cookie|版权所有|订阅我们|All rights reserved|点击查看大图)", re.I)


def is_code(t: str) -> bool:
    n = max(len(t), 1)
    return ((t.count("#include") > 0) or (t.count(";") / n > 0.02)
            or (t.count("{") / n > 0.02) or (t.count("->") / n > 0.005))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="math_web")
    ap.add_argument("--target_tokens", type=int, default=10_000_000_000)
    ap.add_argument("--min_score", type=float, default=0.35)
    ap.add_argument("--min_chars", type=int, default=800)
    ap.add_argument("--max_files", type=int, default=0)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tok)
    eos = tk.token_to_id("</s>") or 1
    say(f"分词器 {a.tok} · eos={eos}")

    out = WORK / "bins" / a.subset
    raw = WORK / "raw"
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    state_p = WORK / f"{a.subset}_state.json"
    st = json.loads(state_p.read_text()) if state_p.exists() else {
        "tokens": 0, "docs": 0, "files_done": [], "shard": 0, "shard_tokens": 0}

    hf_tk = open("/root/.cache/huggingface/token").read().strip()
    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset", token=hf_tk)
                   if f.startswith(a.subset + "/") and f.endswith(".parquet"))
    todo = [f for f in files if f not in set(st["files_done"])]
    if a.max_files:
        todo = todo[:a.max_files]
    say(f"{a.subset}: 共 {len(files)} · 待处理 {len(todo)} · 已入库 {st['tokens']:,} token")

    buf = array("H")
    fh = [None]

    def cur_path():
        return out / f"{a.subset}-{st['shard']:03d}.bin"

    def open_shard():
        if fh[0] is None:
            fh[0] = open(cur_path(), "ab")

    def flush_buf(force=False):
        if len(buf) < FLUSH_TOKENS and not force:
            return
        if not buf:
            return
        open_shard()
        arr = np.frombuffer(buf, dtype=np.uint16)
        arr.tofile(fh[0])
        st["tokens"] += int(len(arr))
        st["shard_tokens"] += int(len(arr))
        del buf[:]
        if st["shard_tokens"] >= SHARD_TOKENS:
            fh[0].close()
            fh[0] = None
            st["shard"] += 1
            st["shard_tokens"] = 0

    stats = {"files": 0, "rows": 0, "kept": 0, "drop_score": 0, "drop_short": 0,
             "drop_tex": 0, "drop_code": 0, "drop_junk": 0}
    t0 = time.time()
    for fi, rel in enumerate(todo, 1):
        if st["tokens"] >= a.target_tokens:
            say("达标，停止")
            break
        try:
            p = hf_hub_download(REPO, rel, repo_type="dataset", token=hf_tk,
                               local_dir=str(raw))
        except Exception as e:  # noqa: BLE001
            say(f"  下载失败 {rel}: {type(e).__name__}")
            continue
        kept_here = 0
        pf = pq.ParquetFile(p)
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=["text", "score"]).to_pydict()
            for txt, sc in zip(t["text"], t["score"]):
                stats["rows"] += 1
                if not txt:
                    continue
                if sc is not None and sc < a.min_score:
                    stats["drop_score"] += 1
                    continue
                if len(txt) < a.min_chars:
                    stats["drop_short"] += 1
                    continue
                if not TEX.search(txt):
                    stats["drop_tex"] += 1
                    continue
                if is_code(txt):
                    stats["drop_code"] += 1
                    continue
                if JUNK.search(txt):
                    stats["drop_junk"] += 1
                    continue
                buf.append(eos)
                buf.extend(tk.encode(txt).ids)
                stats["kept"] += 1
                kept_here += 1
                flush_buf()
        del pf
        try:
            pathlib.Path(p).unlink()
        except OSError:
            pass
        st["files_done"].append(rel)
        st["docs"] += kept_here
        stats["files"] += 1
        el = time.time() - t0
        say(f"  [{fi}/{len(todo)}] {rel.split('/')[-1]} · 行 {stats['rows']:,} · "
            f"本文件留 {kept_here:,} · 累计 {st['tokens']/1e9:.2f}B · "
            f"{st['tokens']/max(el,1)/1e3:.1f}k tok/s · {el/60:.1f} min")
        state_p.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")

    flush_buf(force=True)
    if fh[0]:
        fh[0].close()
    state_p.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    say("─" * 70)
    say(f"汇总 {stats}")
    say(f"入库 {st['tokens']:,} token / {st['docs']:,} 篇 / {st['shard']+1} 个 bin")
    say(f"目录 {out} · 用时 {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
