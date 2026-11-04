"""下载英文维基全库 parquet，按「正文关键词密度」筛物理/化学，分词后落 bins。

为什么必须做
------------
中文来源实测只能给化学/物理 0.054B（中文维基 0.033B + 书库物理 0.021B + 化学 ≈0），
离 0.3–0.5B 差 5–9 倍。英文维基 6,837,000 条里物理/化学相关约 6–10 万条，
是唯一能补上这个缺口的来源。

002 上的优势
------------
hf-mirror 在 002 是内网（zh-wiki 1.72GB 秒下），所以 20GB 的 en-wiki 也不算事；
但内存只有 2GiB，必须 `iter_batches` 流式读。

关键词（正文出现 ≥N 次才算）
---------------------------
physics / chemistry / quantum / thermodynamic / electromagnetic / optics /
relativity / particle / condensed matter / organic / inorganic / molecule /
atom / ion / acid / base / reaction / catalysis / polymer / spectroscopy

用法
----
    python _enwiki_filter.py --download-only
    python _enwiki_filter.py --group enwiki_physchem --min-hits 12
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import time
from array import array

import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
REPO = "wikimedia/wikipedia"
CONFIG = "20231101.en"
WORK = pathlib.Path("/root/enwiki")
OUTROOT = pathlib.Path("/root/enwiki_bins")
FLUSH_TOKENS = 4_000_000
SHARD_TOKENS = 400_000_000

PAT = re.compile(
    r"\b(physics|physicist|chemistry|chemist|chemical|quantum|thermodynamic|"
    r"electromagnetic|electromagnetism|optics|optical|relativity|"
    r"particle physics|condensed matter|organic chemistry|inorganic chemistry|"
    r"molecule|molecular|atom|atomic|ion|ionic|acid|base|alkali|oxidation|"
    r"reaction|reagent|catalysis|catalyst|polymer|spectroscopy|"
    r"crystal|semiconductor|superconductor|plasma|entropy|enthalpy|"
    r"mechanics|velocity|acceleration|momentum|wavefunction|photon|electron|"
    r"proton|neutron|isotope|nuclear)\b", re.I)


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def download():
    WORK.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    files = api.list_repo_files(REPO, repo_type="dataset")
    pq = sorted(f for f in files if f.startswith(CONFIG + "/") and f.endswith(".parquet"))
    say(f"{CONFIG}: {len(pq)} 个 parquet")
    total = 0
    for i, f in enumerate(pq, 1):
        t0 = time.time()
        p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=str(WORK))
        sz = os.path.getsize(p)
        total += sz
        say(f"  [{i}/{len(pq)}] {f.split('/')[-1]:26s} {sz/1e6:7.1f} MB "
            f"{time.time()-t0:5.0f}s · 累计 {total/1e9:.2f} GB")
    say(f"完成 {total/1e9:.2f} GB → {WORK}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--group", default="enwiki_physchem")
    ap.add_argument("--min-hits", type=int, default=12)
    ap.add_argument("--min-chars", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    a = ap.parse_args()

    download()
    if a.download_only:
        return 0

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tok)
    eos = tk.token_to_id("</s>") or 1
    out = OUTROOT / a.group
    out.mkdir(parents=True, exist_ok=True)
    st = {"group": a.group, "rows": 0, "matched": 0, "docs": 0, "chars": 0,
          "tokens": 0, "shard": 0, "shard_tokens": 0, "kw": {}, "samples": []}
    kws = {}
    buf = {"a": array("H"), "fh": None}

    def flush(force=False):
        if len(buf["a"]) < FLUSH_TOKENS and not force:
            return
        if not buf["a"]:
            return
        if buf["fh"] is None:
            buf["fh"] = open(out / f"{a.group}-{st['shard']:03d}.bin", "ab")
        buf["fh"].write(np.frombuffer(buf["a"], dtype=np.uint16).tobytes())
        st["tokens"] += len(buf["a"])
        st["shard_tokens"] += len(buf["a"])
        buf["a"] = array("H")
        if st["shard_tokens"] >= SHARD_TOKENS:
            buf["fh"].close()
            buf["fh"] = None
            st["shard"] += 1
            st["shard_tokens"] = 0

    import pyarrow.parquet as pq
    t0 = time.time()
    for path in sorted(WORK.rglob("*.parquet")):
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(batch_size=a.batch, columns=["title", "text"]):
            d = b.to_pydict()
            for title, text in zip(d["title"], d["text"]):
                st["rows"] += 1
                if not text or len(text) < a.min_chars:
                    continue
                hits = PAT.findall(text[:20000])
                if len(hits) < a.min_hits:
                    continue
                st["matched"] += 1
                st["chars"] += len(text)
                for h in set(x.lower() for x in hits):
                    kws[h] = kws.get(h, 0) + 1
                buf["a"].append(eos)
                buf["a"].extend(tk.encode(text).ids)
                st["docs"] += 1
                if len(st["samples"]) < 10:
                    st["samples"].append(title)
                flush()
        say(f"  {path.name} · 行 {st['rows']:,} · 命中 {st['matched']:,} · "
            f"{st['tokens']/1e6:.1f}M token · {(time.time()-t0)/60:.1f} min")

    flush(force=True)
    if buf["fh"]:
        buf["fh"].close()
    st["kw"] = dict(sorted(kws.items(), key=lambda kv: -kv[1])[:40])
    (out / f"{a.group}_state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    say("─" * 66)
    say(f"{a.group}: {st['matched']:,} 篇 · {st['chars']:,} 字 → {st['tokens']:,} token")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
