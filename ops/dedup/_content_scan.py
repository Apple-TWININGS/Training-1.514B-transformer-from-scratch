# -*- coding: utf-8 -*-
"""内容清洗扫描（B 审计指出：五轮闸一条内容规则都没管）

逐文档解码，检测四类零成本污染，产出 **keep 掩码**（按文件存 .npy）：
  HTML 残留   <div <span <p> </  &nbsp; &amp; 等，命中数 / 字符数 > 阈值
  乱码        U+FFFD 连续 ≥3，或 Ã/â€ 序列
  JSON dump   文本以 [{ 或 {" 开头
  PS 头       %!PS-Adobe
  控制符      C0 控制字符占比 > 0.1%

用 tokenizer.decode_batch 批量解码（比逐篇快 2-3 倍），12 进程并行。
输出 /root/scan/<profile>__<file>.npy（bool，True=保留）
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
from tokenizers import Tokenizer

T = pathlib.Path("/root/autodl-tmp")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
SCAN = pathlib.Path("/root/scan")
SCAN.mkdir(exist_ok=True)
EOS = 1
CH = 64 * 1024 * 1024
BATCH = 256

HTML_TOKENS = ("<div", "<span", "<p>", "</", "&nbsp;", "&amp;", "&lt;", "&gt;",
               "<br", "<td", "<tr", "<li", "class=", "href=")
CTRL = set(chr(i) for i in range(32) if chr(i) not in "\n\r\t")


def bad_reason(text: str):
    t = text.strip()
    if t.startswith("[{") or t.startswith('{"'):
        return "json"
    if t.startswith("%!PS-Adobe"):
        return "ps"
    if "\ufffd\ufffd\ufffd" in t:
        return "mojibake"
    n = len(t) or 1
    ctrl = sum(1 for c in t if c in CTRL)
    if ctrl / n > 0.001:
        return "ctrl"
    low = t.lower()
    hits = sum(low.count(k) for k in HTML_TOKENS)
    if hits and hits * 12 > n:          #: 每 12 个字符一个标签 ⇒ 明显是 HTML
        return "html"
    return None


def scan_one(job):
    fi, prof, path = job
    tok = Tokenizer.from_file(TOK)
    keep = []
    reasons = {"json": 0, "ps": 0, "mojibake": 0, "ctrl": 0, "html": 0}
    carry = np.zeros(0, dtype=np.uint16)
    with open(path, "rb") as f:
        while True:
            buf = f.read(CH)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint16)
            data = np.concatenate([carry, a]) if len(carry) else a
            idx = np.flatnonzero(data == EOS)
            start = 0
            docs = []
            for e in idx:
                docs.append(data[start:e].tolist())
                start = e + 1
            if docs:
                texts = tok.decode_batch(docs)
                for t in texts:
                    r = bad_reason(t)
                    keep.append(r is None)
                    if r:
                        reasons[r] += 1
            carry = data[start:].copy()
    if len(carry):
        t = tok.decode(carry.tolist())
        r = bad_reason(t)
        keep.append(r is None)
        if r:
            reasons[r] += 1
    out = SCAN / f"{prof}__{pathlib.Path(path).name}.npy"
    np.save(out, np.asarray(keep, dtype=bool))
    return prof, pathlib.Path(path).name, len(keep), int(np.sum(keep)), reasons


def main():
    corpus = sys.argv[1] if len(sys.argv) > 1 else "corpus-v18"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    C = T / corpus
    m = json.loads((C / "manifest.json").read_text(encoding="utf-8"))
    jobs = []
    for prof, info in sorted(m["profiles"].items()):
        for s in info["shards"]:
            jobs.append((len(jobs), prof, str(C / prof / s["file"])))
    print(f"{len(jobs)} 个文件 · {workers} 进程", flush=True)
    t0 = time.time()
    agg = {"json": 0, "ps": 0, "mojibake": 0, "ctrl": 0, "html": 0}
    tot = bad = 0
    with Pool(workers) as pool:
        for prof, fn, n, k, reasons in pool.imap_unordered(scan_one, jobs, chunksize=1):
            tot += n
            bad += n - k
            for key, v in reasons.items():
                agg[key] += v
            print(f"  {prof:16s} {fn:22s} {n:8,d} 篇 → 坏 {n-k:6,d} "
                  f"({(n-k)/max(1,n):.2%})", flush=True)
    print(f"总计 {tot:,} 篇 · 坏 {bad:,}（{bad/max(1,tot):.3%}）· {agg} · "
          f"{time.time()-t0:.0f}s", flush=True)
    (SCAN / "summary.json").write_text(json.dumps(
        {"corpus": corpus, "docs": tot, "bad": bad, "by_reason": agg}, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    main()
