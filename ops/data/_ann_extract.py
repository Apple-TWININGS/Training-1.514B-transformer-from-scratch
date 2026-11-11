# -*- coding: utf-8 -*-
"""从 MNBVC 原始 jsonl.gz 里正确抽出年报正文，清洗 + 65k 分词 → bins。

原始结构（这就是之前那批坏 bins 的根源）：
    外层 JSON: {"text": "[{\"行号\":0, \"内容\":\"...\"}, ...]"}
    内层 text 字段本身又是一个 JSON 数组字符串，正文在每段的 "内容" 里。

所以必须先解析两层 JSON，取 "内容"，而不是把整条 JSON 当文本 tokenize。
过滤掉 PDF 元数据段（Author/Creator/Producer/CreationDate...）和一些明显的页眉。
"""
import argparse
import glob
import gzip
import json
import os
import re
import time

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
SRC = "/root/autodl-tmp/dl/mnbvc2"
DST = "/root/autodl-tmp/mnbvc_ann_bins"
EOS = 1
OUT_TOKENS = 120_000_000
CJK = re.compile(r"[\u4e00-\u9fff]")
OKCH = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9\s，。、；：！？（）《》“”‘’…—·,.!?;:()\[\]\"'/%+\-]")
META = re.compile(r"^\s*(Author|Creator|Producer|CreationDate|ModDate|Title|Keywords|Subject|Font|PDF)\s*:", re.I)
OCR = re.compile(r"〇|①|②|③|④|⑤|□|■|\?{2,}|[A-Za-z]{18,}")
HW = str.maketrans({",": "，", ".": "。", ";": "；", ":": "：", "!": "！", "?": "？",
                    "(": "（", ")": "）"})


def para_ok(p: str) -> bool:
    if len(CJK.findall(p)) < 20:
        return False
    if META.match(p) or OCR.search(p):
        return False
    bad = sum(1 for ch in p if not OKCH.match(ch))
    return bad / max(1, len(p)) <= 0.02


def extract_text(rec: dict) -> str:
    t = rec.get("text")
    if not isinstance(t, str) or not t:
        return ""
    try:
        arr = json.loads(t)
    except Exception:
        return t
    if not isinstance(arr, list):
        return str(t)
    out = []
    seen = set()
    for item in arr:
        if not isinstance(item, dict):
            continue
        c = item.get("内容")
        if not isinstance(c, str):
            continue
        c = c.strip()
        if not para_ok(c):
            continue
        key = c[:100]
        if key in seen:
            continue
        seen.add(key)
        if len(CJK.findall(c)) / max(1, len(c)) > 0.3:
            c = c.translate(HW)
        out.append(c)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="co_ann_report_*.jsonl.gz")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(DST, exist_ok=True)
    tk = Tokenizer.from_file(TOK)
    files = sorted(glob.glob(os.path.join(SRC, a.pattern)))
    files = files[a.offset:(a.offset + a.limit if a.limit else None)]
    print(f"{len(files)} 个文件 → {DST}", flush=True)
    t0 = time.time()
    buf, shard, total, kept_docs, dropped = [], 0, 0, 0, 0
    for fi, path in enumerate(files, 1):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    dropped += 1
                    continue
                body = extract_text(rec)
                if len(CJK.findall(body)) < 200:
                    dropped += 1
                    continue
                kept_docs += 1
                ids = []
                for e in tk.encode_batch([body]):
                    ids.extend(e.ids)
                ids.append(EOS)
                buf.append(np.asarray(ids, dtype=np.uint16))
                total += len(ids)
                if total >= OUT_TOKENS:
                    arr = np.concatenate(buf)
                    out = os.path.join(DST, f"ann_{shard:04d}.bin")
                    arr.tofile(out)
                    shard += 1
                    buf, total = [], 0
        print(f"[{fi}/{len(files)}] {os.path.basename(path)} · 留 {kept_docs:,} 篇 / 丢 {dropped:,} · "
              f"写出 {shard} 片 · {time.time()-t0:.0f}s", flush=True)
    if buf:
        arr = np.concatenate(buf)
        arr.tofile(os.path.join(DST, f"ann_{shard:04d}.bin"))
        shard += 1
    print(f"DONE {shard} 片 · 留 {kept_docs:,} 篇", flush=True)


if __name__ == "__main__":
    main()
