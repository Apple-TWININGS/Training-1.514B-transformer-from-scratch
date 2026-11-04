"""新料内容扫描（跑在 019）：把 add_1027 的 9 个分片解码回文本，数不可用文本。

为什么必须在 v19 打戳之前做
--------------------------
v18 的内容扫描是 0.069%（45,011/64,774,637 篇）。v19 新加了 796,549 篇，这批**没扫过**。
去重闸只管「重复」，不管「脏」—— 一篇 HTML 壳或 mojibake 不会和任何东西重复，
所以四轮闸一个都拦不住它。没扫过就写 dedup_checked=true 是在打假戳。

判据（与 v18 那次口径一致）
--------------------------
* ctrl      : 控制字符占比 > 2%（不含 \\n\\t\\r）
* mojibake  : 出现 Ã / â€ / ï¿½ / 锟斤拷 / 烫烫烫
* html      : <div / </p> / &nbsp; 命中 ≥ 3 次且文本里几乎没中文
* json      : 去空白后以 { 开头并以 } 结尾，且长度 < 4000
* ps        : 以 %!PS-Adobe 开头
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import time
from multiprocessing import Pool

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
SRC = T / "v19_add"
OUT = T / "v19_add" / "_scan.json"
TOK = T / "tokenizer65k" / "tokenizer.json"
EOS = 1

MOJI = re.compile(r"Ã.|â€|ï¿½|锟斤拷|烫烫烫")
HTML = re.compile(r"<div|</p>|&nbsp;|<br\s*/?>")
CJK = re.compile(r"[\u4e00-\u9fff]")
PS = re.compile(r"^%!PS-Adobe")


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def scan(path: str):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(TOK))
    bad = {"ctrl": 0, "mojibake": 0, "html": 0, "json": 0, "ps": 0}
    ndoc = 0
    samples = {k: [] for k in bad}
    with open(path, "rb") as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint16)
    eos = np.flatnonzero(data == EOS)
    start = 0
    for e in eos:
        ids = data[start:e + 1].tolist()
        start = e + 1
        ndoc += 1
        try:
            txt = tk.decode(ids, skip_special_tokens=True)
        except Exception:
            continue
        if not txt:
            continue
        n = len(txt)
        #: ctrl：去掉换行/制表后数控制字符
        ctrl = sum(1 for ch in txt if ord(ch) < 32 and ch not in "\n\t\r")
        hit = None
        if ctrl / n > 0.02:
            hit = "ctrl"
        elif MOJI.search(txt):
            hit = "mojibake"
        elif len(HTML.findall(txt)) >= 3 and len(CJK.findall(txt)) < 10:
            hit = "html"
        elif txt.strip().startswith("{") and txt.strip().endswith("}") and n < 4000:
            hit = "json"
        elif PS.match(txt):
            hit = "ps"
        if hit:
            bad[hit] += 1
            if len(samples[hit]) < 3:
                samples[hit].append(txt[:160])
    return pathlib.Path(path).stem, ndoc, bad, samples


def main():
    files = sorted(SRC.glob("*.bin"))
    say(f"扫 {len(files)} 个分片 · {sum(f.stat().st_size for f in files)/1e9:.2f} GB")
    t0 = time.time()
    tot_doc = 0
    agg = {"ctrl": 0, "mojibake": 0, "html": 0, "json": 0, "ps": 0}
    per = {}
    all_samples = {}
    with Pool(min(len(files), 9)) as pool:
        for name, ndoc, bad, samples in pool.imap_unordered(scan, [str(f) for f in files]):
            tot_doc += ndoc
            for k in agg:
                agg[k] += bad[k]
            per[name] = {"docs": ndoc, "bad": bad}
            for k, v in samples.items():
                if v and k not in all_samples:
                    all_samples[k] = v
            say(f"  {name:16s} {ndoc:8,d} 篇 · 坏 {sum(bad.values()):,} {bad}")
    total_bad = sum(agg.values())
    say(f"合计 {tot_doc:,} 篇 · 不可用 {total_bad:,} = {total_bad/max(1,tot_doc)*100:.3f}% · "
        f"{time.time()-t0:.0f}s")
    OUT.write_text(json.dumps({
        "docs": tot_doc, "bad_total": total_bad,
        "bad_rate": round(total_bad / max(1, tot_doc), 6),
        "by_kind": agg, "per_shard": per, "samples": all_samples,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"写出 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
