"""下载 Project Gutenberg 英文公版书（英文人文的唯一大来源）。

为什么值得单独做
----------------
v20 的英文人文只有 0.685B（`en_dedup` + `en_plus3`），且实测**不含 Gutenberg 正文**
（`*** START OF` 命中 0）。Gutenberg 有 7 万多本英文公版书，是补英文人文最干净的路：
· 公版，无版权风险
· 已人工校对（Gutenberg 的 OCR 质量远好于自扫）
· 覆盖文学/哲学/科学史/游记

做法
----
① 拉 `pg_catalog.csv`（约 1.3 万行？实测更大），筛 `Language` 含 en、`Type` 为 Text
② 优先取「有作者、标题长度合理、非字典/非期刊」的书
③ 每本抓 `cache/epub/<id>/pg<id>.txt`，剥掉 Gutenberg 的头尾模板
④ 落 jsonl（source/title/author/text），交给分词脚本

参数
----
    --n 3000        取多少本
    --min-chars     单本最少字符（过滤碎片）
    --skip          已有 id 数（续跑用）
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import pathlib
import random
import re
import ssl
import time
import urllib.request

OUTDIR = pathlib.Path(r"D:\_gutenberg")
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)"}
CAT_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"

#: 头尾模板
START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\n", re.I)
END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*", re.I)


def fetch(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return r.read()


def clean(t: str) -> str:
    m = START.search(t)
    if m:
        t = t[m.end():]
    m = END.search(t)
    if m:
        t = t[:m.start()]
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--min-chars", type=int, default=20000)
    ap.add_argument("--out", default=str(OUTDIR / "gutenberg.jsonl"))
    a = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    cat = OUTDIR / "pg_catalog.csv"
    if not cat.is_file():
        print("拉 catalog…", flush=True)
        cat.write_bytes(fetch(CAT_URL, timeout=300))
    rows = list(csv.DictReader(io.StringIO(cat.read_text(encoding="utf-8", errors="replace"))))
    print(f"catalog {len(rows):,} 行 · 字段 {list(rows[0])[:8]}")

    #: 筛：英文 + 正文 + 有作者
    cand = []
    for r in rows:
        lang = (r.get("Language") or "")
        typ = (r.get("Type") or "")
        if "en" not in lang.lower().split(";")[0]:
            continue
        if typ and typ.lower() != "text":
            continue
        if not (r.get("Authors") or "").strip():
            continue
        t = (r.get("Title") or "").strip()
        if len(t) < 3 or re.search(r"dictionary|encyclop|magazine|catalog|almanac", t, re.I):
            continue
        try:
            tid = int(r.get("Text#") or 0)
        except ValueError:
            continue
        if tid <= 0:
            continue
        cand.append((tid, t, (r.get("Authors") or "")[:80]))
    print(f"候选 {len(cand):,} 本（英文 + Text + 有作者）")

    random.seed(20261029)
    random.shuffle(cand)                 #: 打散，避免只取编号靠前的
    out = pathlib.Path(a.out)
    done_ids = set()
    if out.is_file():
        with out.open(encoding="utf-8") as f:
            for ln in f:
                try:
                    done_ids.add(json.loads(ln).get("id"))
                except Exception:  # noqa: BLE001
                    pass
        print(f"续跑：已有 {len(done_ids):,} 本")

    n_ok = n_fail = n_skip = 0
    with out.open("a", encoding="utf-8") as f:
        for tid, title, author in cand:
            if n_ok >= a.n:
                break
            if tid in done_ids:
                continue
            try:
                raw = fetch(f"https://www.gutenberg.org/cache/epub/{tid}/pg{tid}.txt")
                text = clean(raw.decode("utf-8", errors="replace"))
            except Exception as e:  # noqa: BLE001
                n_fail += 1
                if n_fail % 20 == 0:
                    print(f"  失败 {n_fail}（{type(e).__name__}）", flush=True)
                continue
            if len(text) < a.min_chars:
                n_skip += 1
                continue
            f.write(json.dumps({"id": tid, "title": title, "author": author, "text": text},
                               ensure_ascii=False) + "\n")
            n_ok += 1
            if n_ok % 100 == 0:
                print(f"  已下 {n_ok:,} 本 · 失败 {n_fail} · 太短跳过 {n_skip} · "
                      f"文件 {out.stat().st_size/1e6:.0f} MB", flush=True)
            time.sleep(0.15)
    print(f"\n完成：{n_ok:,} 本 · 失败 {n_fail} · 太短 {n_skip} · {out} "
          f"（{out.stat().st_size/1e9:.2f} GB）")


if __name__ == "__main__":
    main()
