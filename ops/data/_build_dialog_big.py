# -*- coding: utf-8 -*-
"""对话语料扩充（2026-11-22）：LCCC + Belle 多轮 + Firefly + MOSS-003 → 去重/清洗/切片 → 编码成 dialog_zh2 桶。

目标：~120M token 唯一中文对话，让 mid/decay 里"对话"只跑 ~1 遍。
产物：/root/autodl-tmp/corpus-v21/dialog_zh2/dialog_zh2-000.bin（uint16 + EOS）
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import pathlib
import re
import sys
import urllib.request

import numpy as np
from tokenizers import Tokenizer

MIRROR = "https://hf-mirror.com/datasets"
DL = pathlib.Path("/root/autodl-tmp/_dl")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/dialog_zh2")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
TARGET = 120_000_000
EOS = 1
CJK = re.compile(r"[\u4e00-\u9fff]")
URL_RE = re.compile(r"https?://\S+")
HTML_RE = re.compile(r"<[^>]{1,40}>")

SOURCES = [
    ("lccc", f"{MIRROR}/silver/lccc/resolve/main/lccc_large.jsonl.gz"),
    ("belle", f"{MIRROR}/BelleGroup/multiturn_chat_0.8M/resolve/main/multiturn_chat_0.8M.json"),
    ("firefly", f"{MIRROR}/YeungNLP/firefly-train-1.1M/resolve/main/firefly-train-1.1M.jsonl"),
    ("moss", f"{MIRROR}/fnlp/moss-003-sft-data/resolve/main/moss-003-sft-data.jsonl"),
]


def download(name: str, url: str) -> pathlib.Path | None:
    DL.mkdir(parents=True, exist_ok=True)
    p = DL / pathlib.Path(url).name
    if p.exists() and p.stat().st_size > 1 << 20:
        print(f"[{name}] 已存在 {p.name} {p.stat().st_size/1e6:.0f} MB", flush=True)
        return p
    try:
        print(f"[{name}] 下载 {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        with urllib.request.urlopen(req, timeout=180) as r, p.open("wb") as f:
            n = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                n += len(chunk)
                if n % (100 << 20) < (1 << 20):
                    print(f"   {name} {n/1e6:.0f} MB", flush=True)
        print(f"[{name}] 完成 {p.stat().st_size/1e6:.0f} MB", flush=True)
        return p
    except Exception as exc:  # noqa: BLE001
        print(f"[{name}] 失败 {type(exc).__name__}: {exc}", flush=True)
        return None


def iter_text(p: pathlib.Path):
    """按来源格式产出纯文本（多轮拼成 问/答 轮次）。"""
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8", errors="replace") as fh:
        buf = fh.read(4 << 20)
        if buf.lstrip().startswith("[") and p.suffix == ".json":     #: Belle 是 JSON 数组
            fh.seek(0)
            try:
                for r in json.load(fh):
                    yield r
            except Exception as exc:  # noqa: BLE001
                print("  json 解析失败:", exc, flush=True)
            return
        fh.seek(0)
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def turns_to_text(r) -> str | None:
    #: silver/lccc：一行就是一个 list[str]（已分字带空格）
    if isinstance(r, list) and all(isinstance(x, str) for x in r):
        out = []
        for i, s in enumerate(r):
            s = re.sub(r"(?<=[\u4e00-\u9fff]) (?=[\u4e00-\u9fff])", "", str(s).strip())
            if s:
                out.append(("问：" if i % 2 == 0 else "答：") + s)
        return "\n".join(out) + "\n" if out else None
    turns = r.get("dialog") or r.get("conversations") or r.get("messages")
    if not turns:
        q = r.get("instruction") or r.get("question") or r.get("prompt") or ""
        a = r.get("output") or r.get("answer") or r.get("response") or ""
        q, a = str(q).strip(), str(a).strip()
        return f"问：{q}\n答：{a}\n" if q and a else None
    out = []
    for i, t in enumerate(turns):
        if isinstance(t, dict):
            role = str(t.get("role") or t.get("from") or "")
            txt = str(t.get("content") or t.get("value") or "").strip()
            if role in ("system",):
                continue
            tag = "答：" if role in ("assistant", "gpt", "bot") else "问："
        else:
            txt = str(t).strip()
            tag = "答：" if i % 2 else "问："
        if txt:
            out.append(f"{tag}{txt}")
    return "\n".join(out) + "\n" if out else None


def clean(txt: str) -> str | None:
    txt = HTML_RE.sub("", txt)
    txt = URL_RE.sub("", txt)
    txt = re.sub(r"[ \t]+", " ", txt).strip()
    if len(txt) < 20 or len(txt) > 2000:
        return None
    if len(CJK.findall(txt)) < 0.3 * len(txt):
        return None
    return txt


def main() -> int:
    tok = Tokenizer.from_file(TOK)
    OUT.mkdir(parents=True, exist_ok=True)
    binp = OUT / "dialog_zh2-000.bin"
    seen: set[str] = set()
    total = 0
    stats = {}
    with binp.open("wb") as fo, gzip.open(OUT / "dialog_zh2.txt.gz", "wt", encoding="utf-8") as txt_out:
        for name, url in SOURCES:
            p = download(name, url)
            if p is None:
                stats[name] = 0
                continue
            got = rows = 0
            for r in iter_text(p):
                items = r if isinstance(r, list) else [r]
                for it in items:
                    if isinstance(it, str):
                        it = [it]
                    if not (isinstance(it, dict) or isinstance(it, list)):
                        continue
                    t = turns_to_text(it)
                    if not t:
                        continue
                    t = clean(t)
                    if not t:
                        continue
                    h = hashlib.sha1("".join(t.split()).encode("utf-8")).hexdigest()[:16]
                    if h in seen:
                        continue
                    seen.add(h)
                    ids = tok.encode(t).ids + [EOS]
                    if not (8 <= len(ids) <= 1200):
                        continue
                    fo.write(np.asarray(ids, dtype=np.uint16).tobytes())
                    if rows < 20000:
                        txt_out.write(t)
                    total += len(ids)
                    got += len(ids)
                    rows += 1
                    if total >= TARGET:
                        break
                if total >= TARGET:
                    break
            stats[name] = {"rows": rows, "tokens": got}
            print(f"[{name}] {rows:,} 段 · {got/1e6:.1f}M token · 累计 {total/1e6:.1f}M", flush=True)
            if total >= TARGET:
                break

    (OUT / "state.json").write_text(json.dumps(
        {"tokens": total, "shards": [binp.name], "stats": stats,
         "note": "中文对话大桶：LCCC+Belle+Firefly+MOSS，去重清洗后"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写出 {binp} · {total/1e6:.1f}M token · {binp.stat().st_size/1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
