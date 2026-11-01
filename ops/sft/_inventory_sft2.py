#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第二轮盘点：大 JSON（单行 `{"sft":[...]}`）用字节计数，不再靠"首行解析"。

上一轮把 `out/sft-qa5-*.json` 都判成「行不是合法 JSON」——因为它们整个文件就是一行
超大 JSON。这里改成：
  · 首 4 KB 里出现 `{"sft"` ⇒ 混合包，用 `"prompt"` 出现次数数条数（快，纯字节扫）；
  · 首 4 KB 里是 `[` 或 `\ufeff[` ⇒ JSON 数组；
  · 其它按 jsonl 行数。
"""
from __future__ import annotations

import json
import pathlib

ROOTS = {
    "docs": pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs"),
    "小模型语料": pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料"),
    "E盘_SFT": pathlib.Path(r"E:\BaiduNetdiskDownload\_SFT_20261027"),
}
OUT = pathlib.Path("docs/sft/_inventory2.json")


def count_sub(hay: bytes, needle: bytes) -> int:
    return hay.count(needle)


def scan(path: pathlib.Path) -> dict:
    size = path.stat().st_size
    head = b""
    with open(path, "rb") as f:
        head = f.read(4096)
    txt = head.decode("utf-8", "replace").lstrip("\ufeff \r\n\t")
    rec = {"path": str(path), "mb": round(size / 1e6, 2), "kind": "?", "n": 0}
    if not txt:
        rec["kind"] = "空"
        return rec
    if (txt.startswith('{"sft"') or txt.startswith('{"SFT"')
            or (txt.startswith("{") and '"sft"' in head.decode("utf-8", "replace")[:4000])):
        # ⚠️ pretty-print 的混合包首行是 `{` 而不是 `{"sft"` —— 上一版就漏判成 jsonl 了
        n = 0
        with open(path, "rb") as f:
            while True:
                chunk = f.read(8 * 1024 * 1024)
                if not chunk:
                    break
                n += count_sub(chunk, b'"prompt"')
        rec.update(kind="混合包 {sft:[...]}", n=n)
    elif txt.startswith("["):
        n = 0
        with open(path, "rb") as f:
            while True:
                chunk = f.read(8 * 1024 * 1024)
                if not chunk:
                    break
                n += count_sub(chunk, b'"instruction"') or count_sub(chunk, b'"prompt"')
        rec.update(kind="JSON 数组", n=n)
    else:
        n = 0
        with open(path, "rb") as f:
            for _ in f:
                n += 1
        rec["kind"] = "jsonl/文本"
        rec["n"] = n
    return rec


def main() -> int:
    rows = []
    for tag, root in ROOTS.items():
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if p.suffix.lower() not in (".json", ".jsonl") or not p.is_file():
                continue
            if p.stat().st_size < 200_000:      # 小文件（样例/清单）单独归类
                continue
            try:
                r = scan(p)
            except OSError:
                continue
            r["root"] = tag
            r["rel"] = str(p.relative_to(root))
            rows.append(r)
    rows.sort(key=lambda r: -r["mb"])
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} 个 >200KB 的 SFT 候选文件 → {OUT}\n")
    print(f"{'MB':>8} {'条数':>12} {'类型':<20} 文件")
    for r in rows[:30]:
        print(f"{r['mb']:>8.1f} {r['n']:>12,} {r['kind']:<20} {r['rel'][:64]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
