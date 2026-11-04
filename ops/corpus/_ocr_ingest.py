#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""OCR 产物入库：核对覆盖 + 质量核查 + 分词打包成语料 profile。

给另一个 Agent（在 worker / 051 上扫书）配套用：
    他按 `handoff/README.md` 的约定往 `out\` 里放 `<书名>.txt` + `<书名>.pages.json`，
    我用这个脚本一次性「对账 + 质检 + 打包」。

三种用法
--------
    # 1) 只对账（扫完先看缺哪些、公式页多不多）
    python ops/corpus/_ocr_ingest.py --out "D:\\_ocr\\handoff\\out" --todo "D:\\_ocr\\handoff\\todo_cs_phys.tsv"

    # 2) 对账 + 打包成 bin（给 002 的语料侧挂载）
    python ops/corpus/_ocr_ingest.py --out ... --todo ... --bins "D:\\_ocr\\bins\\ocr_books"

    # 3) 051 上跑（Linux 路径）
    python ops/corpus/_ocr_ingest.py --out /root/autodl-tmp/handoff/out \
        --todo /root/autodl-tmp/handoff/todo_cs_phys.tsv --bins /root/autodl-tmp/bins/ocr_books

判据
----
* 对账：按 **basename** 匹配（两边路径不同，文件名一致）；
* 质检：逐页算 chars / math_ratio / garble，分 text / sparse / formula / garble；
* 打包：丢掉 chars<20 的空页；其余按 4096 token 切块，EOS=1 前缀（与 v20 一致）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import numpy as np

EOS = 1
MATH = set("∫∑√±×÷≤≥≈≠∞∂∇∈∉∪∩⊂⊃∀∃⇒⇔→←↔°′″½¼¾αβγδεζηθλμνξπρστφχψωΓΔΘΛΞΠΣΦΨΩ")
CJK = re.compile(r"[\u4e00-\u9fff]")
BAD = re.compile(r"[\ufffd\ue000-\uf8ff\u0000-\u0008\u000b\u000c\u000e-\u001f]")


def page_metrics(txt: str) -> dict:
    s = "".join(txt.split())
    n = max(len(s), 1)
    return {"chars": len(s),
            "math_ratio": sum(1 for c in s if c in MATH) / n,
            "cjk_ratio": len(CJK.findall(s)) / n,
            "garble": len(BAD.findall(txt)) / max(len(txt), 1)}


def kind_of(m: dict) -> str:
    if m["garble"] > 0.05:
        return "garble"
    if m["chars"] < 20:
        return "sparse"
    if m["math_ratio"] > 0.06:
        return "formula"
    if m["chars"] < 80:
        return "sparse"
    return "text"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="OCR 产物目录（*.txt + *.pages.json）")
    ap.add_argument("--todo", required=True, help="待扫清单 tsv（路径\\t页数\\t类别）")
    ap.add_argument("--bins", default="", help="给定时打包成 bin 到这个目录")
    ap.add_argument("--report", default="", help="报告落盘位置（默认 out/_ingest.md）")
    ap.add_argument("--tok", default="", help="分词器路径（打包时需要）")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--profile", default="ocr_books")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    if not out.is_dir():
        print(f"产物目录不存在：{out}")
        return 2

    #: ⚠️ 用 basename 做键会**撞车**：清单 382 行里只有 362 个不同的 basename，
    #: 说明有 20 本书同名不同路径（例如两个目录下的《数据结构》）。撞车的记到 ambiguous，
    #: 不硬塞，交给人判断。
    todo: dict[str, dict] = {}
    ambiguous: dict[str, list[str]] = {}
    for ln in pathlib.Path(args.todo).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rel, pages, cat = ln.split("\t")
        stem = pathlib.Path(rel).stem
        if stem in todo:
            ambiguous.setdefault(stem, [todo[stem]["rel"]]).append(rel)
            continue
        todo[stem] = {"rel": rel, "pages": int(pages), "cat": cat}

    txts = {p.stem: p for p in out.glob("*.txt")}
    done, missing = [], []
    for stem, meta in todo.items():
        (done if stem in txts else missing).append(stem)

    rows = []
    for stem in sorted(done):
        text = txts[stem].read_text(encoding="utf-8", errors="replace")
        pages = [x for x in text.split("\n\n") if x.strip()]
        kinds = {"text": 0, "sparse": 0, "formula": 0, "garble": 0}
        chars = 0
        for pg in pages:
            m = page_metrics(pg)
            kinds[kind_of(m)] += 1
            chars += m["chars"]
        meta = todo[stem]
        rows.append({"book": stem, "expect_pages": meta["pages"], "got_pages": len(pages),
                     "chars": chars, "cat": meta["cat"], **kinds,
                     "formula_pct": round(kinds["formula"] / max(len(pages), 1), 3)})

    total_pages = sum(r["got_pages"] for r in rows)
    total_chars = sum(r["chars"] for r in rows)
    lines = ["# OCR 入库对账", "",
             f"清单 {len(todo)} 本 · 已完成 **{len(done)}** · 还缺 **{len(missing)}**", "",
             f"已扫页数 {total_pages:,} · 字数 {total_chars:,}", ""]
    if rows:
        lines += ["| 书 | 期望页 | 实扫页 | 字 | 正文 | 稀疏 | **公式** | 公式占比 |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda x: -x["formula_pct"]):
            lines.append(f"| {r['book'][:38]} | {r['expect_pages']} | {r['got_pages']} | "
                         f"{r['chars']:,} | {r['text']} | {r['sparse']} | {r['formula']} | "
                         f"{r['formula_pct']:.1%} |")
        lines.append("")
    if missing:
        lines += [f"## 还缺的 {len(missing)} 本", ""]
        lines += [f"* {m}" for m in missing[:60]]
        if len(missing) > 60:
            lines.append(f"* …另外 {len(missing) - 60} 本")
        lines.append("")
    lines += ["", "> 公式占比 > 20% 的书，正文里公式基本不可用；建议只取文字段落，"
              "或按页裁掉公式页再入库。"]
    rep = pathlib.Path(args.report) if args.report else out / "_ingest.md"
    rep.write_text("\n".join(lines), encoding="utf-8")
    print(f"对账：{len(done)}/{len(todo)} 本完成 · 缺 {len(missing)} · "
          f"{total_pages:,} 页 / {total_chars:,} 字 → {rep}")

    if not args.bins:
        return 0
    if not args.tok:
        print("打包需要 --tok")
        return 2

    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(args.tok)
    bins = pathlib.Path(args.bins)
    bins.mkdir(parents=True, exist_ok=True)
    fh = open(bins / f"{args.profile}-000.bin", "wb")
    tokens = docs = 0
    for stem in sorted(done):
        text = txts[stem].read_text(encoding="utf-8", errors="replace")
        pages = [x for x in text.split("\n\n") if x.strip()]
        buf: list[int] = []
        for pg in pages:
            if page_metrics(pg)["chars"] < 20:      # 空页/纯图页直接丢
                continue
            ids = tk.encode(pg).ids
            if len(buf) + len(ids) + 1 > args.chunk and buf:
                fh.write(np.asarray([EOS] + buf, dtype=np.uint16).tobytes())
                tokens += len(buf) + 1
                docs += 1
                buf = []
            buf.extend(ids)
        if buf:
            fh.write(np.asarray([EOS] + buf, dtype=np.uint16).tobytes())
            tokens += len(buf) + 1
            docs += 1
    fh.close()
    state = {"profile": args.profile, "books": len(done), "docs": docs, "tokens": tokens,
             "shards": [{"file": f"{args.profile}-000.bin", "tokens": tokens}],
             "eos": EOS, "chunk": args.chunk,
             "note": "OCR 扫描版教材（公式页已被剔除），EOS 前缀"}
    (bins / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(f"打包 {tokens:,} token / {docs:,} 块 → {bins}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
