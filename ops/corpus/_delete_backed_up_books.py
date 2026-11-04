#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按用户 2026-10-31 的批准，删两批**有备份/有替代**的书：

    ① `_去重结果3_内容级.csv` 里 keep=删除 的 186 本（1.63 GB）
       —— 内容级去重（文本 5-gram MinHash ≥0.85 / 扫描件 dHash），每个簇都保留了页数最多的一本
    ② `_txt_from_pdf/` 里已有非空文本的 PDF
       —— 文本已经抽出来了，PDF 冗余

安全措施
--------
* 只删 `E:\\BaiduNetdiskDownload\\_语料_20261027` 之下的文件（前缀校验，防误删）；
* ① 每本都先确认同簇的「保留」文件真的存在，否则跳过并记录；
* ② 只有 txt ≥ 1 KB 才算「已抽出」，空 txt 不删 PDF；
* 先 `--dry-run` 打一遍，加 `--confirm` 才真删；
* 全程写日志 `E:\\_transfer\\_delete_books.log`。

用户已确认：这些书百度网盘都有备份。
"""
from __future__ import annotations

import argparse
import csv
import pathlib

ROOT = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
DEDUP = pathlib.Path(r"E:\BaiduNetdiskDownload\_去重结果3_内容级.csv")
TXTDIR = ROOT / "_txt_from_pdf"
LOG = pathlib.Path(r"E:\_transfer\_delete_books.log")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="真的删（不加只演练）")
    args = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG, "a", encoding="utf-8")

    def note(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")

    note(f"\n===== {('真删' if args.confirm else '演练')} · root={ROOT} =====")
    removed = skipped = 0
    freed = 0

    # ① 内容级重复
    rows = list(csv.DictReader(open(DEDUP, encoding="utf-8-sig", errors="replace")))
    keeps = {r["cluster"] for r in rows if r.get("keep") == "保留"}
    keep_ok = set()
    for r in rows:
        if r.get("keep") != "保留":
            continue
        f = ROOT / (r.get("path") or "")
        if f.is_file():
            keep_ok.add(r["cluster"])
    note(f"[①] 重复簇 {len(keeps)} 个，其中 {len(keep_ok)} 个的保留本确认存在")
    for r in rows:
        if r.get("keep") != "删除":
            continue
        if r["cluster"] not in keep_ok:
            note(f"   跳过（保留本缺失）：{r.get('path')}")
            skipped += 1
            continue
        f = ROOT / (r.get("path") or "")
        if not f.is_file() or ROOT not in f.parents:
            skipped += 1
            continue
        sz = f.stat().st_size
        if args.confirm:
            f.unlink()
        removed += 1
        freed += sz
        if removed % 40 == 0:
            note(f"   已处理 {removed} 本 · {freed / 1e9:.2f} GB")

    # ② 已有 txt 的 PDF
    stems = {}
    if TXTDIR.is_dir():
        for t in TXTDIR.rglob("*.txt"):
            try:
                if t.stat().st_size >= 1024:
                    stems[t.stem] = t
            except OSError:
                pass
    note(f"[②] 已有非空文本 {len(stems)} 份，开始找对应 PDF")
    txt_removed = txt_freed = 0
    for pdf in ROOT.rglob("*.pdf"):
        if ROOT not in pdf.parents:
            continue
        if pdf.stem in stems:
            sz = pdf.stat().st_size
            if args.confirm:
                try:
                    pdf.unlink()
                except OSError as e:
                    note(f"   删失败 {pdf.name[:40]}: {e}")
                    continue
            txt_removed += 1
            txt_freed += sz
            if txt_removed % 60 == 0:
                note(f"   PDF(有txt) 已处理 {txt_removed} 本 · {txt_freed / 1e9:.2f} GB")

    note(f"\n结果：① 重复 {removed} 本 {freed / 1e9:.2f} GB · "
         f"② 有txt的PDF {txt_removed} 本 {txt_freed / 1e9:.2f} GB · "
         f"跳过 {skipped} · 合计释放 {(freed + txt_freed) / 1e9:.2f} GB")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
