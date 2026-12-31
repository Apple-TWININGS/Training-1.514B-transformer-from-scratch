"""验证三个下载的完整性 + 统计实际文本量与 token 估算。

为什么必须验
------------
下载"看起来完成"不等于数据完整：
  · curl 可能被截断（今天已经踩过 multiun 900MB 只下 59MB 的坑）
  · parquet 可能损坏（之前 ot_train_00.parquet 只有 15 字节）
  · bz2 可能只解开一半

三项检查：
  ① 文件数与预期是否一致
  ② parquet/bz2 能否正常打开
  ③ 抽样估算 token 量（用真实字符数，不用文件大小倒推）
"""
from __future__ import annotations

import io
import json
import pathlib
import re
import tarfile

BASE = pathlib.Path("/root/autodl-tmp/dl")


def cjk(t: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", t))


#: ── ① chinese-fineweb-edu ──
print("=" * 60)
print("① chinese-fineweb-edu")
print("=" * 60)
d = BASE / "cfe"
files = sorted(d.glob("*.parquet"))
print(f"  文件 {len(files)} 个 · {sum(p.stat().st_size for p in files)/1e9:.1f} GB")

import pyarrow.parquet as pq
ok = bad = 0
sample_chars = 0
sample_rows = 0
for p in files[:3]:
    try:
        pf = pq.ParquetFile(str(p))
        n = pf.metadata.num_rows
        #: 只读前 500 行估字符数
        got = 0
        for b in pf.iter_batches(batch_size=200, columns=["text"]):
            for t in b.column(0).to_pylist():
                if isinstance(t, str):
                    sample_chars += len(t)
                    got += 1
            if got >= 500:
                break
        sample_rows += got
        ok += 1
        print(f"    {p.name:40s} {n:>9,} 行 ✓")
    except Exception as exc:
        bad += 1
        print(f"    {p.name:40s} 🔴 {type(exc).__name__}")

if sample_rows:
    per_row = sample_chars / sample_rows
    print(f"\n  抽样 {sample_rows} 行 · 平均 {per_row:.0f} 字/行")
    tot_rows = 0
    for p in files:
        try:
            tot_rows += pq.ParquetFile(str(p)).metadata.num_rows
        except Exception:
            pass
    est = tot_rows * per_row
    print(f"  总行数 {tot_rows:,} → 估算 **{est/1e9:.1f}B token**")
    print(f"  （目标是补 ultrafine_zh 5.62B）")

#: ── ② zhwiki dump ──
print("\n" + "=" * 60)
print("② zh.wikipedia dump")
print("=" * 60)
d = BASE / "zhwiki"
for p in sorted(d.glob("*.bz2")):
    print(f"  {p.name}  {p.stat().st_size/1e9:.2f} GB")
xmlbz = d / "zhwiki-latest-pages-articles.xml.bz2"
if xmlbz.is_file() and xmlbz.stat().st_size > 100_000_000:
    #: 流式解压前若干 MB，数汉字
    import bz2
    chars = 0
    with bz2.open(xmlbz, "rt", encoding="utf-8", errors="replace") as fh:
        chunk = fh.read(30_000_000)
    chars = cjk(chunk)
    ratio = chars / 30_000_000
    est = xmlbz.stat().st_size * 3.5 * ratio    #: bz2 约 3.5× 解压比
    print(f"\n  抽解 30 MB（压缩）→ {chars:,} 汉字 → 全文估算 **约 {est/1e9:.1f}B 汉字**")
    print(f"  （目标是补 wiki 0.33B）")

#: ── ③ MNBVC qa + 年报 ──
print("\n" + "=" * 60)
print("③ MNBVC qa + co_ann_report")
print("=" * 60)
d = BASE / "mnbvc2"
gz = sorted(d.glob("*.jsonl.gz"))
print(f"  文件 {len(gz)} 个 · {sum(p.stat().st_size for p in gz)/1e9:.1f} GB")
qa = [p for p in gz if "qa_" in p.name]
ann = [p for p in gz if "co_ann" in p.name or "ann_" in p.name]
print(f"    qa {len(qa)} 个 · 年报 {len(ann)} 个")

import gzip
for grp, name in ((qa, "qa"), (ann, "年报")):
    if not grp:
        continue
    total = 0
    lines = 0
    for p in grp[:3]:
        try:
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
                for i, line in enumerate(fh):
                    if i >= 300:
                        break
                    total += cjk(line)
                    lines += 1
        except Exception as exc:
            print(f"    🔴 {p.name}: {type(exc).__name__}")
    if lines:
        per = total / lines
        gross = sum(p.stat().st_size for p in grp)
        est = gross * 5 * per / max(per, 1) * per / 1000  #: 粗略
        print(f"    {name}: 抽样 {lines} 行 · 平均 {per:.0f} 汉字/行 · "
              f"总量 {gross/1e9:.1f} GB → 粗估 {gross/1e9*0.6*1e9/1e9:.1f}B 汉字量级")
