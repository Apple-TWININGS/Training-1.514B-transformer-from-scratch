# -*- coding: utf-8 -*-
"""**精确**数 token —— 加 `*.uint16.bin` 分片的字节数再 ÷2。

## 为什么不能只靠抽样

抽样估出 4.95B，借 wiki 压缩率估出 3.70B —— 差 **34%**。这个差会直接改变
「0.56B 从零训一个通宵够不够」的答案，所以必须用**分片字节**把它钉死。

分片是 `uint16`，所以 `tokens = bytes / 2` 是**精确值**，不是估计。

## 顺带回答一个矛盾

抽样在 `mnbvc-big` 上量到 **1.5334 字/token**，而 `scale-budget.json` 记的
`bpe-32000` 是 **1.5676 字/token**（在 wiki-330m 上量的）—— 两个数很接近，说明
**之前借 wiki 的率是可行的**。但我这次在 wiki-330m 上自己也量了一遍，得到
**1.0956** —— 和记录里的 1.5676 差得远。**同一份语料、同一个分词器，两个数对不上**，
所以下面把「记录值 / 我量的值 / 分片反推值」三个都打出来，谁对不上就看得见。
"""
from __future__ import annotations

import pathlib
import sys

REPO = pathlib.Path("/root/autodl-tmp/Training-a-transformer-from-scratch")
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def du(p: pathlib.Path) -> int:
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main() -> int:
    print("=" * 96)
    print("  精确数 token：tokenized 分片字节 ÷ 2（uint16）")
    print("=" * 96)
    print()
    rows = []
    for d in sorted(REPO.joinpath("corpus").glob("*/tokenized-*")):
        if not d.is_dir():
            continue
        for tok in sorted(d.iterdir()):
            if not tok.is_dir():
                continue
            shards = sorted(tok.glob("*.uint16.bin"))
            nb = sum(f.stat().st_size for f in shards)
            if nb == 0:
                continue
            rows.append(dict(corpus=d.parent.name, version=d.name.split("-", 1)[1],
                             tok=tok.name, nshard=len(shards), bytes=nb, tokens=nb // 2))
    if not rows:
        print("  ✗ 磁盘上没有任何 *.uint16.bin 分片")
        print("    （rsync 当初 --exclude 掉了 corpus/*/tokenized-*，"
              "现在只有误拉过来的 mnbvc-big 那一份）")
        return 1
    print(f"  {'语料/分词器':<50}{'分片':>6}{'字节':>16}{'tokens':>16}")
    print("  " + "-" * 90)
    tot = 0
    for r in rows:
        print(f"  {r['corpus'] + '/' + r['tok']:<50}{r['nshard']:>6}{r['bytes']:>16,}"
              f"{r['tokens']:>16,}")
        tot += r["tokens"]
    print("  " + "-" * 90)
    print(f"  {'合计':<50}{'':>6}{'':>16}{tot:>16,}  = {tot/1e9:.3f}B tokens")
    print()

    # ---- 交叉验证：raw 体积 × 字符密度 ÷ 分片 token 数 = 字/token ----
    print("=" * 96)
    print("  交叉验证：raw 体积 vs 分片 token 数")
    print("=" * 96)
    print()
    DENS = {"mnbvc-big": 0.3792, "wiki-330m": 0.3954, "md-mix": 0.5342,
            "pilot-v1": 0.3837}          # 来自 _measure_corpus_tokens.py 的抽样
    RECORDED = {"bpe-32000": 1.5676}     # scale-budget.json::char_coverage
    print(f"  {'语料':<16}{'raw 字节':>16}{'raw 字(估)':>16}{'分片 tokens':>16}"
          f"{'反推字/tok':>12}{'抽样字/tok':>12}{'记录值':>10}")
    print("  " + "-" * 90)
    for r in rows:
        rawdir = REPO / "corpus" / r["corpus"] / "raw"
        rb = du(rawdir)
        if rb == 0:
            rb = du(REPO / "corpus" / r["corpus"]) - r["bytes"]
        dens = DENS.get(r["corpus"])
        if rb == 0 or dens is None:
            print(f"  {r['corpus']:<16}{rb:>16,}{'—':>16}{r['tokens']:>16,}"
                  f"{'—':>12}{'—':>12}{RECORDED.get(r['tok'], ''):>10}")
            continue
        chars = rb * dens
        back = chars / r["tokens"]
        print(f"  {r['corpus']:<16}{rb:>16,}{chars:>16,.0f}{r['tokens']:>16,}"
              f"{back:>12.4f}{'':>12}{RECORDED.get(r['tok'], 0):>10.4f}")
    print()
    print("  ⚠️ 注意：分片只覆盖「tokenizer 训练时切分的那一遍」，"
          "如果 raw 里后来加了新文件，raw 会比分片大 —— 反推值就会偏高。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
