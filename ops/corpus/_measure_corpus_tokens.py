# -*- coding: utf-8 -*-
"""**我们的预训练语料到底有多少 token** —— 抽样实测，不借别人的压缩率。

## 为什么必须自己量

算 nanochat 那笔账时我用的是 **1.5676 字/token**，那个数出自
`scale-budget.json::char_coverage.bpe-32000` —— 而它是**在 `corpus/wiki-330m` 上量的**。
wiki 是规整书面语，压缩得最好；`mnbvc-big`（11 GB，占语料 88%）是**网友口语/论坛体**，
BPE 压缩率必然更差。**拿 wiki 的率去套 mnbvc，会把 token 数系统性低估。**

低估的后果不是学术问题：它直接决定「0.56B 一个通宵够不够」。

## 怎么量

每个语料目录抽 `--files` 个文件，每文件**头/中/尾各切 `--kb` KB**
（只取开头会系统性吃到标题和元信息）。用**我们自己的 bpe-32000** 分词器跑，得到
该目录的 `字/token`，再乘该目录的 `字符/字节` 密度外推到全量。
"""
from __future__ import annotations

import argparse
import gzip
import pathlib
import random
import sys

REPO = pathlib.Path("/root/autodl-tmp/Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

CORPUS = REPO / "corpus"
TEXT_EXT = {".txt", ".jsonl", ".json", ".md", ".csv", ".tsv"}


def dir_bytes(p: pathlib.Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def pick_files(d: pathlib.Path) -> list[pathlib.Path]:
    fs = [f for f in d.rglob("*") if f.is_file() and f.suffix.lower() in TEXT_EXT]
    if not fs:
        fs = [f for f in d.rglob("*") if f.is_file() and f.suffix != ".gz"]
    return fs


def grab(f: pathlib.Path, kb: int) -> str:
    """头/中/尾各切一段。**只取开头会系统性吃到标题/元信息。**"""
    try:
        if f.suffix == ".gz":
            with gzip.open(f, "rb") as fh:
                return fh.read(3 * kb * 1024).decode("utf-8", errors="ignore")
        size = f.stat().st_size
        with open(f, "rb") as fh:
            head = fh.read(kb * 1024)
            if size <= 3 * kb * 1024:
                return head.decode("utf-8", errors="ignore")
            fh.seek(size // 2)
            mid = fh.read(kb * 1024)
            fh.seek(max(0, size - kb * 1024))
            tail = fh.read(kb * 1024)
        return (head + mid + tail).decode("utf-8", errors="ignore")
    except Exception as e:                                   # noqa: BLE001
        print(f"      ⚠️ 读不了 {f.name}: {type(e).__name__}")
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=10)
    ap.add_argument("--kb", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer-dir", default=None, dest="tokdir",
                    help="直接指到 bpe-32000-pad32768/tokenizer 目录，绕开 resolve_tokenizer")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    from research import posttrain as PT
    from research.sample import load_bundle, resolve_tokenizer

    if a.tokdir:
        bundle = load_bundle(pathlib.Path(a.tokdir))
        print(f"分词器（显式指定）：{a.tokdir}")
    else:
        #: ⚠️ 挑 checkpoint 时**必须挑有 corpus_version 的那个**。
        #: 第一版用 `max(cks, key=size)`，而 `X.best.pt` 和 `X.pt` 一样大、
        #: 排序更靠前 ⇒ 挑中 `.best.pt` ⇒ 它 meta 里没有 corpus_version
        #: ⇒ resolve_tokenizer 报「找不到分词产物」。**看着像缺文件，其实是挑错了。**
        best = None
        for p in sorted((REPO / "checkpoints" / "runs").glob("*.pt")):
            try:
                _m, m = PT.load_ckpt(str(p), "cpu")
            except Exception:                                # noqa: BLE001
                continue
            if m.get("corpus_version") and m.get("tokenizer_name", "").startswith("bpe"):
                best = (p, m)
                break
        if best is None:
            raise SystemExit("没有带 corpus_version 的 bpe checkpoint，"
                             "请用 --tokenizer-dir 显式指定分词产物")
        ck, meta = best
        bundle = resolve_tokenizer(meta)
        print(f"分词器来自 {ck.name}（{ck.stat().st_size/2**20:.0f} MB，"
              f"corpus_version={meta.get('corpus_version')}）：{meta.get('tokenizer_name')}")
    print(f"抽样：每目录 {a.files} 文件，每文件 头/中/尾 各 {a.kb} KB\n")

    dirs = sorted([d for d in CORPUS.iterdir() if d.is_dir()], key=dir_bytes, reverse=True)
    rows = []
    print(f"  {'目录':<16}{'体积':>9}{'文件数':>8}{'抽样字':>10}{'抽样tok':>10}"
          f"{'字/token':>10}{'字/字节':>9}")
    print("  " + "-" * 76)
    for d in dirs:
        nb = dir_bytes(d)
        if nb == 0:
            continue
        fs = pick_files(d)
        if not fs:
            print(f"  {d.name:<16}{nb/2**30:>8.2f}G{'—':>8}    （没有可读文本文件）")
            continue
        sel = rng.sample(fs, min(a.files, len(fs)))
        texts = [t for t in (grab(f, a.kb) for f in sel) if t]
        if not texts:
            continue
        ch = sum(len(t) for t in texts)
        tk = sum(len(bundle.encode(t)) for t in texts)
        nb_s = sum(len(t.encode("utf-8")) for t in texts)
        if tk == 0 or nb_s == 0:
            continue
        ratio, dens = ch / tk, ch / nb_s
        rows.append(dict(name=d.name, nbytes=nb, nfiles=len(fs), ch=ch, tk=tk,
                         ratio=ratio, dens=dens))
        print(f"  {d.name:<16}{nb/2**30:>8.2f}G{len(fs):>8}{ch:>10,}{tk:>10,}"
              f"{ratio:>10.4f}{dens:>9.4f}")

    if not rows:
        print("  ✗ 什么都没数出来"); return 1

    print("  " + "-" * 76)
    print()
    print("  === 逐个目录外推（体积 × 该目录字符密度 ÷ 该目录字/token）===")
    print(f"  {'目录':<16}{'体积 G':>9}{'字/token':>11}{'字/字节':>10}"
          f"{'估算 tokens':>16}{'占总量':>9}")
    print("  " + "-" * 74)
    grand = sum(r["nbytes"] * r["dens"] / r["ratio"] for r in rows)
    for r in rows:
        est = r["nbytes"] * r["dens"] / r["ratio"]
        print(f"  {r['name']:<16}{r['nbytes']/2**30:>9.2f}{r['ratio']:>11.4f}"
              f"{r['dens']:>10.4f}{est/1e9:>15.3f}B{est/grand*100:>8.1f}%")
    print("  " + "-" * 74)
    print(f"  {'合计':<16}{'':>9}{'':>11}{'':>10}{grand/1e9:>15.3f}B")
    print()

    #: 对照组：全目录混在一起算一个平均压缩率（错的算法，列出来看差多少）
    ch_all = sum(r["ch"] for r in rows); tk_all = sum(r["tk"] for r in rows)
    naive = sum(r["nbytes"] * r["dens"] for r in rows) / (ch_all / tk_all)
    print(f"  对照（把全部目录当成同一个压缩率 {ch_all/tk_all:.4f} 的混算）："
          f"{naive/1e9:.3f}B tokens")
    print(f"  ⇒ 两者差 {(grand/naive-1)*100:+.1f}% —— 这就是「逐目录量」相对"
          f"「拿 wiki 的率套全体」省下的误差")
    print()
    print(f"  ★ 实测合计 = **{grand/1e9:.3f}B tokens**")
    print(f"    之前借 wiki 压缩率估的 3.70B ⇒ 现在{'上修' if grand>3.70e9 else '下修'} "
          f"到 {grand/1e9:.2f}B（{grand/3.70e9:.2f} 倍）")
    print(f"    0.56B 模型跑完这个语料一遍 = 6×0.561e9×{grand:.3e} = "
          f"{6*0.561e9*grand:.3e} FLOPs "
          f"= {6*0.561e9*grand/(125.81e12*3600):.1f} 卡时 "
          f"= ¥{6*0.561e9*grand/(125.81e12*3600)*5.59:.0f} "
          f"= 2 卡 {6*0.561e9*grand/(125.81e12*3600)/2:.1f} 小时")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
