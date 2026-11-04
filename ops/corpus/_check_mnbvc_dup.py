"""抽样验证 MNBVC 与现有 zh_web 语料的重复率。

为什么必须实测
--------------
用户担心「MNBVC 会不会和 web 重复」。MNBVC 有 19 个分类，其中 news/blog/forum/
crawler 本身就是中文网页，重复风险高；但我们只打算用 co_ann_report（年报）和
联合国平行语料，**结构上不该重复**。这个脚本给出数字，不靠推理。

方法
----
两边各抽 2000 篇，各算 20-gram 指纹集合；统计：
  · MNBVC 篇里有几篇的某个 20-gram 出现在 zh_web 抽样里（近似重复）
  · 反过来也统计
20-gram 足够长，偶然碰撞概率可忽略。

    python _check_mnbvc_dup.py            # 用已有下载
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import pathlib
import random
import re

import numpy as np

V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
V21 = pathlib.Path("/root/autodl-tmp/corpus-v21")
EOS = 1
N = 20
WS = re.compile(r"\s+")


def grams(text: str) -> set[str]:
    t = WS.sub("", text or "")
    return {t[i:i + N] for i in range(len(t) - N + 1)} if len(t) >= N else set()


def zh_web_sample(n_docs: int, rng: random.Random) -> list[str]:
    """从 zh_web 相关 profile 里抽文档。"""
    #: 这些 profile 是中文网页（从 002 的 profile 列表里挑的代表）
    names = ["zh_extra", "mnbvc_zh", "zh_news", "zh_forum", "ic2_news", "forum"]
    picked: list[pathlib.Path] = []
    for base in (V20, V21):
        if not base.is_dir():
            continue
        for d in base.iterdir():
            if not d.is_dir() or not any(d.glob("*.bin")):
                continue
            if any(k in d.name for k in names):
                picked.append(d)
    if not picked:
        #: 兜底：任意中文相关 profile
        for base in (V20, V21):
            if base.is_dir():
                picked += [d for d in base.iterdir()
                           if d.is_dir() and any(d.glob("*.bin"))][:6]
    out: list[str] = []
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    rng.shuffle(picked)
    for d in picked:
        bins = sorted(d.glob("*.bin"))
        if not bins:
            continue
        b = rng.choice(bins)
        data = np.memmap(b, dtype=np.uint16, mode="r")
        ends = np.flatnonzero(data[::97] == EOS) * 97      #: 稀疏找 EOS，省时间
        if ends.size < 8:
            del data
            continue
        for e in ends[: n_docs // max(len(picked), 1) + 1]:
            s = max(0, int(e) - 4000)
            toks = np.asarray(data[s:int(e)])
            if toks.size > 100:
                out.append(tk.decode(toks.tolist(), skip_special_tokens=True))
            if len(out) >= n_docs:
                del data
                return out
        del data
    return out


def mnbvc_annual_sample(n_docs: int) -> list[str]:
    """从 MNBVC co_ann_report 抽年报正文。"""
    src = pathlib.Path("/root/autodl-tmp/dl/mnbvc_ann")
    files = sorted(src.glob("*.gz"))
    if not files:
        print("  ⚠️ 没有 MNBVC 年报文件，跳过这一侧")
        return []
    out = []
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if len(out) >= n_docs:
                    return out
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                t = d.get("content") or d.get("text") or d.get("正文") or ""
                if isinstance(t, str) and len(t) > 300:
                    out.append(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    print(f"抽样 {a.n} 篇 / 侧 · 20-gram 判据")
    web = zh_web_sample(a.n, rng)
    print(f"  zh_web 抽出 {len(web)} 篇")
    ann = mnbvc_annual_sample(a.n)
    print(f"  MNBVC 年报抽出 {len(ann)} 篇")
    if not web or not ann:
        print("  样本不足，无法比对")
        return 1

    web_grams = collections.Counter()
    for t in web:
        web_grams.update(grams(t))
    ann_grams = collections.Counter()
    for t in ann:
        ann_grams.update(grams(t))

    shared = set(web_grams) & set(ann_grams)
    #: 篇级：某篇年报里有多少比例 20-gram 在 zh_web 样本里出现过
    dup_docs = 0
    ratios = []
    for t in ann:
        g = grams(t)
        if not g:
            continue
        r = len(g & web_grams.keys()) / len(g)
        ratios.append(r)
        if r >= 0.10:            #: 10% 以上的 20-gram 重合 → 判近似重复
            dup_docs += 1

    arr = np.asarray(ratios) if ratios else np.zeros(1)
    print()
    print(f"  共享 20-gram 种类：{len(shared):,}")
    print(f"  年报篇级重合率：p50 {np.percentile(arr,50)*100:.2f}% · "
          f"p90 {np.percentile(arr,90)*100:.2f}% · max {arr.max()*100:.2f}%")
    print(f"  判为近似重复（≥10% 重合）的篇数：{dup_docs}/{len(ann)} "
          f"= {dup_docs/max(len(ann),1)*100:.1f}%")
    print()
    if dup_docs / max(len(ann), 1) < 0.02:
        print("  ✅ 几乎无重复 —— 年报与中文网页是不同分布，可以放心加")
    else:
        print("  ⚠️ 有可观重复，加入前应先做跨 profile 去重")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
