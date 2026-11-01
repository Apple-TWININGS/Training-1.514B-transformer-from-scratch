"""诊断 add_1027 的重复结构：是「篇内自我复读」还是「跨篇重复内容」。

为什么先诊断
------------
跨 profile 精确去重结果是 0 篇——说明没有"整篇相同"。但 add_1027 的 8-gram 唯一率只有 0.729，
所以重复必然在**篇内**（同一篇里反复出现同样的句子/模板），或**篇间共享大量句子**。
这两种要不同的治法：

    篇内自我复读  → 句子级去重（保留首次出现，后续删掉）
    篇间共享句子  → 句子级去重同样能治，但要跨篇统计频次

诊断结果（后续跑出来的，推翻了上面的假设）
----------------------------------------
0.729 主要是 **LaTeX 环境标记**的重复，不是内容：抽样 259 篇 / 45,042 句，
最常见的"共享句"是 `\\end{equation}`（476×）、`\\begin{equation}`（297×）、
`\\begin{eqnarray}`（154×）、`\\begin{figure}`（113×）；篇内重复只占 2.4%，跨篇共享句 2.7%。
⇒ add_1027 **不做第六轮去重、不删**，与代码 profile 的 17.9% 同源（标记语法）。
理由写在 docs/corpus-v20-审计结论.md。

采样：随机取 300 篇，逐篇解码 → 按「。！？；\\n」切句 → 统计。
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import time
from collections import Counter

import numpy as np

T = pathlib.Path("/root/autodl-tmp/corpus-v20/add_1027")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
OUT = pathlib.Path("/root/probe_add1027.json")
N_DOCS = 300
SEED = 20261028
SENT = re.compile(r"[。！？；\n]+")


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    rng = random.Random(SEED)
    bins = sorted(T.glob("*.bin"))
    say(f"{len(bins)} 个分片 · 抽 {N_DOCS} 篇")

    docs = []
    want = N_DOCS
    for b in bins:
        if len(docs) >= N_DOCS:
            break
        mm = np.memmap(b, dtype=np.uint16, mode="r")
        n = len(mm)
        #: 随机起点，往后取若干篇（按 EOS 切）
        start = rng.randrange(0, max(1, n // 2))
        seg = mm[start:min(n, start + (8 << 20))].astype(np.int64)
        eos = np.flatnonzero(seg == 1)
        prev = 0
        for e in eos[:40]:
            if len(docs) >= want:
                break
            d = seg[prev:e + 1]
            prev = e + 1
            if len(d) >= 40:
                docs.append(d)
        del mm
    say(f"取到 {len(docs)} 篇")

    intra_dup_chars = 0
    intra_total = 0
    sent_counter = Counter()
    doc_sent_sets = []
    for i, d in enumerate(docs):
        text = tk.decode(d.tolist())
        sents = [s.strip() for s in SENT.split(text) if len(s.strip()) >= 8]
        if not sents:
            continue
        seen, dupc = set(), 0
        for s in sents:
            if s in seen:
                dupc += len(s)
            else:
                seen.add(s)
            sent_counter[s] += 1
        intra_dup_chars += dupc
        intra_total += sum(len(s) for s in sents)
        doc_sent_sets.append(seen)
        if (i + 1) % 50 == 0:
            say(f"  {i+1}/{len(docs)}")

    cross_sents = {s for s, c in sent_counter.items() if c >= 2}
    cross_chars = sum(len(s) * (sent_counter[s] - 1) for s in cross_sents)
    total_sent_chars = sum(len(s) * c for s, c in sent_counter.items())

    rep = {
        "docs": len(docs),
        "intra_dup_pct": round(intra_dup_chars / max(intra_total, 1) * 100, 2),
        "cross_shared_sentences": len(cross_sents),
        "cross_dup_pct": round(cross_chars / max(total_sent_chars, 1) * 100, 2),
        "uniq_sentences": len(sent_counter),
        "total_sentences": sum(sent_counter.values()),
        "top_shared": [[s[:60], c] for s, c in sent_counter.most_common(12) if c >= 3],
    }
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"篇内重复 {rep['intra_dup_pct']:.1f}% · 跨篇共享句 {len(cross_sents):,} 句 "
        f"→ 占 {rep['cross_dup_pct']:.1f}%")
    say(f"句子 {rep['uniq_sentences']:,} 唯一 / {rep['total_sentences']:,} 总数")
    say("最常见的共享句：")
    for s, c in rep["top_shared"][:8]:
        say(f"   {c:4d}×  {s}")
    say(f"写出 {OUT}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
