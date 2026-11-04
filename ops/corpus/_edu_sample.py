# -*- coding: utf-8 -*-
"""从 corpus-current 的分层随机抽样并**解码成文本**。

## 为什么要解码

语料 token 来自**我们自己的 65536 词表**（`tokenizer65k`），Qwen 用的是
151,936 词表。两者的 token id 完全对不上，**绝不能把 id 直接喂 Qwen**。
所以这里先 `decode` 成 utf-8 文本，再交给 Qwen 的 chat template。

## 抽样方式

**随机 seek 到 token 偏移 → 向前找 EOS 边界 → 读下一整篇**。
不按文件顺序取前 N 篇：每个 profile 的 bin 都是按来源拼接的，
取开头会系统性偏向某一个上游来源（这是 v13 审计里 `paper_tex` 假阳性的同款错误）。

`doc_id` = `f"{profile}:{doc_start_token_offset}"`，**在 token 空间里唯一且稳定**，
所以打分结果可以按 doc_id 断点续跑，语料重排也不影响对应关系。

用法：
    python _edu_sample.py --per-profile 60 --max-tokens 128 --out sample.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CORPUS = pathlib.Path("/root/autodl-tmp/corpus-current")
TOK = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")
EOS = 1
DEFAULT_PROFILES = ["zh_extra", "novel", "code_plus", "md_news",
                    "math_plus", "arxiv_ml", "md_wiki"]


def doc_at(mm: np.memmap, pos: int, max_tokens: int, min_tokens: int) -> tuple[int, np.ndarray] | None:
    """从随机 pos 找到**下一篇文档的开头**，返回 (start_offset, token_ids[:max_tokens])。

    ## 为什么取「开头 max_tokens」而不是「必须整篇短于 max_tokens」

    第一版要求文档在 `max_tokens` 以内**结束**，结果 md_news / arxiv_ml 几乎抽不到
    （它们平均 749–2894 token/篇），而 zh_extra 抽到的全是 76 token 的短讯 ——
    **抽样被长度系统性污染**。现在改成：从随机 token 位置找到下一篇的起点，
    然后取它的前 `max_tokens` 个 token（遇到 EOS 就停）。

    这和训练侧/生产侧的用法一致（FineWeb-Edu 也是取文档前若干 token 打分），
    代价是**超长文档只看到开头**，对 `md_news`/`code_plus` 这类要以报告里的
    「只看 head」保留意见为准。

    随机位置在 token 空间里均匀 ⇒ 抽到的文档按**长度加权**。
    这正是「留 top X% 能省多少 token」需要的权重；若要文档等权，见 `--doc-uniform`。
    """
    n = mm.shape[0]
    hi = min(n, pos + 65536)
    hits = np.flatnonzero(mm[pos:hi] == EOS)
    if hits.size == 0:
        return None
    start = pos + int(hits[0]) + 1
    if start >= n:
        return None
    hi2 = min(n, start + max_tokens + 1)
    body = mm[start:hi2]
    ends = np.flatnonzero(body == EOS)
    end = int(ends[0]) if ends.size else int(body.size)   # 超长文档 ⇒ 截断到 max_tokens
    if end < min_tokens:
        return None
    return start, np.asarray(body[:end], dtype=np.int64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--tok", default=str(TOK))
    ap.add_argument("--profiles", default=",".join(DEFAULT_PROFILES))
    ap.add_argument("--per-profile", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--min-tokens", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261025)
    ap.add_argument("--out", default="sample.jsonl")
    ap.add_argument("--tries", type=int, default=40, help="每篇最多尝试几次随机落点")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tok)
    root = pathlib.Path(a.corpus)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rng = random.Random(a.seed)
    out = pathlib.Path(a.out)

    total = 0
    stats = []
    with out.open("w", encoding="utf-8") as f:
        for prof in a.profiles.split(","):
            prof = prof.strip()
            if not prof:
                continue
            d = root / prof
            bins = sorted(p for p in d.glob("*.bin")) if d.is_dir() else []
            bins = [p for p in bins if p.stat().st_size > 0]
            if not bins:
                print(f"[sample] {prof}: 没有 bin，跳过", flush=True)
                continue
            bp = bins[0]
            cnt = bp.stat().st_size // 2
            mm = np.memmap(bp, dtype=np.uint16, mode="r")
            got, seen = 0, set()
            tries = 0
            toks_sum = 0
            while got < a.per_profile and tries < a.per_profile * a.tries:
                tries += 1
                pos = rng.randrange(0, cnt)
                r = doc_at(mm, pos, a.max_tokens, a.min_tokens)
                if r is None:
                    continue
                start, ids = r
                if start in seen:
                    continue
                seen.add(start)
                text = tk.decode(ids.tolist(), skip_special_tokens=True).strip()
                if len(text) < 40:              # 解出来几乎没有内容 ⇒ 丢弃
                    continue
                rec = {
                    "doc_id": f"{prof}:{start}",
                    "profile": prof,
                    "n_tok": int(ids.size),
                    "n_chars": len(text),
                    "text": text,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                got += 1
                toks_sum += int(ids.size)
            del mm
            total += got
            stats.append(dict(profile=prof, docs=got, tries=tries,
                              avg_tok=round(toks_sum / max(1, got), 1)))
            print(f"[sample] {prof:<12} {got:>3} 篇  尝试 {tries:>4} 次  "
                  f"均长 {toks_sum / max(1, got):.0f} tok", flush=True)

    print(f"\n[sample] 共 {total} 篇 → {out}", flush=True)
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    (out.with_suffix(".stats.json")).write_text(
        json.dumps({"total": total, "per_profile": a.per_profile,
                    "max_tokens": a.max_tokens, "rows": stats},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
