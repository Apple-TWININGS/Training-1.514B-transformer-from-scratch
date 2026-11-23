# -*- coding: utf-8 -*-
"""建 8K 长上下文验收集（2026-11-22）

两套，都用**客观判据**（答案字符串必须出现）：

1. `docs/bench/needle8k.json` —— 12 题中文埋针：haystack 用仓库 docs 的中文正文拼到 ~7.5k token，
   在 10%/30%/50%/70%/90% 五个深度埋 1 个事实，问它。通过线：≥80%。
2. `docs/bench/contract6k.json` —— 30 题合同条款定位：haystack 用真实合同条款（已脱敏）拼到 ~5k token，
   每题的答案是一个日期/金额/名词，必须读到对应条款才答得出。

用法：
    python ops/bench/_build_needle8k.py            # 两套都建
    python ops/bench/_build_needle8k.py --seed 7
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOK = r"E:\checkpoints\tokenizer65k\tokenizer.json"
OUT_NEEDLE = ROOT / "docs" / "bench" / "needle8k.json"
OUT_CONTRACT = ROOT / "docs" / "bench" / "contract6k.json"

CJK = re.compile(r"[\u4e00-\u9fff]")
MD_NOISE = re.compile(r"^\s*(\||#|>|```|-{3,}|\*{3,}|!)", re.M)

#: 埋针事实：每条都配一个「只答这个」的问法，判据是子串命中
NEEDLES = [
    ("项目代号「银杏」的验收日期", "2026-12-07"),
    ("宁德二期焙烧炉的单炉日产量", "1,280 吨"),
    ("跨境结算专户的开户行行号", "3021-8820-1165"),
    ("新版风控指引的生效版本号", "v3.7.2"),
    ("桂山变电站增容工程的合同编号", "XM-2026-0914"),
    ("印尼镍矿锁价协议的保证金比例", "8.5%"),
]


def load_tok() -> Tokenizer:
    p = pathlib.Path(TOK)
    if not p.exists():
        raise SystemExit(f"缺 tokenizer：{TOK}")
    return Tokenizer.from_file(str(p))


def filler_pool(min_len: int = 200) -> list[str]:
    """从 docs 的中文 md 里取正文段（去掉表格/代码块/标题符号）。"""
    paras: list[str] = []
    for p in (ROOT / "docs").rglob("*.md"):
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            continue
        t = MD_NOISE.sub("", t)
        for blk in re.split(r"\n{2,}", t):
            blk = " ".join(blk.split())
            if len(CJK.findall(blk)) >= 60 and len(blk) >= min_len:
                paras.append(blk)
    return paras


def build_haystack(paras: list[str], tok: Tokenizer, rnd: random.Random,
                   target_tokens: int) -> tuple[str, list[int]]:
    """随机抽段拼到 target_tokens，**再按 token 截断**（单段可能很长，不截会到 3 万多）。"""
    rnd.shuffle(paras)
    parts, n = [], 0
    for para in paras:
        parts.append(para)
        n += len(tok.encode(para).ids)
        if n >= target_tokens:
            break
    text = "\n\n".join(parts)
    ids = tok.encode(text).ids[:target_tokens]
    return tok.decode(ids), [len(ids)]


def insert_at(text: str, needle: str, depth: float, rnd: random.Random) -> str:
    if depth <= 0.02:
        return needle + "\n\n" + text
    cut = int(len(text) * depth)
    #: 找最近的句末，别把句子劈开
    for off in range(0, min(400, len(text) - cut)):
        for i in (cut + off, cut - off):
            if 0 < i < len(text) and text[i] in "。！？\n":
                return text[:i + 1] + "\n\n" + needle + "\n\n" + text[i + 1:]
    return text[:cut] + "\n\n" + needle + "\n\n" + text[cut:]


def build_needles(tok: Tokenizer, rnd: random.Random, target_tokens: int = 7500) -> list[dict]:
    paras = filler_pool()
    print(f"中文正文段 {len(paras):,} 段")
    items = []
    nid = 0
    for fact_name, fact in NEEDLES:
        for depth in (0.1, 0.3, 0.5, 0.7, 0.9):
            base, _ = build_haystack(paras, tok, rnd, target_tokens)
            needle = f"【内部资料】{fact_name}是 {fact}。"
            ctx = insert_at(base, needle, depth, rnd)
            nid += 1
            items.append({
                "id": f"n8k-{nid:02d}",
                "q": f"{fact_name}是什么？只回答答案本身。",
                "a": fact,
                "depth": depth,
                "ctx_tokens": len(tok.encode(ctx).ids),
                "ctx": ctx,
            })
    return items


def build_contract(tok: Tokenizer, rnd: random.Random, n_items: int = 30,
                   target_tokens: int = 5000) -> list[dict]:
    """用真实合同条款做 haystack，问条款里的事实。事实从条款里用正则抓（日期/金额）。"""
    src = ROOT / "docs" / "sft" / "sft_contract_real_clean.jsonl"
    clauses = []
    for line in src.open(encoding="utf-8"):
        r = json.loads(line)
        ans = str(r.get("answer") or "")
        ans = re.sub(r"^条款原文（已脱敏）：\s*", "", ans).strip()
        if len(ans) >= 80:
            clauses.append(ans)
    print(f"合同条款 {len(clauses):,} 条")

    date_re = re.compile(r"(20\d{2}[-/年]\d{1,2}[-/月]\d{1,2}日?)")
    money_re = re.compile(r"(USD|INR|RMB|CNY|¥|Rs\.?)\s?([\d,]+(?:\.\d+)?)")
    items, tries = [], 0
    while len(items) < n_items and tries < n_items * 200:
        tries += 1
        rnd.shuffle(clauses)
        pool = [c for c in clauses if date_re.search(c) or money_re.search(c)]
        if not pool:
            break
        pick = rnd.choice(pool)
        m = date_re.search(pick) or money_re.search(pick)
        fact = m.group(0).strip()
        #: 用 16 条条款拼到 ~5k token，并把「含答案的那条」混在中段
        chosen = [c for c in clauses if c != pick][:15]
        chosen.insert(rnd.randrange(0, len(chosen) + 1), pick)
        doc = "\n\n".join(f"[条款 {i+1}] {c}" for i, c in enumerate(chosen))
        ids = tok.encode(doc).ids
        if len(ids) < 3000:
            continue
        items.append({
            "id": f"c6k-{len(items)+1:02d}",
            "q": f"下面这些合同条款里，出现过的「{fact}」所在条款讲的是什么？只用一句话概括，且必须在答案里保留 {fact} 这个值。",
            "a": fact,
            "ctx_tokens": len(ids),
            "ctx": doc,
        })
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--only", default="", choices=["", "needle", "contract"])
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    tok = load_tok()

    if a.only in ("", "needle"):
        items = build_needles(tok, rnd)
        OUT_NEEDLE.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        ts = [it["ctx_tokens"] for it in items]
        print(f"needle8k: {len(items)} 题 · ctx {min(ts):,}~{max(ts):,} token · "
              f"{OUT_NEEDLE.stat().st_size/1e6:.1f} MB → {OUT_NEEDLE}")
    if a.only in ("", "contract"):
        items = build_contract(tok, rnd)
        OUT_CONTRACT.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        ts = [it["ctx_tokens"] for it in items]
        print(f"contract6k: {len(items)} 题 · ctx {min(ts):,}~{max(ts):,} token · "
              f"{OUT_CONTRACT.stat().st_size/1e6:.1f} MB → {OUT_CONTRACT}")


if __name__ == "__main__":
    main()
