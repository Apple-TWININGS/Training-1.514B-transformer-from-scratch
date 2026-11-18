# -*- coding: utf-8 -*-
"""构建 V6 SFT 数据（2026-11-18）

思路：以 v5_200k.jsonl 为基底做**配比重排**，再注入三类新样本（v5 缺的）：
  ① 通识问答（来自 web/demo-chat/gk.json 的 142 条准确条目）
  ② 「用资料回答」（来自个人资料库 kb_index 的段落：问题→引用段落作答，教它读上下文）
  ③ 不确定就说不确定（模板生成，治它硬编）

调整依据（v5 → v6）：
  · 知识桶 30k → 45k（v5 把知识压太狠，610 知识维 40→35）
  · 数学/长链 19.3% → 14%（v5 给多了，v3 卷没涨）
  · biz 43.9k → 38k（泛业务文本压一点）
  · 新增 通识 1.2k + 用资料 3k + 不确定 1k

输出：/root/autodl-tmp/sft/v6_240k.jsonl

用法（021）：
  python ops/sft/_build_sft_v6.py --src /root/autodl-tmp/sft/v5_200k.jsonl \
      --gk /root/repo/web/demo-chat/gk.json --kb /root/repo/ops/rag/kb_index.json.gz \
      --out /root/autodl-tmp/sft/v6_240k.jsonl
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import pathlib
import random
import re

#: 目标配额（None = 全留）
QUOTA = {
    "biz": 38000,
    "code_exec": 34000,
    "know": 45000,
    "math_phys_cs": 15000,
    "cot_zh": 8000,
    "cs408": 5000,
    "eq_safety": 13500,
    "arith": 4800,
    "math_chain": 9000,
    "logic_word": 5200,
    "logic_order": 4000,
    "entail": 160,
    "syllog": 11,
    "bool": 100,
    "chain": 30,
    "novel": 1200,
}

UNCERTAIN = [
    ("2027 年 OSS 的产能规划是多少？", "这个我没有权威口径，不能编。建议以公司正式披露或年度经营计划为准。"),
    ("OSS 去年的净利润是多少？", "财务数据我没有可靠来源，无法回答；请以公司披露的报表为准。"),
    ("象屿集团最新一届董事名单？", "人事信息我掌握不全，建议查公司公告或官网。"),
    ("明天的生产计划是什么？", "生产计划属于内部实时信息，我这里没有，建议问调度或看 OA。"),
    ("这个合同能签吗？", "能否签署要结合具体条款与审批权限判断，我不掌握全部背景，不能给结论；可以帮你列风险点。"),
    ("印尼今年会调整镍矿出口政策吗？", "政策走向我无法预测，只能告诉你现行规定；最新变化请关注官方发布。"),
]


def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    pass
    return rows


def gk_samples(path: str) -> list[dict]:
    entries = json.loads(pathlib.Path(path).read_text(encoding="utf-8")).get("entries", [])
    out = []
    for e in entries:
        ans = e.get("a") or ""
        if len(ans) < 10:
            continue
        names = [e.get("title")] + list(e.get("aliases") or [])
        names = [n for n in names if n]
        if not names:
            continue
        for n in names[:2]:
            q = random.choice([f"什么是{n}？", f"{n}是什么？", f"介绍一下{n}"])
            out.append({"tag": "gk", "prompt": f"问：{q}\n答：", "answer": ans})
    return out


def uncertainty_samples() -> list[dict]:
    out = []
    for q, a in UNCERTAIN:
        for _ in range(3):
            out.append({"tag": "uncertain", "prompt": f"问：{q}\n答：", "answer": a})
    return out


def kb_grounded(path: str, n: int, rnd: random.Random) -> list[dict]:
    """从个人资料库取段落，造「资料 + 问题 → 引用作答」样本。"""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    chunks = [c for c in data.get("chunks", []) if 80 <= len(c["text"]) <= 600]
    rnd.shuffle(chunks)
    out = []
    for c in chunks[:n]:
        body = re.sub(r"\s+", " ", c["text"]).strip()[:400]
        title = c.get("doc") or "资料"
        #: 从段落里挑一个像名词的短语当问题主题（取最长的一段中文）
        cands = re.findall(r"[\u4e00-\u9fff]{4,12}", body)
        if not cands:
            continue
        topic = max(cands, key=len)
        q = f"根据资料，{topic}是怎么回事？"
        ans = f"根据《{title}》的记载：{body}"
        out.append({"tag": "doc_qa", "prompt": f"资料：《{title}》{body}\n问：{q}\n答：", "answer": ans})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--gk", required=True)
    ap.add_argument("--kb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-doc", type=int, default=3000)
    ap.add_argument("--long-upsample", type=float, default=2.0,
                    help="长答案桶放大倍数（按答案字符数判定；1.0=不放大）")
    ap.add_argument("--long-threshold", type=int, default=200,
                    help="答案超过多少字符算长答案")
    ap.add_argument("--seed", type=int, default=20261119)
    a = ap.parse_args()

    rnd = random.Random(a.seed)
    rows = load_rows(a.src)
    by_tag = collections.defaultdict(list)
    for r in rows:
        by_tag[r.get("tag") or "?"].append(r)
    print("源数据 tag 分布:", {k: len(v) for k, v in sorted(by_tag.items(), key=lambda x: -len(x[1]))})

    picked = []
    for tag, lst in by_tag.items():
        quota = QUOTA.get(tag)
        if quota is None:
            picked += lst
        elif len(lst) <= quota:
            #: 不够就重复补足（配比需要，重复 2 遍以内可接受）
            reps = max(1, round(quota / len(lst)))
            for _ in range(min(reps, 2)):
                picked += lst
        else:
            picked += rnd.sample(lst, quota)

    extra = gk_samples(a.gk) + uncertainty_samples() + kb_grounded(a.kb, a.n_doc, rnd)
    picked += extra

    #: 长答案桶上采样（S16 那套配方里长回复来自创作/长文桶 + 高 rep_penalty；
    #: 这里直接把「答案够长」的样本复制 n 倍，教模型答长的分布）
    if a.long_upsample and a.long_upsample > 1.0:
        long_rows = [r for r in picked if len(r.get("answer") or "") >= a.long_threshold]
        add_n = int(len(long_rows) * (a.long_upsample - 1.0))
        picked += rnd.sample(long_rows, min(add_n, len(long_rows) * 2)) if long_rows else []
        print(f"长答案（>={a.long_threshold} 字）：{len(long_rows)} 条 → 追加 {add_n} 条（{a.long_upsample}×）")
    rnd.shuffle(picked)

    with open(a.out, "w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps({"tag": r.get("tag"), "prompt": r["prompt"], "answer": r["answer"]},
                               ensure_ascii=False) + "\n")
    dist = collections.Counter(r.get("tag") for r in picked)
    print(f"\n写出 {len(picked):,} 行 → {a.out}")
    tot = sum(dist.values())
    for k, v in dist.most_common(12):
        print(f"  {k:12s} {v:7,d}  {100*v/tot:5.1f}%")


if __name__ == "__main__":
    main()
