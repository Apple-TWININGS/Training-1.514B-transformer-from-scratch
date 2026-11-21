# -*- coding: utf-8 -*-
"""给 1.5B 做「口语补课」小数据（2026-11-22）

背景：500M 的 S9–S17 每一轮只有 **1.5k–6.6k 条**小数据（答案中位 48–94 字），
训 500–1,200 步、lr 3–8e-6，结果**会说话**；1.5B 一次吃 32 万条答卷式数据
（答案中位 222 字），结果成了做题机器。

这个脚本把散落在 `docs/sft/n336_s*.json`、`lesson9_safe.json` 里的「人话」挑出来，
滤掉代码/工具/长答卷，做成 6–9k 条、短答为主的补课集，供 v8.3 之后再跑一轮小 SFT。

用法：
    python ops/sft/_build_chat_patch.py                # 写 docs/sft/chat_patch.jsonl
    python ops/sft/_build_chat_patch.py --dry-run      # 只出账
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / "docs" / "sft"
OUT = D / "chat_patch.jsonl"

SOURCES = [f"n336_s{i}.json" for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)]
SOURCES += ["lesson9_safe.json"]

#: 一看就是「答卷/代码/工具」的题面或答案 → 不进补课集
BAD_PROMPT = (
    "用 Python 实现", "用 Go 实现", "实现下面这个函数", "只给代码", "可用工具",
    "只输出一行 JSON", "写一个函数", "补全代码", "以下代码", "报错信息", "SQL",
)
BAD_ANSWER_HEAD = ("{", "def ", "func ", "class ", "import ", "from ", "#include", "SELECT", "```")


def load(p: pathlib.Path) -> list[dict]:
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, list):
        return d
    for k in ("sft", "items", "data", "rows"):
        if isinstance(d.get(k), list):
            return d[k]
    return []


def keep(r: dict) -> str | None:
    """返回 None = 剔除；否则返回分类标签。"""
    q = str(r.get("prompt") or "").strip()
    a = str(r.get("answer") or "").strip()
    if len(q) < 4 or len(a) < 6:
        return None
    if any(b in q for b in BAD_PROMPT):
        return None
    if a.startswith(BAD_ANSWER_HEAD):
        return None
    if len(a) > 400:            #: 长答卷不要
        return None
    kind = str(r.get("kind") or "")
    if kind == "identity":
        return "identity"
    if kind == "continuation":
        return "continuation"
    #: 情绪/安慰/建议类
    if any(k in q for k in ("难过", "难受", "委屈", "失恋", "焦虑", "害怕", "烦",
                            "睡不着", "累", "辞职", "吵架", "孤独", "emo", "压力")):
        return "emotion"
    #: 口语闲聊
    if any(k in q for k in ("你好", "在吗", "聊聊", "说说", "讲个", "随便",
                            "周末", "吃什么", "推荐", "你会", "你觉得")):
        return "chat"
    if any(k in q for k in ("是谁", "介绍", "什么关系", "住哪", "谁的")):
        return "persona_qa"
    return "short_qa"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--target", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    rnd = random.Random(a.seed)
    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    seen: set[str] = set()
    stat = collections.Counter()

    for name in SOURCES:
        p = D / name
        if not p.exists():
            print(f"缺 {name}")
            continue
        rows = load(p)
        stat["源文件"] += 1
        stat["原始条数"] += len(rows)
        for r in rows:
            k = keep(r)
            if not k:
                stat["剔除"] += 1
                continue
            key = "".join(str(r.get("prompt") or "").split())
            if key in seen:
                stat["题面重复"] += 1
                continue
            seen.add(key)
            rows_out = dict(r)
            rows_out["tag"] = f"chat_patch_{k}"
            buckets[k].append(rows_out)

    total = sum(len(v) for v in buckets.values())
    print(f"可用 {total:,} 条（剔除 {stat['剔除']:,}，重复 {stat['题面重复']:,}），分类：")
    for k, v in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        L = [len(str(r["answer"])) for r in v]
        print(f"  {k:<14}{len(v):>6,}  中位 {int(statistics.median(L)):>3} 字")

    #: 目标 8k：保持「人话」为主（emotion/chat/identity/continuation 优先），
    #: 短问答只补 1/4，避免又把答卷腔带回来
    QUOTA = {"identity": 0.10, "continuation": 0.10, "emotion": 0.22,
             "chat": 0.20, "persona_qa": 0.10, "short_qa": 0.28}
    picked: list[dict] = []
    for k, share in QUOTA.items():
        pool = buckets.get(k, [])
        need = int(a.target * share)
        if not pool:
            continue
        picked += pool if need >= len(pool) else rnd.sample(pool, need)
        print(f"  → {k:<14}取 {min(need, len(pool)):>5,} / {len(pool):,}")
    #: 配额没凑满就从剩下的补
    rest = [r for v in buckets.values() for r in v if r not in picked]
    if len(picked) < a.target and rest:
        extra = rnd.sample(rest, min(a.target - len(picked), len(rest)))
        picked += extra
    rnd.shuffle(picked)

    L = [len(str(r["answer"])) for r in picked]
    print(f"\n最终 {len(picked):,} 条 · 答案中位 {int(statistics.median(L))} 字 · "
          f"≤40 字 {sum(1 for x in L if x <= 40)/max(1,len(L)):.0%}")

    if a.dry_run:
        print("--dry-run：不写文件")
        return
    a.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in picked), encoding="utf-8")
    print(f"写出 → {a.out}（{a.out.stat().st_size/1e6:.2f} MB）")
    print("\n样例：")
    for r in picked[:4]:
        print(" Q:", str(r["prompt"])[:80].replace("\n", " / "))
        print(" A:", str(r["answer"])[:120].replace("\n", " / "))


if __name__ == "__main__":
    main()
