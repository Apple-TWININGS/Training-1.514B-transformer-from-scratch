# -*- coding: utf-8 -*-
"""从国标目录生成「标准号 → 要点」问答（2026-11-13）

输入：/root/autodl-tmp/gb_catalog/gb_catalog.jsonl（~8 万条，字段 code/title/nature/state/issue/act）
输出：/root/autodl-tmp/sft/api_gen/gb_catalog.jsonl（tag=gb_catalog）

设计：
  · **只教"现行/即将实施"为主**（约 5 万），废止的抽 3,000 条做"已废止"识别
  · 答案 40–120 字，必须精确（这是记忆型能力，不是发挥型）
  · 三种问法：① 这是什么标准 ② 还有效吗 ③ 什么时候实施
  · 同一标准最多出 3 条（三种问法各一条），避免刷量
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import random
import re

SRC = "/root/autodl-tmp/gb_catalog/gb_catalog.jsonl"
OUT = "/root/autodl-tmp/sft/api_gen/gb_catalog.jsonl"
PICK_CURRENT = 20_000
PICK_OLD = 3_000


def fmt(r: dict) -> tuple[str, str, str, str]:
    """返回 (what, valid, when, full) 四种问法的答案。"""
    code, title = r["code"], r["title"]
    nature, state = r.get("nature", ""), r.get("state", "")
    issue, act = r.get("issue", ""), r.get("act", "")
    what = f"《{title}》" + (f"，{nature}国家标准" if nature else "")
    valid = {"现行": "现行有效", "废止": "已废止", "即将实施": "已发布、尚未实施"}.get(state, state or "状态不详")
    when = "；".join(x for x in [
        f"{issue} 发布" if issue else "",
        f"{act} 实施" if act else "",
    ] if x)
    full = "，".join(x for x in [what, valid, when] if x) + "。"
    return what, valid, when, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    rnd = random.Random(20261113)

    rows, seen = [], set()
    for line in io.open(SRC, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not r.get("code") or not r.get("title"):
            continue
        if r["code"] in seen:
            continue
        seen.add(r["code"])
        rows.append(r)
    print(f"目录 {len(rows):,} 条（去重后）")
    st = collections.Counter(r.get("state", "?") for r in rows)
    print(f"状态分布：{dict(st.most_common(6))}")

    cur = [r for r in rows if r.get("state") in ("现行", "即将实施")]
    old = [r for r in rows if r.get("state") == "废止"]
    rnd.shuffle(cur)
    rnd.shuffle(old)
    cur, old = cur[:PICK_CURRENT], old[:PICK_OLD]
    print(f"取现行 {len(cur):,} · 废止 {len(old):,}")

    out = []
    CAP = {"what": 20_000, "valid": 3_000, "when": 7_000}
    got = collections.Counter()
    for r in cur + old:
        what, valid, when, full = fmt(r)
        code = r["code"]
        #: ① 这是什么标准
        if got["what"] < CAP["what"]:
            got["what"] += 1
            out.append({"prompt": f"{code} 是什么标准？", "answer": full, "tag": "gb_catalog"})
        #: ② 还有效吗（只有废止/即将实施值得单独问）
        if r.get("state") == "废止" and got["valid"] < CAP["valid"]:
            got["valid"] += 1
            out.append({"prompt": f"{code} 现在还有效吗？",
                        "answer": f"已废止。该标准为{what}，{when}。" if when else f"已废止：{what}。",
                        "tag": "gb_catalog"})
        #: ③ 什么时候实施
        if r.get("act") and got["when"] < CAP["when"]:
            got["when"] += 1
            out.append({"prompt": f"{code} 什么时候开始实施？",
                        "answer": f"{r['act']} 实施（{what}，{valid}；{r['issue']} 发布）。"
                        if r.get("issue") else f"{r['act']} 实施（{what}）。",
                        "tag": "gb_catalog"})
    #: 去重
    ded, seen2 = [], set()
    for r in out:
        k = (r["prompt"], r["answer"])
        if k in seen2:
            continue
        seen2.add(k)
        ded.append(r)
    print(f"生成 {len(ded):,} 条问答")
    for r in ded[:4]:
        print("  样例:", r["prompt"], "→", r["answer"][:70])
    if a.apply:
        with io.open(OUT, "a", encoding="utf-8") as f:
            for r in ded:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"已追加到 {OUT}")
    else:
        print("（dry-run）")


if __name__ == "__main__":
    main()
