#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""抽出「生活/地域知识问答」独立成桶：北京小吃、清华、地理、城市。

为什么单独干这件事
------------------
上一版把这些混在几百 MB 的配方文件里（`n336_s2`/`s5`/`s17`/`lesson9_safe`…），
用户 2026-10-31 点名要它们，而**续写类**已经被剔出 SFT（见 `_split_sft_buckets.py`）。
所以这里专门按主题找**真问答**（题面是问题、答案不是接着写），单独成桶：

    docs/sft/buckets/sft_life_kb.jsonl

主题词
------
小吃类：烤鸭 毛肚 豆汁 卤煮 炸酱 糖葫芦 涮肉 爆肚 炒肝 豌豆黄 驴打滚 小吃
地点类：清华 紫荆 海淀 中关村 五道口 北京 上海 广州 深圳 成都 西安 杭州
知识类：地理 城市 气候 方言 地铁 老字号 胡同 长城 颐和园

判据
----
* 排除续写（题面含「继续/接着/往下写」）；
* 排除答案 < 8 字；
* 排除答案里又出现「问：」（模型重启对话）；
* 按题面去重。
"""
from __future__ import annotations

import json
import pathlib
import re

D = pathlib.Path("docs/sft")
OUT = D / "buckets" / "sft_life_kb.jsonl"
REPORT = D / "buckets" / "_life_kb.md"

SOURCES = ["lesson9_safe.json", "n336_s17.json", "n336_s2.json", "n336_s5.json",
           "n336_s14.json", "n336_s11.json", "s11_creative_eq.jsonl", "round9_gen.jsonl"]

KW = re.compile("|".join([
    # 北京小吃 / 吃的
    "烤鸭", "毛肚", "豆汁", "卤煮", "炸酱", "糖葫芦", "涮肉", "爆肚", "炒肝",
    "豌豆黄", "驴打滚", "小吃", "火锅", "串儿", "焦圈",
    # 地点 / 城市
    "清华", "紫荆", "海淀", "中关村", "五道口", "北京", "上海", "广州",
    "深圳", "成都", "西安", "杭州", "胡同", "长城", "颐和园", "地铁",
    # 地理知识
    "地理", "城市", "气候", "方言", "老字号",
]))
CONT = re.compile(r"继续这个故事|接着写|接下去|往下写|接着往下|保持同样的口吻|续写")


def load(p: pathlib.Path) -> list[dict]:
    if not p.is_file():
        return []
    if p.suffix == ".json":
        o = json.loads(p.read_text(encoding="utf-8"))
        return (o.get("sft") if isinstance(o, dict) else o) or []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    rows, per_src = [], {}
    for fn in SOURCES:
        p = D / fn
        got = 0
        for r in load(p):
            pr = (r.get("prompt") or "").strip()
            a = (r.get("answer") or "").strip()
            if not pr or not a or len(a) < 8:
                continue
            if CONT.search(pr) or "问：" in a:
                continue
            if not (KW.search(pr) or KW.search(a)):
                continue
            key = "".join(pr.split())
            if key in seen:
                continue
            seen.add(key)
            rows.append({"prompt": pr, "answer": a, "source": fn, "tag": "life_kb"})
            got += 1
        per_src[fn] = got

    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    L = sorted(len(r["answer"]) for r in rows)
    lines = ["# 生活/地域知识问答桶（北京小吃 · 清华 · 地理 · 城市）", "",
             f"共 **{len(rows)}** 条 → `{OUT.name}`", "",
             f"答案长度 min {L[0]} · 中位 {L[len(L)//2]} · max {L[-1]}", "",
             "| 来源文件 | 条数 |", "|---|---|"]
    for fn, n in sorted(per_src.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{fn}` | {n} |")
    lines += ["", "## 抽样（前 12 条）", ""]
    for r in rows[:12]:
        lines.append(f"**问**：{r['prompt'].replace(chr(10), ' ')[:70]}")
        lines.append(f"**答**：{r['answer'].replace(chr(10), ' ')[:90]}")
        lines.append("")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(rows)} 条 → {OUT}")
    for fn, n in sorted(per_src.items(), key=lambda kv: -kv[1]):
        print(f"  {fn:<24}{n:>5}")
    for r in rows[:6]:
        print(f"  Q: {r['prompt'].replace(chr(10), ' ')[:52]}")
        print(f"  A: {r['answer'].replace(chr(10), ' ')[:64]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
