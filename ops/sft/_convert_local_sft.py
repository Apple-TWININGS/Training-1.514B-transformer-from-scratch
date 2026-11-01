#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「小模型语料」里的现成素材转成 SFT 桶。

四块素材（都是本机已有的，之前没进过 SFT）
--------------------------------------
1. `sft-city-bj.json`   1,837 条 北京各区/地名事实问答
2. `sft-wikidata.json`  43,403 条 wikidata 事实问答（历史/地理/人物）
3. `陈深的家.html`      25 间房间 + 世界地图节点 + 结局文本（人设世界观）
4. `01/02/03_*.txt`     毛肚火锅/红烧肉烤鸭/200 种菜谱

产物（docs/sft/buckets/）
------------------------
    sft_kb_facts.jsonl     事实问答（城市 + wikidata）
    sft_persona_home.jsonl 陈深的世界：房间/地点/结局
    sft_recipe.jsonl       菜谱与吃食知识
"""
from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料")
OUT = pathlib.Path("docs/sft/buckets")


def load(p: pathlib.Path) -> list[dict]:
    o = json.loads(p.read_text(encoding="utf-8"))
    return (o.get("sft") if isinstance(o, dict) else o) or []


def brace_block(text: str, start: int) -> str:
    """从 `{` 开始做一次括号配对，返回整块（字符串里的大括号不处理，够用）。"""
    depth, i = 0, start
    while i < len(text):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
        i += 1
    return text[start:]


def kv_pairs(block: str) -> list[tuple[str, str]]:
    """抠 name/desc 对（ROOMS 里每间房、每个物品都是这个形状）。"""
    out = []
    for m in re.finditer(r"name\s*:\s*'([^']{1,40})'\s*,\s*(?:ico\s*:\s*'[^']*'\s*,\s*)?desc\s*:\s*'([^']{1,300})'",
                         block):
        out.append((m.group(1), m.group(2)))
    return out


def build_facts() -> int:
    rows = []
    for fn in ("sft-city-bj.json", "sft-wikidata.json"):
        p = ROOT / fn
        if not p.is_file():
            continue
        for r in load(p):
            q, a = str(r.get("prompt") or "").strip(), str(r.get("answer") or "").strip()
            if not q or not a:
                continue
            rows.append({"prompt": q, "answer": a, "tag": "kb_facts", "source": fn})
    with open(OUT / "sft_kb_facts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def build_home() -> int:
    p = ROOT / "陈深的家.html"
    if not p.is_file():
        return 0
    h = p.read_text(encoding="utf-8", errors="replace")
    rows = []
    i = h.find("const ROOMS")
    if i > 0:
        blk = brace_block(h, h.find("{", i))
        pairs = kv_pairs(blk)
        for name, desc in pairs:
            rows.append({"prompt": f"问：陈深家的「{name}」是什么样？\n答：",
                         "answer": desc, "tag": "persona_home", "source": "陈深的家.html"})
        if pairs:
            rows.append({"prompt": "问：陈深家有哪些房间？\n答：",
                         "answer": "、".join(n for n, _ in pairs[:30]) + "，每一间都有自己的故事。",
                         "tag": "persona_home", "source": "陈深的家.html"})
    # 世界地图节点（伦敦/波士顿/清华/上海/威海…）
    m = re.search(r"MAP_WORLD_NODES\s*=\s*\{([^}]*)\}", h)
    if m:
        keys = re.findall(r"(\w+)\s*:\s*\{", m.group(1))
        cn = {"london": "伦敦", "zhongguancun": "中关村", "boston": "波士顿",
              "tsinghua": "清华", "shanghai": "上海", "hotpot": "海底捞",
              "hjy": "花家怡园", "pp": "泡泡玛特", "store": "便利店", "weihai": "威海"}
        names = [cn.get(k, k) for k in keys]
        if names:
            rows.append({"prompt": "问：从陈深家能去哪些地方？\n答：",
                         "answer": "、".join(names) + "。家里有一扇门，推开通向这些小世界。",
                         "tag": "persona_home", "source": "陈深的家.html"})
    # 结局
    for m in re.finditer(r"\{\s*i\s*:\s*'([^']*)'\s*,\s*t\s*:\s*'([^']*)'\s*,\s*d\s*:\s*'([^']{20,900})'\s*\}",
                         h):
        rows.append({"prompt": f"问：{m.group(2)} 是什么样的？\n答：",
                     "answer": m.group(3), "tag": "persona_home", "source": "陈深的家.html"})
    with open(OUT / "sft_persona_home.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def build_recipes() -> int:
    rows = []
    # 200 种菜谱：`001 红烧肉｜五花肉切块…`
    p = ROOT / "03_200种中西式菜肴烹饪方法.txt"
    if p.is_file():
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*\d{1,3}\s*([^｜|]{2,20})[｜|](.{15,400})$", ln)
            if m:
                rows.append({"prompt": f"问：{m.group(1).strip()}怎么做？\n答：",
                             "answer": m.group(2).strip(), "tag": "recipe", "source": p.name})
    # 毛肚/红烧肉/老北京小吃：按「问：X 答：」切，其余行当作补充事实
    for fn in ("01_毛肚_海底捞_烧烤.txt", "02_红烧肉_烤鸭_老北京小吃.txt"):
        q = ROOT / fn
        if not q.is_file():
            continue
        text = q.read_text(encoding="utf-8", errors="replace")
        parts = re.split(r"问：\s*([^\n]{2,40}?)\s*答：", text)
        for k in range(1, len(parts) - 1, 2):
            question, body = parts[k].strip(), parts[k + 1].strip()
            body = re.sub(r"\s*\n\s*", "", body)
            if len(body) < 20:
                continue
            rows.append({"prompt": f"问：{question}\n答：", "answer": body[:800],
                         "tag": "recipe", "source": fn})
    with open(OUT / "sft_recipe.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    n1 = build_facts()
    n2 = build_home()
    n3 = build_recipes()
    print(f"sft_kb_facts       {n1:>6,} 条")
    print(f"sft_persona_home   {n2:>6,} 条")
    print(f"sft_recipe         {n3:>6,} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
