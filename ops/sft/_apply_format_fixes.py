#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按第 2 遍筛查的清单改**数据侧**（用户 2026-10-31 已批准）：

    #1 `sft_kb_facts`      prompt → `问：<q>\n答：`                    45,219 行
    #2 `sft_code`          prompt → `问：<题面>\n答：`；答案只留代码
    #3 `sft_tool`          重造成 bench 四件套真工具调用（含 30% 负样本）
    #4 客观题答案清人名     陈深/月神/老姚/梁总/夜神月
    #5 分点答案改「一点一行」

判据侧的两个 bug（`//` 被当注释、原地复读误杀代码）**不在本脚本范围**，
要改会动到历史分数口径，留给 Lead 决策。

产物
----
    docs/sft/buckets_final3/<同名>.jsonl
    docs/sft/buckets_final3/_format_fix.md
"""
from __future__ import annotations

import json
import pathlib
import random
import re

SRC = pathlib.Path("docs/sft/buckets_final2")
OUT = pathlib.Path("docs/sft/buckets_final3")
REPORT = OUT / "_format_fix.md"

QA = re.compile(r"^\s*问[：:].*$")
FENCE = "`" * 3
NAMES = re.compile(r"(陈深|月神|老姚|梁总|夜神月|小陈)")
POINTS = re.compile(r"\s*(?:[1-9][.、)]|[①②③④⑤])\s*")

#: bench 的 agent 四件套（`docs/bench/bench200.json` 的 14 题就在用这四个）
TOOLS = {
    "get_weather": ("city",),
    "send_email": ("to", "subject"),
    "convert_currency": ("amount", "from", "to"),
    "search_web": ("query",),
}


def wrap(prompt: str) -> str:
    """统一成 `问：…\\n答：`（已合规的不重复加）。"""
    p = prompt.strip()
    if p.startswith("问：") and p.endswith("答："):
        return p
    p = re.sub(r"^问[：:]\s*", "", p)
    p = re.sub(r"\s*答[：:]\s*$", "", p)
    return "问：" + p + "\n答："


def pure_code(ans: str) -> str:
    a = ans.replace(FENCE + "python", "").replace(FENCE, "")
    lines = [ln for ln in a.splitlines() if not re.match(r"^\s*[A-Za-z][^=(){}]*$", ln)]
    return "\n".join(lines).strip()


def per_line_points(ans: str) -> str:
    """把「1. 甲 2. 乙 3. 丙」拆成一点一行。"""
    if "\n" in ans:
        return ans
    parts = [p.strip() for p in POINTS.split(ans) if p.strip()]
    if len(parts) >= 2:
        return "\n".join(f"{i}. {p}" for i, p in enumerate(parts, 1))
    return ans


def build_tool(n: int = 900, seed: int = 7) -> list[dict]:
    """按 bench 口径造真工具调用：一行 JSON，含 tool/args；30% 是「不该调用」的负样本。"""
    rng = random.Random(seed)
    cities = ["北京", "上海", "广州", "深圳", "杭州", "成都", "西安", "武汉", "南京", "重庆"]
    people = ["张伟", "老王", "李娜", "陈晨", "刘洋", "赵敏", "周涛", "孙悦"]
    subjects = ["周会", "周五的评审", "季度总结", "项目进度", "请假申请", "技术分享"]
    amounts = ["300", "1000", "50", "2500", "800", "120"]
    pairs = [("USD", "JPY"), ("人民币", "美元"), ("欧元", "人民币"), ("USD", "CNY"), ("日元", "美元")]
    topics = ["芯片出口", "大模型论文", "新能源车", "量子计算", "货币政策", "开源许可证"]
    rows = []
    for i in range(n):
        kind = i % 10
        if kind < 3:      # 30% 负样本：寒暄/算术/闲聊，不该调工具
            q, a = rng.choice([
                ("你好，今天过得怎么样？", "挺好的，谢谢关心。你今天忙吗？"),
                ("帮我算一下 17 加 25 等于多少。", "42。"),
                ("我有点紧张，明天要面试。", "面试前深呼吸三次，把自我介绍念一遍。祝你顺利。"),
            ])
            rows.append({"prompt": wrap(q), "answer": a, "tag": "tool_neg",
                         "source": "tool_zh"})
            continue
        t = rng.choice(list(TOOLS))
        if t == "get_weather":
            c = rng.choice(cities)
            q = f"查一下{c}现在的天气。"
            args = {"city": c}
        elif t == "send_email":
            to, sub = rng.choice(people), rng.choice(subjects)
            q = f"给{to}发一封邮件，主题是{sub}。"
            args = {"to": to, "subject": sub}
        elif t == "convert_currency":
            a0, (f, to) = rng.choice(amounts), rng.choice(pairs)
            q = f"把 {a0} {f} 换成 {to}。"
            args = {"amount": a0, "from": f, "to": to}
        else:
            tp = rng.choice(topics)
            q = f"帮我搜一下{tp}的资料。"
            args = {"query": tp}
        rows.append({"prompt": wrap(q),
                     "answer": json.dumps({"tool": t, "args": args}, ensure_ascii=False),
                     "tag": "tool_call", "source": "tool_zh"})
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = []
    for p in sorted(SRC.glob("*.jsonl")):
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        n0 = len(rows)
        wrapped = renamed = pointed = 0
        for r in rows:
            old = r["prompt"]
            r["prompt"] = wrap(old)
            wrapped += r["prompt"] != old
            if p.stem.startswith("sft_kb_"):
                a = str(r.get("answer") or "")
                na = NAMES.sub("", a)
                if na != a:
                    r["answer"] = na
                    renamed += 1
            if p.stem in ("sft_creative", "sft_notes", "sft_notes_html"):
                a = str(r.get("answer") or "")
                na = per_line_points(a)
                if na != a:
                    r["answer"] = na
                    pointed += 1
            if p.stem == "sft_code":
                r["answer"] = pure_code(str(r.get("answer") or ""))
        out_rows = rows
        if p.stem == "sft_tool":
            out_rows = build_tool(900)
            print(f"  sft_tool 重造：{len(rows)} → {len(out_rows)} 条（含 30% 负样本）")
        with open(OUT / p.name, "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats.append((p.stem, n0, len(out_rows), wrapped, renamed, pointed))
        print(f"  {p.stem:<22}{n0:>7,} → {len(out_rows):>7,}（补 问/答 {wrapped}，清人名 {renamed}，分点 {pointed}）")

    total = sum(s[2] for s in stats)
    lines = ["# 第 2 遍格式修复（2026-10-31）", "",
             f"输入 `buckets_final2/` → 输出 `buckets_final3/`（{total:,} 条）", "",
             "| 桶 | 原条数 | 现条数 | 补 问/答 | 清人名 | 改分点 |", "|---|---|---|---|---|---|"]
    for name, n0, n1, w, rn, pt in stats:
        lines.append(f"| `{name}` | {n0:,} | {n1:,} | {w} | {rn} | {pt} |")
    lines += ["", "## 两件结构性改动", "",
              "* `sft_tool` **重造**：原桶 453 行里 JSON 可解析只有 11 行（2.4%），且没有 `tool`/`args` 字段；"
              "新桶按 bench 四件套（`get_weather` / `send_email` / `convert_currency` / `search_web`）"
              "生成 900 条，答案严格一行 JSON，并含 30% **不该调用**的负样本。",
              "* `sft_kb_facts` 45,219 行的裸问句全部补成 `问：…\\n答：` —— 这是「答：」位置标记的唯一来源。", "",
              "## 未处理（判据侧，需要 Lead 决策）", "",
              "1. 净化闸把 Python 整除 `//` 当 C 注释剥掉 → 240 行「括号不配对」里 193 行是误报；",
              "2. 「原地复读」在 `clean()` 抹空白后对代码天然误杀（`sft_code` 1,054 行）。",
              "改这两处会动到历史分数口径（`M500L_S11` 34.5% 就是用旧判据算的），所以没动。"]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n合计 {total:,} 条 → {OUT} · 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
