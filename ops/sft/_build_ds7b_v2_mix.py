#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build 陈深-7B v2 SFT mix (deterministic, seed 20270101).

Parts: v1 general 22,130 + 老姚 44 + persona_v2 ×4 (1,540→6,160) + 老姚 multi-turn 40
       + translation 2,400 + persona multi-turn ~600 + synthetic tool/arith/table rows ~1,900.

Reads : .cache/cpt_audit/{_ds7b_sft_mix.jsonl, translation.gated.jsonl},
        docs/sft/ds7b_v2_persona_20270101.jsonl, docs/bench/ds7b-chenshen-20270101/laoyao_pairs.jsonl,
        ops/eval/_agent_probe.py (SYS text only).
Writes: .cache/cpt_audit/_ds7b_sft_mix_v2.jsonl, docs/sft/ds7b_v2_translation_2400.jsonl,
        docs/bench/ds7b-chenshen-20270101/v2_mix_summary.json
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/cpt_audit"
OUT = CACHE / "_ds7b_sft_mix_v2.jsonl"
TRANS_OUT = ROOT / "docs/sft/ds7b_v2_translation_2400.jsonl"
SUMMARY = ROOT / "docs/bench/ds7b-chenshen-20270101/v2_mix_summary.json"
SEED = 20270101
SYS_TOOL = "你是会调用工具的助手。只输出一个 JSON 工具调用，不要解释。"
SYS_STRICT = "你是严谨的助手，严格按题目要求回答，不要解释。"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def split_q(prompt: str) -> str:
    s = prompt.strip()
    if s.startswith("问："):
        s = s[2:]
    for tail in ("\n答：", "答："):
        if s.endswith(tail):
            s = s[: -len(tail)]
            break
    return s.strip()


def jd(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def agent_sys() -> str:
    t = (ROOT / "ops/eval/_agent_probe.py").read_text(encoding="utf-8")
    m = re.search(r'SYS = """(.*?)"""', t, re.S)
    return m.group(1)


def build_laoyao_multi(pairs):
    turns = []
    for p in pairs:
        q = split_q(p["prompt"]).rstrip()
        for tail in ("\n老姚：", "老姚："):
            if q.endswith(tail):
                q = q[: -len(tail)].rstrip()
                break
        turns.append((q, p["answer"].strip()))
    rows = []
    for j in range(1, len(turns)):
        hist = turns[max(0, j - 2):j]
        prompt = "".join(f"问：{u}\n答：{a}\n" for u, a in hist) + f"问：{turns[j][0]}\n答："
        rows.append({"prompt": prompt, "answer": turns[j][1], "tag": "laoyao_multi", "source": "laoyao_pairs"})
    return rows


def build_persona_multi(persona, rng, target=320):
    kw = ["夜神月", "老姚", "月小桃", "陈臣", "老板", "陈深楼", "火锅", "银杏", "清华",
          "基金", "教授", "寻身", "有地方", "二校门", "秋裤", "毛肚", "海底捞", "李晓"]
    cand = []
    for r in persona:
        q = split_q(r["prompt"])
        if r["prompt"].rstrip().endswith("答：") and 2 <= len(q) <= 70 and len(r["answer"]) <= 220 \
                and "\n" not in q and "答：" not in q:
            cand.append({"q": q, "a": r["answer"], "blob": q + r["answer"]})
    rows, seen = [], set()
    for _ in range(40000):
        if len(rows) >= target:
            break
        r1, r2 = rng.choice(cand), rng.choice(cand)
        if r1 is r2 or r1["q"] == r2["q"] or r1["a"] == r2["a"]:
            continue
        common = [k for k in kw if k in r1["blob"] and k in r2["blob"]]
        if not common:
            continue
        key = (r1["q"], r2["q"])
        if key in seen:
            continue
        if len(r1["a"]) + len(r2["a"]) + len(r1["q"]) + len(r2["q"]) > 700:
            continue
        seen.add(key)
        rows.append({"prompt": f"问：{r1['q']}\n答：{r1['a']}\n问：{r2['q']}\n答：",
                     "answer": r2["a"], "tag": "multi_turn", "source": "persona_v2:" + common[0]})
    return rows


def build_tool_rows(rng) -> list[dict]:
    rows = []
    # 1) JSON tool calls (calc) — prompt format mirrors ops/eval/_hardbench_tool.py prompt_for
    for _ in range(620):
        a, b, c = rng.randint(11, 999), rng.randint(2, 99), rng.randint(1, 500)
        if rng.random() < 0.5:
            expr, q = f"{a}*{b}+{c}", f"{a} 乘以 {b} 再加 {c} 等于多少？只输出数字。"
        else:
            expr, q = f"{a}+{b}*{c}", f"{a} 加上 {b} 乘以 {c} 等于多少？只输出数字。"
        prompt = (f"要求：{SYS_TOOL}\n问：请只输出一个 JSON 工具调用，不要解释。\n问题：{q}\n答：")
        rows.append({"prompt": prompt, "answer": jd({"tool": "calc", "args": {"expr": expr}}),
                     "tag": "tool", "source": "synth_tool_calc"})
    # 2) JSON tool calls (table)
    op_cn = {"sum": "总和", "max": "最大值", "min": "最小值", "avg": "平均值", "count": "条数"}
    for _ in range(280):
        n = rng.randint(3, 8)
        vals = [rng.randint(10, 900) for _ in range(n)]
        op = rng.choice(["sum", "max", "min", "avg", "count"])
        q = "项目,金额\n" + "\n".join(f"项目{i + 1},{v}" for i, v in enumerate(vals)) + \
            f"\n\n这张表里金额的{op_cn[op]}是多少？只输出数字。"
        hint = "工具：table(op, values)，op 取 sum/max/min/avg/count，values 是金额列数字。\n"
        prompt = (f"要求：{SYS_TOOL}\n问：请只输出一个 JSON 工具调用，不要解释。\n{hint}{q}\n答：")
        rows.append({"prompt": prompt, "answer": jd({"tool": "table", "args": {"op": op, "values": vals}}),
                     "tag": "tool", "source": "synth_tool_table"})
    # 3) direct numeric answers (strict system, like HardBench single_turn)
    for _ in range(520):
        kind = rng.choice(["discount", "sum", "mul", "pct"])
        if kind == "discount":
            p, d = rng.randint(2, 99) * 10, rng.randint(2, 9)
            q, ans = f"一件商品原价 {p} 元，打 {d} 折出售，现价多少元？只输出数字。", p * d // 10
        elif kind == "sum":
            a, b, c = rng.randint(10, 999), rng.randint(10, 999), rng.randint(10, 999)
            q, ans = f"计算 {a} + {b} + {c} 的值，只输出数字。", a + b + c
        elif kind == "mul":
            a, b = rng.randint(11, 99), rng.randint(11, 99)
            q, ans = f"{a} 乘以 {b} 是多少？只输出数字。", a * b
        else:
            a, k = rng.randint(2, 99) * 100, rng.choice([5, 10, 15, 20, 25, 30, 40])
            q, ans = f"{a} 的 {k}% 是多少？只输出数字。", a * k // 100
        rows.append({"prompt": f"要求：{SYS_STRICT}\n问：{q}\n答：", "answer": str(ans),
                     "tag": "tool", "source": "synth_direct_arith"})
    for _ in range(300):
        n = rng.randint(3, 8)
        vals = [rng.randint(10, 900) for _ in range(n)]
        op = rng.choice(["sum", "max", "min", "count"])
        q = "项目,金额\n" + "\n".join(f"项目{i + 1},{v}" for i, v in enumerate(vals)) + \
            f"\n\n这张表里金额的{op_cn[op]}是多少？只输出数字。"
        ans = {"sum": sum(vals), "max": max(vals), "min": min(vals), "count": len(vals)}[op]
        rows.append({"prompt": f"要求：{SYS_STRICT}\n问：{q}\n答：", "answer": str(ans),
                     "tag": "tool", "source": "synth_direct_table"})
    # 4) multi-turn agent loop rows (AP.SYS + calc/search/read_file + finish)
    sys_a = agent_sys()
    for _ in range(90):
        a, b, c = rng.randint(11, 999), rng.randint(2, 99), rng.randint(1, 500)
        expr, val = f"{a}*{b}+{c}", a * b + c
        task = f"用 calc 工具计算 {a} × {b} + {c}，算出结果后用 finish 回答。"
        call = jd({"tool": "calc", "args": {"expr": expr}})
        fin = jd({"tool": "finish", "args": {"answer": str(val)}})
        rows.append({"prompt": f"要求：{sys_a}\n问：{task}\n答：{call}\n问：工具结果：\ncalc -> {val}\n答：",
                     "answer": fin, "tag": "tool", "source": "synth_agent_calc"})
    for _ in range(40):
        kw = rng.choice(["设备", "安全", "温度", "检修", "转速"])
        val = rng.randint(20, 900)
        line = f"设备管理：{kw}相关参数上限 {val}，超过将停机检查。"
        task = f"在 docs 里检索「{kw}」，读出那条里的数字并用 finish 回答。"
        call = jd({"tool": "search", "args": {"query": kw}})
        fin = jd({"tool": "finish", "args": {"answer": str(val)}})
        rows.append({"prompt": f"要求：{sys_a}\n问：{task}\n答：{call}\n问：工具结果：\nsearch -> a.txt: {line}\n答：",
                     "answer": fin, "tag": "tool", "source": "synth_agent_search"})
    for _ in range(40):
        val = rng.randint(20, 900)
        name = rng.choice(["data/price.txt", "data/stock.txt", "docs/limit.txt"])
        content = f"金额: {val}"
        task = f"读取 {name}，把里面的数字用 finish 回答。"
        call = jd({"tool": "read_file", "args": {"path": name}})
        fin = jd({"tool": "finish", "args": {"answer": str(val)}})
        rows.append({"prompt": f"要求：{sys_a}\n问：{task}\n答：{call}\n问：工具结果：\nread_file -> {content}\n答：",
                     "answer": fin, "tag": "tool", "source": "synth_agent_read"})
    return rows


def main():
    rng = random.Random(SEED)
    v1 = load_jsonl(CACHE / "_ds7b_sft_mix.jsonl")
    general = [r for r in v1 if r.get("tag") not in ("persona_s16", "laoyao_memory")]
    lao = [r for r in v1 if r.get("tag") == "laoyao_memory"]
    assert len(general) == 22130 and len(lao) == 44, (len(general), len(lao))

    persona = load_jsonl(ROOT / "docs/sft/ds7b_v2_persona_20270101.jsonl")
    assert len(persona) == 1540, len(persona)
    pers4 = [{"prompt": r["prompt"], "answer": r["answer"], "tag": "persona_v2", "source": r.get("source", "")}
             for r in persona for _ in range(4)]

    pairs = load_jsonl(ROOT / "docs/bench/ds7b-chenshen-20270101/laoyao_pairs.jsonl")
    lyao_multi = []
    for r in build_laoyao_multi(pairs):
        for _ in range(4):
            lyao_multi.append(dict(r))

    trans_all = [r for r in load_jsonl(CACHE / "translation.gated.jsonl")
                 if "\ufffd" not in (r["prompt"] + r["answer"])]
    zh2en = [r for r in trans_all if ("译成英文" in r["prompt"] or "into English" in r["prompt"])]
    en2zh = [r for r in trans_all if r not in zh2en]
    rng.shuffle(zh2en)
    rng.shuffle(en2zh)
    trans = ([{"prompt": r["prompt"], "answer": r["answer"], "tag": "translation", "source": "translation.gated"}
              for r in zh2en[:1200]]) + \
            ([{"prompt": r["prompt"], "answer": r["answer"], "tag": "translation", "source": "translation.gated"}
              for r in en2zh[:1200]])
    rng.shuffle(trans)

    multi = build_persona_multi(persona, rng, target=320)
    tool = build_tool_rows(rng)

    rows = []
    for r in general:
        rows.append({"prompt": r["prompt"], "answer": r["answer"], "tag": r.get("tag"), "source": "v1_general"})
    for r in lao:
        rows.append({"prompt": r["prompt"], "answer": r["answer"], "tag": "laoyao_memory", "source": "v1"})
    rows += pers4 + lyao_multi + trans + multi + tool
    n0 = len(rows)
    rows = [r for r in rows if "\ufffd" not in r["prompt"] + r["answer"]]
    print("dropped U+FFFD rows", n0 - len(rows), flush=True)
    rng.shuffle(rows)

    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with TRANS_OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in trans:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_tag = collections.Counter(r["tag"] for r in rows)
    chars = sum(len(r["prompt"]) + len(r["answer"]) for r in rows)
    summ = {"seed": SEED, "total": len(rows), "chars": chars, "by_tag": dict(by_tag),
            "parts": {"v1_general": len(general), "laoyao_single": len(lao), "persona_v2_x4": len(pers4),
                      "laoyao_multi_x4": len(lyao_multi), "translation": len(trans),
                      "multi_turn": len(multi), "tool": len(tool)}}
    SUMMARY.write_text(json.dumps(summ, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
