# -*- coding: utf-8 -*-
"""构建 candidate-021 综合 SFT 数据：知识/代码/工具/聊天/安全/领域全覆盖。"""
from __future__ import annotations

import json
import random

ROOT = "<HOME>"
API = ROOT + "/api_gen"
OUT = ROOT + "/autodl-tmp/candidate021_mix.jsonl"
RND = random.Random(20261129)

API_CAPS = {
    # 知识 / 常识 / 通识
    "knowledge": 3000, "llm_knowledge": 1500, "math_phys_cs": 2000,
    "gb_standard": 1500, "gb_catalog": 1000, "ind_lang": 1000,
    "translation": 1500, "chinese_lit": 1000, "art": 500, "astronomy": 300,
    "biology": 600, "chemistry": 600, "civil_exam": 800, "cpa": 600,
    "finance_tax": 600, "english_qa": 800, "english_grammar": 500,
    "english_vocab": 500, "tsinghua": 500, "cot_zh": 2500,
    # 代码
    "code_test": 3000, "cs408": 2000,
    # 工具（多种题型，必须覆盖）
    "tool": 1500, "tool_args": 1200, "tool_multistep": 1200, "tool_no_call": 800,
    "tool_readout": 500, "tool_refuse": 400, "tool_seq": 600, "tool_state": 600,
    # 对话 / 共情 / 安全
    "eq": 500, "eq_action": 400, "eq_action2": 300, "eq_second_person": 300,
    "safety": 700, "danger_refuse2": 400, "quote_instruct": 300,
}
OTHER_CAPS = [
    (ROOT + "/autodl-tmp/ladder_d4c.jsonl", 4000),
    (ROOT + "/autodl-tmp/ladder_d5c_eq2.jsonl", 3000),
    (ROOT + "/autodl-tmp/train_domain_v2.jsonl", 6000),
    (ROOT + "/autodl-tmp/chat_patch.jsonl", 1500),
    (ROOT + "/open_chat.jsonl", 1000),
    (ROOT + "/_persona.jsonl", 500),
]


def read_rows(path):
    out = []
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("prompt") and r.get("answer"):
                    out.append(r)
    except FileNotFoundError:
        pass
    return out


def main() -> int:
    rows = []
    for cat, cap in API_CAPS.items():
        rs = read_rows(f"{API}/{cat}.jsonl")
        RND.shuffle(rs)
        rows += rs[:cap]
        print(f"{cat:18s} {len(rs):6d} -> {min(len(rs),cap):5d}")
    for path, cap in OTHER_CAPS:
        rs = read_rows(path)
        RND.shuffle(rs)
        rows += rs[:cap]
        print(f"{path.split('/')[-1]:22s} {len(rs):6d} -> {min(len(rs),cap):5d}")

    seen, out = set(), []
    for r in rows:
        k = (r["prompt"], r["answer"])
        if k in seen:
            continue
        seen.add(k)
        out.append({"prompt": r["prompt"], "answer": r["answer"]})
    RND.shuffle(out)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("TOTAL", len(out), "->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
