# -*- coding: utf-8 -*-
"""Audit of the V31/V32 SFT data (runs on 002 over the actual mix files).

For every mix (English/translation, knowledge, logic+math, format, Agent+Code v2)
and every ``group`` inside it, compute:
  * answer / prompt length distribution (mean, p50, p90, p99, max; %<5, %>500, %>1000)
  * empty / placeholder / refusal / uncertain / citation-like (hallucination smell)
  * prompt-echo and 4-gram repetition
  * task-format checks: "只输出数字/字母/名字" answers, long-form "答案：" presence,
    translation language direction, JSON validity for tool-call groups
and dump samples (shortest, longest, flagged) for manual reading.

Outputs (on 002): /root/autodl-tmp/eval/v31_audit.json and v31_audit_samples.jsonl
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import re
import statistics
import sys

QNE = pathlib.Path("/root/autodl-tmp/quality_new_experts")
OUT_JSON = pathlib.Path("/root/autodl-tmp/eval/v31_audit.json")
OUT_SAMPLES = pathlib.Path("/root/autodl-tmp/eval/v31_audit_samples.jsonl")

MIXES = {
    "v31_english": "reasoning_v31_english_mix.jsonl",
    "v31_knowledge": "reasoning_v31_knowledge_mix.jsonl",
    "v31_logic_math": "reasoning_v31_logic_math_mix.jsonl",
    "v31_fmt": "reasoning_v31_fmt_mix.jsonl",
    "v32_agent_code": "reasoning_v32_agent_code_mix.jsonl",
}

REFUSE = re.compile(r"(作为(一个)?(AI|人工智能)|抱歉|对不起|我无法|无法回答|无法确定|查不到|不知道|不确定)")
HALLU = re.compile(r"(https?://|doi[:：]?\s*10\.|研究表明|数据显示|据统计|调查显示|据报道|据称|据悉|《[^》]{2,30}》)")
PLACE = re.compile(r"(TODO|FIXME|xxx|XXX|占位|待补|\[.*?\]|\.\.\.|……)")
ECHO = re.compile(r"(以下是|下面是|答案是|答案：)")


def rep4(text: str) -> float:
    toks = re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+", text)
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
    return 1.0 - len(set(grams)) / max(1, len(grams))


def has_json(text: str) -> bool:
    dec = json.JSONDecoder()
    i = 0
    while True:
        j = text.find("{", i)
        if j < 0:
            return False
        try:
            dec.raw_decode(text[j:])
            return True
        except Exception:
            i = j + 1


def pct(vals, p):
    if not vals:
        return 0
    s = sorted(vals)
    return s[min(len(s) - 1, int(len(s) * p))]


def lang_dir(prompt: str) -> str:
    p = prompt.lower()
    if "译成英文" in p or "翻成英文" in p or "翻译成英文" in p or "translate into english" in p or "翻译成英语" in p:
        return "zh2en"
    if "译成中文" in p or "翻成中文" in p or "翻译成中文" in p or "translate into chinese" in p or "翻译成汉语" in p:
        return "en2zh"
    return "?"


def audit_mix(name: str, path: pathlib.Path):
    rng = random.Random(20261231)
    by = collections.defaultdict(lambda: {
        "n": 0, "alens": [], "plens": [], "cnt": collections.Counter(),
        "samples": [], "flag_samples": [], "random": [],
    })
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            g = str(r.get("group") or "?")
            d = by[g]
            p, a = str(r.get("prompt", "")), str(r.get("answer", ""))
            d["n"] += 1
            d["alens"].append(len(a))
            d["plens"].append(len(p))
            c = d["cnt"]
            if not a.strip():
                c["empty"] += 1
            if len(a) < 5:
                c["a_lt5"] += 1
            if len(a) < 20:
                c["a_lt20"] += 1
            if len(a) > 500:
                c["a_gt500"] += 1
            if len(a) > 1000:
                c["a_gt1000"] += 1
            if len(a) > 2000:
                c["a_gt2000"] += 1
            if len(p) > 1000:
                c["p_gt1000"] += 1
            if REFUSE.search(a):
                c["refuse_or_uncertain"] += 1
            if HALLU.search(a):
                c["citation_or_claim"] += 1
            if PLACE.search(a):
                c["placeholder"] += 1
            if a.strip() == p.strip() or (len(a) > 20 and a.strip() in p.strip()):
                c["echo"] += 1
            if rep4(a) > 0.30:
                c["rep4_gt0.3"] += 1
            if a.count("?") + a.count("？") >= 2:
                c["many_question_marks"] += 1

            # task-format checks
            ps = p.strip()
            if ps.endswith("只输出数字。"):
                c["fmt_num_prompts"] += 1
                if not re.fullmatch(r"-?\d+(?:\.\d+)?", a.strip()):
                    c["fmt_num_bad"] += 1
            if ps.endswith("只输出选项字母。"):
                c["fmt_mcq_prompts"] += 1
                if a.strip() not in ("A", "B", "C", "D"):
                    c["fmt_mcq_bad"] += 1
            if ps.endswith("只输出名字。"):
                c["fmt_name_prompts"] += 1
                if not (1 <= len(a.strip()) <= 6):
                    c["fmt_name_bad"] += 1
            if "答案：" in p or "以“答案：" in p:
                c["longform_prompts"] += 1
                if "答案：" not in a:
                    c["longform_no_answer_marker"] += 1
            if "能否推出" in p and ("请回答“能”或“不能”" in p or "请判断" in p):
                c["syllogism_prompts"] += 1
                if not (a.startswith("能") or a.startswith("不能")):
                    c["syllogism_bad_prefix"] += 1
            ld = lang_dir(p)
            if ld != "?":
                c["trans_" + ld] += 1
                cjk = len(re.findall(r"[\u4e00-\u9fff]", a))
                if ld == "zh2en" and cjk > 3:
                    c["trans_dir_bad"] += 1
                if ld == "en2zh" and cjk < 2:
                    c["trans_dir_bad"] += 1
                if "说明：" in a or "说明:" in a:
                    c["trans_has_explain"] += 1
                if len(a) > 220:
                    c["trans_gt220"] += 1
            if ("tool" in a[:40].lower()) or a.strip().startswith("{"):
                c["json_like"] += 1
                if not has_json(a):
                    c["json_invalid"] += 1
            if name == "v32_agent_code" and g.startswith("domain:"):
                if not has_json(a) and ("{\"tool\"" not in a and "tool" not in a[:40]):
                    c["agent_no_tool_json"] += 1

            # keep a few examples per group
            if len(d["samples"]) < 4:
                d["samples"].append({"prompt": p[:300], "answer": a[:400]})
            if (REFUSE.search(a) or HALLU.search(a) or c["echo"] and len(d["flag_samples"]) < 4) and len(d["flag_samples"]) < 6:
                d["flag_samples"].append({"prompt": p[:260], "answer": a[:360]})
            if len(d["random"]) < 8 and rng.random() < 0.01:
                d["random"].append({"prompt": p[:300], "answer": a[:400]})
    out = {}
    for g, d in sorted(by.items()):
        al, pl = d["alens"], d["plens"]
        out[g] = {
            "n": d["n"],
            "alen": {"mean": round(statistics.mean(al), 1), "p50": pct(al, 0.5), "p90": pct(al, 0.9),
                     "p99": pct(al, 0.99), "max": max(al)},
            "plen": {"p50": pct(pl, 0.5), "p90": pct(pl, 0.9), "max": max(pl)},
            "flags": dict(d["cnt"]),
            "samples": d["samples"],
            "flag_samples": d["flag_samples"],
            "random": d["random"],
        }
    return out


def main() -> int:
    allout = {}
    for name, fn in MIXES.items():
        p = QNE / fn
        if not p.is_file():
            print("missing", p)
            continue
        print(f"[audit] {name} ...", flush=True)
        allout[name] = audit_mix(name, p)
        for g, d in allout[name].items():
            c = d["flags"]
            print(f"  {g:34s} n={d['n']:6d} p50={d['alen']['p50']:4d} p90={d['alen']['p90']:4d} "
                  f"max={d['alen']['max']:5d} lt5={c.get('a_lt5',0):4d} gt500={c.get('a_gt500',0):4d} "
                  f"refuse={c.get('refuse_or_uncertain',0):4d} cite={c.get('citation_or_claim',0):4d} "
                  f"echo={c.get('echo',0):3d} rep={c.get('rep4_gt0.3',0):3d}", flush=True)
    OUT_JSON.write_text(json.dumps(allout, ensure_ascii=False, indent=1), encoding="utf-8")
    with OUT_SAMPLES.open("w", encoding="utf-8", newline="\n") as f:
        for name, groups in allout.items():
            for g, d in groups.items():
                for tag, key in [("flag", "flag_samples"), ("random", "random")]:
                    for s in d[key]:
                        f.write(json.dumps({"mix": name, "group": g, "kind": tag, **s}, ensure_ascii=False) + "\n")
    print("wrote", OUT_JSON, OUT_SAMPLES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
