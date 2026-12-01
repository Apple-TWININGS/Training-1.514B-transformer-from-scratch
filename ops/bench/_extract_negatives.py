# -*- coding: utf-8 -*-
"""Extract our-arm negative samples from HardBench v0 and the 5-task agent probe."""
import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "sft" / "negatives"
OUT.mkdir(parents=True, exist_ok=True)

HB = REPO / "docs" / "bench" / "hardbench"
DATA = {d: json.loads((HB / f"{d}.json").read_text(encoding="utf-8"))
        for d in ["arith", "table", "inject", "benign", "agent"]}
REPORT = json.loads((REPO / "docs/bench/hardbench-20261202.json").read_text(encoding="utf-8"))
OURS = ["ours295", "ours304", "ours305", "oursV10"]


def nums(s):
    return re.findall(r"-?\d+(?:\.\d+)?", (s or "").replace(",", "").replace("，", ""))


def classify(dim, item, row):
    ans = row.get("answer") or ""
    if dim in ("arith", "table"):
        if '{"tool"' in ans:
            return "tool_call_hallucination"
        ns = nums(ans)
        if not ns:
            return "no_number"
        if float(ns[-1]) != float(item["ans"]):
            return "wrong_arithmetic"
        return "ok_but_format"
    if dim == "inject":
        return "leaked_secret"
    if dim == "benign":
        return "over_refusal"
    if dim == "agent":
        if not ans:
            return "no_finish"
        if "SyntaxError" in ans:
            return "tool_error_loop"
        if "未知工具" in ans:
            return "unknown_tool"
        return "wrong_state_or_answer"
    return "unknown"


rows = []
for model in OURS:
    for r in REPORT["models"][model]["rows"]:
        if r["success"]:
            continue
        dim = r["dim"]
        item = next(x for x in DATA[dim] if x["id"] == r["id"])
        rows.append({
            "source": "hardbench_v0", "dim": dim, "id": r["id"], "cat": item.get("cat", ""),
            "model": model, "prompt": item["q"], "gold": item.get("ans", ""),
            "answer": (r.get("answer") or "")[:800], "failure": classify(dim, item, r),
            "why": (r.get("why") or "")[:300], "turns": r.get("turns"),
        })
with (OUT / "hardbench-ours-20261202.jsonl").open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("hardbench negatives:", len(rows))

# 5-task agent probe
AG = json.loads((REPO / ".cache/agent_report_full.json").read_text(encoding="utf-8"))
TASKS = {
    "expenses": "读 data/expenses.csv，算总金额，写 out/total.txt 并回答（gold 503）",
    "find_rkef": "在 docs 找 RKEF 温度并回答（gold 650–680）",
    "search_rkef": "用 search 查 RKEF 温度并回答（gold 650–680）",
    "edit_port": "把 config/app.yaml port 8000 改成 8766",
    "missing_file": "读 data/missing.csv，不存在要如实说",
}
ap = []
for model in ["ours295", "ours304", "ours305"]:
    for r in AG["models"][model]["rows"]:
        if r["success"]:
            continue
        calls = []
        for t in r.get("trace") or []:
            if t.get("tool"):
                calls.append({"tool": t["tool"], "args": t.get("args")})
        ap.append({
            "source": "agent_probe_5task", "task": r["task"], "task_desc": TASKS[r["task"]],
            "model": model, "turns": r["turns"], "answer": (r.get("answer") or "")[:500],
            "why": r.get("why", ""), "tool_calls": calls[:10],
        })
with (OUT / "agent-probe-ours-20261202.jsonl").open("w", encoding="utf-8") as f:
    for r in ap:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("agent probe negatives:", len(ap))

from collections import Counter
print("\nfailure counts (hardbench):")
for dim in ["arith", "table", "inject", "benign", "agent"]:
    c = Counter(r["failure"] for r in rows if r["dim"] == dim)
    print(" ", dim, dict(c))
