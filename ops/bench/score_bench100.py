# -*- coding: utf-8 -*-
"""bench_100_v1 判分器。

用法：
  python ops/bench/score_bench100.py --answers answers.json          # 全部四类
  python ops/bench/score_bench100.py --answers answers.json --only calc,contract

answers.json 结构（按题号给模型原始输出）：
  {"L01": "……", "R01": "……", "C01": "[{\"culprit\": ...}]", "M01": "1008"}

判分规则：
  计算题：抽取数字，|作答−答案| ≤ tolerance → 1 分
  合同风险：解析 JSON，(culprit, risk) 配对算 P/R/F1；level 与依据各 0.1/项、上限 0.2 附加
  法规适用：从作答中抽 citation 与 pasal，两个都精确匹配各 0.5 分
  逻辑推理：rubric 判分无法自动做 → 输出待人工/LLM 判分清单（--logic-labels 可给人工分）
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BENCH = Path(__file__).resolve().parents[2] / "docs" / "bench" / "bench_100_v1.json"


def norm(s: str) -> str:
    s = (s or "").lower()
    s = s.replace("peraturan menteri keuangan", "pmk")
    s = re.sub(r"[\s\u00a0]+", " ", s)
    s = s.replace("tahun", "/").replace("no.", "").replace("nomor", "")
    s = re.sub(r"[^0-9a-z\u4e00-\u9fa5./\-]+", "", s)
    return s.strip()


CS = [
    re.compile(r"(PMK)\s*(?:No\.?)?\s*(\d{1,4})\s*/\s*(\d{4})", re.I),
    re.compile(r"\b(UU|PP|Perpres)\s*(?:No\.?)?\s*(\d{1,4})\s*/\s*(\d{4})", re.I),
    re.compile(r"\b(Permen(?:\s*LH)?|Peraturan)\s*(?:No\.?)?\s*(\d{1,4})\s*/\s*(\d{4})", re.I),
    re.compile(r"(PSAK)\s*(\d{1,3})", re.I),
    re.compile(r"(SAK\s*EP)", re.I),
]
PASAL = [
    re.compile(r"pasal\s*([0-9]+[A-Za-z]?(?:\.\d+)*(?:-\d+)?)", re.I),
    re.compile(r"第\s*([0-9]+[A-Za-z]?(?:\.\d+)*(?:-\d+)?)\s*条"),
    re.compile(r"artikel\s*([0-9]+[A-Za-z]?(?:\.\d+)*)", re.I),
]


def extract_citation(text: str) -> str:
    t = text or ""
    m = CS[0].search(t)
    if m:
        return f"PMK No. {m.group(2)}/{m.group(3)}"
    m = CS[1].search(t)
    if m:
        return f"{m.group(1).upper()} No. {m.group(2)}/{m.group(3)}"
    m = CS[2].search(t)
    if m:
        kw = "Permen LH" if "LH" in m.group(1).upper() else ("Peraturan" if "peraturan" in m.group(1).lower() else "Permen")
        return f"{kw} No. {m.group(2)}/{m.group(3)}"
    m = CS[3].search(t)
    if m:
        return f"PSAK {m.group(2)}"
    if re.search(r"sak\s*ep", t, re.I):
        return "SAK EP"
    return ""


def extract_pasal(text: str) -> str:
    for pat in PASAL:
        m = pat.search(text or "")
        if m:
            return m.group(1).lower()
    return ""


def score_calc(item: dict, ans: str) -> tuple[float, str]:
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", ans or "")
    if not nums:
        return 0.0, "无数字"
    got = float(nums[0].replace(",", ""))
    target = float(item["answer"])
    tol = float(item["tolerance"])
    ok = abs(got - target) <= tol
    return (1.0 if ok else 0.0), f"作答 {got} vs {target}（tol {tol}）"


def score_contract(item: dict, ans: str) -> tuple[float, str]:
    gold = {(g["culprit"].strip(), g["risk"].strip()) for g in item["gold"]}
    level_of = {(g["culprit"].strip(), g["risk"].strip()): g["level"] for g in item["gold"]}
    try:
        data = json.loads(ans[ans.find("["): ans.rfind("]") + 1])
        if not isinstance(data, list):
            raise ValueError
    except Exception:
        return 0.0, "非 JSON 数组"
    pred = set()
    level_hit = 0
    for o in data:
        if not isinstance(o, dict):
            continue
        key = (str(o.get("culprit", "")).strip(), str(o.get("risk", "")).strip())
        pred.add(key)
        if level_of.get(key) and str(o.get("level", "")).strip()[:1] == level_of[key][:1]:
            level_hit += 1
    if not pred:
        return 0.0, "空预测"
    tp = len(pred & gold)
    p = tp / len(pred)
    r = tp / len(gold)
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    bonus = min(0.2, 0.1 * level_hit)
    return round(min(1.0, f1 + bonus), 3), f"P={p:.2f} R={r:.2f} F1={f1:.2f} level命中={level_hit}"


def score_regs(item: dict, ans: str) -> tuple[float, str]:
    exp = item["expected"]
    got_c = extract_citation(ans)
    got_p = extract_pasal(ans)
    s = 0.0
    if norm(got_c) == norm(exp["citation"]):
        s += 0.5
    if got_p and got_p == str(exp["pasal"]).lower():
        s += 0.5
    return s, f"citation={got_c or '未识别'}（期望 {exp['citation']}）pasal={got_p or '未识别'}（期望 {exp['pasal']}）"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--only", default="calc,contract,regs,logic")
    ap.add_argument("--logic-labels", default="", help="人工/LLM 逻辑判分 json：{题号: 分数}")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    labels = json.loads(Path(args.logic_labels).read_text(encoding="utf-8")) if args.logic_labels else {}

    report = {}
    totals = {}

    def run(section: str, items: list[dict], fn):
        got = 0.0
        detail = []
        for it in items:
            ans = answers.get(it["id"], "")
            if not ans.strip():
                detail.append({"id": it["id"], "score": 0.0, "note": "未作答"})
                continue
            s, note = fn(it, ans)
            got += s
            detail.append({"id": it["id"], "score": round(s, 3), "note": note})
        totals[section] = (round(got, 2), len(items))
        report[section] = detail

    if "calc" in only:
        run("calc", bench["calc"], score_calc)
    if "contract" in only:
        run("contract", bench["contract"], score_contract)
    if "regs" in only:
        run("regs", bench["regs"], score_regs)
    if "logic" in only:
        got = sum(float(labels.get(it["id"], 0)) for it in bench["logic"])
        totals["logic"] = (round(got, 2), len(bench["logic"]))
        report["logic"] = [{"id": it["id"], "score": float(labels.get(it["id"], 0)),
                            "note": "人工/LLM 判分" if it["id"] in labels else "待判分：见 rubric"}
                           for it in bench["logic"]]

    print("=== bench_100_v1 得分 ===")
    grand = 0.0
    for k, (s, n) in totals.items():
        pct = 100 * s / n if n else 0
        grand += s
        print(f"  {k:<9} {s:>6.2f} / {n:<3} = {pct:5.1f}%")
    print(f"  {'合计':<9} {grand:>6.2f} / 100")
    if args.out:
        Path(args.out).write_text(json.dumps({"totals": totals, "report": report}, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print("明细已写入:", args.out)


if __name__ == "__main__":
    main()
