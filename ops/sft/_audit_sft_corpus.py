# -*- coding: utf-8 -*-
"""SFT 纠偏语料审计（2026-12-15）

检查：格式/唯一性/与 open20 泄漏/答案长度与重复/LLM 逐条事实与切题复核。
用法：python ops/sft/_audit_sft_corpus.py --data docs/sft/fact_fix-20261215.jsonl \
          --report .cache/audit/sft_fact_fix_20261215.md [--no-llm]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = (ROOT / ".cache/_ds_key.txt").read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"
SYS = ("你是严格的SFT语料质检员。逐条审查问答，判断："
       "(1) 答案的事实/常识/历史/科学是否有实质错误或误导；"
       "(2) 是否切题、清晰、不自相矛盾。"
       "每条输出 OK，或 FACT: 一句原因，或 QUAL: 一句原因。"
       "只输出 JSON 字符串数组，长度等于输入条数，不要解释。")


def grams(t: str, n: int = 6) -> set:
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def jac(a: str, b: str, n: int = 6) -> float:
    ga, gb = grams(a, n), grams(b, n)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def judge_batch(batch):
    payload = "\n\n".join(
        f"{i+1}. 问：{q}\n答：{a[:700]}" for i, (q, a) in enumerate(batch))
    body = {"model": "deepseek-chat", "temperature": 0,
            "messages": [{"role": "system", "content": SYS},
                         {"role": "user", "content": payload}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    for attempt in range(3):
        try:
            txt = json.loads(urllib.request.urlopen(req, timeout=180).read().decode())["choices"][0]["message"]["content"]
            m = re.search(r"\[.*\]", txt, re.S)
            arr = json.loads(m.group(0)) if m else None
            if isinstance(arr, list) and len(arr) == len(batch):
                return [str(x) for x in arr]
        except Exception:
            time.sleep(2 + attempt * 2)
    return ["JUDGE_FAIL"] * len(batch)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "docs/sft/fact_fix-20261215.jsonl"))
    ap.add_argument("--report", default=str(ROOT / ".cache/audit/sft_fact_fix_20261215.md"))
    ap.add_argument("--llm", action="store_true", default=True)
    ap.add_argument("--no-llm", dest="llm", action="store_false")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    issues = []
    #: 结构/格式
    bad_fmt = [r for r in rows if not (r.get("prompt", "").startswith("问：")
               and r.get("prompt", "").endswith("\n答：") and str(r.get("answer", "")).strip())]
    bad_enc = [r for r in rows if "\ufffd" in r.get("prompt", "") + r.get("answer", "")]
    if bad_fmt:
        issues.append(f"格式错误 {len(bad_fmt)}")
    if bad_enc:
        issues.append(f"含 U+FFFD {len(bad_enc)}")
    qs = [r["prompt"].split("\n")[0][2:] for r in rows]
    qcount = collections.Counter(qs)
    dups = [q for q, n in qcount.items() if n > 1]
    if dups:
        issues.append(f"重复问题 {len(dups)}")
    #: 与 open20 的泄漏
    open20 = []
    op = ROOT / ".cache/open20_sft224500_v7.jsonl"
    if op.is_file():
        open20 = [json.loads(l)["q"] for l in op.open(encoding="utf-8") if l.strip()]
    exact = [q for q in qs if q in set(open20)]
    near = []
    for r, q in zip(rows, qs):
        j = max((jac(q, o) for o in open20), default=0.0)
        if j >= 0.3:
            near.append((round(j, 2), q))
    near.sort(reverse=True)
    #: 一致性/质量启发式
    alens = [len(r["answer"]) for r in rows]
    def rep4(t):
        g = [t[i:i + 4] for i in range(max(0, len(t) - 3))]
        return 1 - len(set(g)) / len(g) if g else 0.0
    highrep = [q for r, q in zip(rows, qs) if rep4(r["answer"]) > 0.25]
    short = [(len(r["answer"]), q) for r, q in zip(rows, qs) if len(r["answer"]) < 10]
    ans_dup = collections.Counter(r["answer"] for r in rows)
    src = collections.Counter(r.get("src", "?") for r in rows)
    topics = collections.Counter(r.get("topic", "?") for r in rows)

    #: LLM 复核
    verdicts = []
    if a.llm:
        pairs = [(r["prompt"].split("\n")[0][2:], r["answer"]) for r in rows]
        batches = [pairs[i:i + 8] for i in range(0, len(pairs), 8)]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(judge_batch, b) for b in batches]
            for f in futs:
                verdicts.extend(f.result())
    n_ok = sum(1 for v in verdicts if v.strip().upper() == "OK")
    flags = [(i, qs[i], v) for i, v in enumerate(verdicts)
             if v.strip().upper() != "OK"]
    fail_j = sum(1 for v in verdicts if v == "JUDGE_FAIL")

    #: 写报告
    rp = pathlib.Path(a.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    L = []
    L.append("# SFT 纠偏语料审计（2026-12-15）\n")
    L.append(f"- 文件：`{a.data}`")
    L.append(f"- 行数：**{len(rows)}**；唯一问题：**{len(qcount)}**；空/格式错：{len(bad_fmt)}；乱码：{len(bad_enc)}")
    L.append(f"- tag：{dict(collections.Counter(r.get('tag') for r in rows))}；src：{dict(src)}")
    L.append(f"- 答案长度：均值 {statistics.mean(alens):.1f} 字，中位 {statistics.median(alens):.0f}，最短 {min(alens)}，最长 {max(alens)}")
    L.append(f"- 覆盖主题：**{len(topics)}** 个；最大的 8 个：{topics.most_common(8)}")
    L.append(f"- 答案重复组（同答案多问法，属预期）：{sum(1 for v in ans_dup.values() if v > 1)} 组（最大 {max(ans_dup.values())} 次）")
    L.append("\n## 泄漏与重复检查")
    L.append(f"- 与 open20 完全相同的问句：**{len(exact)}**")
    L.append(f"- 与 open20 的 6-gram Jaccard ≥0.30 的近重复：**{len(near)}**" + (f"（最高 {near[:3]}）" if near else ""))
    if open20 and near:
        L.append(f"  - 最高：{near[0]}")
    L.append("- 答案 4-gram 自重复率 >0.25：" + (f"{len(highrep)} 条 {highrep[:5]}" if highrep else "0"))
    L.append(f"- 超短答案（<10 字）：{len(short)} {short[:5]}")
    L.append("\n## LLM 逐条复核（事实 + 切题）")
    if a.llm:
        L.append(f"- 判定 OK：**{n_ok}/{len(verdicts)}**（{100*n_ok/max(len(verdicts),1):.1f}%）；异常/失败：{len(flags)}；判官失败：{fail_j}")
        for i, q, v in flags:
            L.append(f"  - [{i+1}] {q[:40]} → {v[:160]}")
    else:
        L.append("- 未启用（--no-llm）")
    L.append("\n## 问题汇总")
    L.extend([f"- {x}" for x in issues] or ["- 无硬性问题"])
    L.append("\n## 结论")
    L.append("- 结构与格式：" + ("通过" if not bad_fmt and not bad_enc and not dups else "有硬性问题"))
    L.append("- open20 泄漏：" + ("无完全重复" + ("，有近重复需复核" if near else "") if not exact else f"有 {len(exact)} 条完全重复"))
    if a.llm:
        L.append(f"- LLM 事实/切题通过率：{100*n_ok/max(len(verdicts),1):.1f}%")
    rp.write_text("\n".join(L) + "\n", encoding="utf-8")

    print(json.dumps({"rows": len(rows), "topics": len(topics), "exact_open20": len(exact),
                      "near_open20": len(near), "llm_ok": n_ok, "llm_flags": len(flags),
                      "judge_fail": fail_j, "issues": issues, "report": str(rp)},
                     ensure_ascii=False))
    for i, q, v in flags[:25]:
        print("FLAG", i + 1, q[:45], "=>", v[:180])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
