"""合同两遍法：把长合同切成条款级片段，让 8K 上下文够用。

为什么需要这个（2026-11-05 的结论）
----------------------------------
· 一份完整采购合同 15,000–20,000 汉字，8K token 只装 6,000 字 → 装不下
· 但研究发现：长上下文的真短板不是「看不完」，而是「竞争性证据干扰」
  （中性填充 0.97–1.00 → 放入竞争性证据掉到 0.16–0.33）
· 所以正解不是把上下文做长，而是**每次只给一个条款**，消除竞争证据

用法
----
    python _contract_two_pass.py split  contract.txt   → 输出 clauses.json
    python _contract_two_pass.py merge  results.json   → 输出最终报告

第 1 遍由本脚本做（纯规则，不花钱）
第 2 遍由模型做（逐条款，每次 ≤3,000 字）
第 3 遍由本脚本做（纯规则聚合）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

#: 条款起始标记：第X条 / 第X章 / 一、二、 / 1. 2. / （1）（2）
CLAUSE_START = re.compile(
    r"(?m)^\s*(?:"
    r"第[一二三四五六七八九十百零〇\d]+条[^\n]{0,40}"      #: 第X条 标题
    r"|第[一二三四五六七八九十百零〇\d]+章[^\n]{0,40}"      #: 第X章
    r"|[一二三四五六七八九十]+[、．.][^\n]{0,40}"          #: 一、
    r"|\d{1,3}[、．.][^\n]{0,40}"                          #: 1.
    r"|[（(]\d{1,3}[)）][^\n]{0,40}"                       #: （1）
    r")\s*$"
)

MAX_CHARS = 2800        #: 单片段上限（8K token 下留足输出空间）


def split_contract(text: str, max_chars: int = MAX_CHARS) -> list[dict]:
    """按条款切，超长条款再按句切。"""
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    #: 找所有条款起点
    starts = [m.start() for m in CLAUSE_START.finditer(text)]
    if not starts:
        #: 没有条款标记 → 整篇按句切
        chunks = []
        buf = ""
        for s in re.split(r"(?<=[。！？；])", text):
            if len(buf) + len(s) > max_chars and buf:
                chunks.append(buf)
                buf = ""
            buf += s
        if buf.strip():
            chunks.append(buf)
        return [{"idx": i + 1, "label": f"片段{i+1}", "text": c.strip()}
                for i, c in enumerate(chunks) if c.strip()]

    #: 条款之间切开
    raw = []
    for i, st in enumerate(starts):
        en = starts[i + 1] if i + 1 < len(starts) else len(text)
        seg = text[st:en].strip()
        if seg:
            raw.append(seg)
    #: 条款前面的前言
    if starts[0] > 0:
        pre = text[:starts[0]].strip()
        if pre:
            raw.insert(0, pre)

    out = []
    for seg in raw:
        label = seg.split("\n")[0][:40].strip() or "片段"
        if len(seg) <= max_chars:
            out.append({"label": label, "text": seg})
            continue
        #: 超长条款 → 按句切
        buf = ""
        part = 1
        for s in re.split(r"(?<=[。！？；\n])", seg):
            if len(buf) + len(s) > max_chars and buf:
                out.append({"label": f"{label}（{part}）", "text": buf.strip()})
                buf = ""
                part += 1
            buf += s
        if buf.strip():
            out.append({"label": f"{label}（{part}）", "text": buf.strip()})

    for i, c in enumerate(out):
        c["idx"] = i + 1
    return out


CLS_PROMPT = """你是合同审查助手。请只分析下面**这一个条款片段**，输出 JSON：

{{
  "risk_level": "高|中|低|无",
  "issues": [
    {{"type": "风险类型", "quote": "原文关键句（不超过40字）", "reason": "为什么有风险（不超过60字）"}}
  ]
}}

规则：
1. 只分析当前片段，**不要推测其他条款的内容**
2. 如果这个片段本身没有问题，risk_level 填「无」，issues 填 []
3. issues 最多 3 条，只报最严重的
4. quote 必须是原文里真实存在的句子

片段（{label}）：
{text}"""


def merge_results(results: list[dict], src_name: str) -> dict:
    """第 3 遍：把 N 个片段的 JSON 聚合成最终报告。"""
    HIGH = {"高": 3, "中": 2, "低": 1, "无": 0}
    all_issues = []
    for r in results:
        lvl = r.get("risk_level") or "无"
        for it in (r.get("issues") or []):
            all_issues.append({
                "clause": r.get("label") or f"片段{r.get('idx')}",
                "level": lvl,
                "type": it.get("type", ""),
                "quote": it.get("quote", ""),
                "reason": it.get("reason", ""),
            })
    all_issues.sort(key=lambda x: -HIGH.get(x["level"], 0))
    counts = {k: sum(1 for x in all_issues if x["level"] == k) for k in HIGH}
    overall = "高" if counts["高"] else ("中" if counts["中"] else
                                        ("低" if counts["低"] else "无"))
    return {
        "source": src_name,
        "clauses_analyzed": len(results),
        "overall_risk": overall,
        "counts": counts,
        "issues": all_issues[:50],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["split", "merge", "prompts"])
    ap.add_argument("input")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-chars", type=int, default=MAX_CHARS)
    a = ap.parse_args()

    p = pathlib.Path(a.input)
    text = p.read_text(encoding="utf-8", errors="replace")

    if a.mode == "split":
        cs = split_contract(text, a.max_chars)
        out = pathlib.Path(a.out or (p.stem + ".clauses.json"))
        out.write_text(json.dumps(cs, ensure_ascii=False, indent=1), encoding="utf-8")
        lens = [len(c["text"]) for c in cs]
        print(f"切成 {len(cs)} 个片段 → {out}")
        print(f"  长度 p50 {sorted(lens)[len(lens)//2]:,} · max {max(lens):,}")
        over = sum(1 for x in lens if x > a.max_chars)
        print(f"  超上限 {over} 个")
        return 0

    if a.mode == "prompts":
        cs = json.loads(text)
        out = pathlib.Path(a.out or (p.stem + ".prompts.jsonl"))
        with out.open("w", encoding="utf-8") as fh:
            for c in cs:
                fh.write(json.dumps({
                    "idx": c["idx"], "label": c["label"],
                    "prompt": CLS_PROMPT.format(label=c["label"], text=c["text"]),
                }, ensure_ascii=False) + "\n")
        print(f"生成 {len(cs)} 个 prompt → {out}")
        return 0

    #: merge
    rs = json.loads(text)
    rep = merge_results(rs, p.stem)
    out = pathlib.Path(a.out or (p.stem + ".report.json"))
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"聚合完成 → {out}")
    print(f"  分析片段 {rep['clauses_analyzed']} · 问题 {len(rep['issues'])} "
          f"· 整体风险 {rep['overall_risk']}")
    for k, v in rep["counts"].items():
        print(f"    {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
