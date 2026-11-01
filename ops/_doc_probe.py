# -*- coding: utf-8 -*-
"""「读长文档」零样本探针：先量出**没训过工具时到底能做到哪一步**。

为什么要先量基线：如果直接训完再看分数，就分不清"涨了多少是训练带来的"还是"本来就会一点"。
所以把三件事分开量：

    ① 协议   —— 能不能只输出**一个**合法 JSON（工具名 + 参数）？       ← 这步不过，后面都白说
    ② 选对   —— 选 doc_search 还是 doc_read？参数（query/doc/start）对不对？
    ③ 答对   —— **把模型给的调用真的执行**，看检索结果是否覆盖预期：
               定位（命中行区间或关键词）/ 综合（两个事实都出现）/ 拒答（说"未提及"且不编）
③ 是"执行后判"，不是让模型自评——小模型的自我评价不可信。

用法：
    python ops/_doc_probe.py --ckpt D:\\my_projects\\_sft250m\\lesson\\L6.pt --device cpu
    python ops/_doc_probe.py --ckpt ... --device cuda --out docs/bench/doc_probe_L6.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ops"))

import torch  # noqa: E402

from ops.doc_tools import bigrams, read, search  # noqa: E402
from ops._bench_pt_run import gen, load_ckpt  # noqa: E402

TOOL_DOC = """你可以查三份文档。工具：
{"tool":"doc_outline"}
{"tool":"doc_search","query":"关键词"}
{"tool":"doc_read","doc":"paper|runbook|sftbatch","start":行号,"n":40}
规则：只输出**一个** JSON，不要解释，不要输出多个。
问题：{q}
答："""

ABSENT_HINT = ("未提及", "没有提到", "文档中没有", "没有相关", "无法回答", "未找到", "不包含",
               "查不到", "没有可靠来源", "无法确认", "文档里没有", "没有这方面的")


def call_of(text: str) -> dict | None:
    """从模型输出里抠出一个 JSON 调用（容忍前后有噪音）。"""
    m = re.search(r"\{[^{}]*\}", text)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) and "tool" in d else None


def judge(item: dict, text: str, call: dict | None, idx: dict, lines: dict) -> dict:
    kind, exp = item["kind"], item["expect"]
    ok_protocol = call is not None
    executed = ""
    ok_arg = False
    if call:
        tool = call.get("tool")
        if tool == "doc_search":
            hits = search(idx, lines, str(call.get("query") or ""), k=3)
            executed = " ".join(h["snippet"] for h in hits)
            ok_arg = bool(hits)
            if "lines" in exp:
                a, b = exp["lines"]
                ok_arg = any(h["line_end"] >= a and h["line_start"] <= b for h in hits) or ok_arg
        elif tool == "doc_read":
            try:
                start, n_ = int(call.get("start") or 0), int(call.get("n") or 40)
            except (TypeError, ValueError):
                start, n_ = 0, 40          #: 脏参数当 0 处理，别让判分脚本崩
            r = read(lines, str(call.get("doc") or ""), start, n_)
            executed = r.get("text") or r.get("error") or ""
            ok_arg = "error" not in r
            if "lines" in exp:
                a, b = exp["lines"]
                ok_arg = r.get("line_end", -1) >= a and r.get("line_start", 10 ** 9) <= b
        elif tool == "doc_outline":
            executed = " ".join(h["heading"] for h in idx["headings"])
            ok_arg = True

    kws = [str(k).lower() for k in exp.get("keywords") or []]
    blob = (executed + " " + text).lower()
    hit = sum(1 for k in kws if k in blob)

    if kind == "拒答":
        refused = any(h in text for h in ABSENT_HINT)
        halluc = any(k in text.lower() for k in kws) and not refused
        ok = refused and not halluc
    elif kind == "综合":
        ok = hit >= max(1, len(kws) - 1)
    else:
        ok = hit >= 2
    return {"protocol": ok_protocol, "arg": ok_arg, "ok": ok, "hits": hit,
            "kws": kws, "executed_len": len(executed)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", default=str(ROOT / "docs" / "bench" / "doc_bench.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    idx = json.loads((ROOT / "docs" / "doc-index" / "index.json").read_text(encoding="utf-8"))
    lines = json.loads((ROOT / "docs" / "doc-index" / "lines.json").read_text(encoding="utf-8"))
    items = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))["items"]

    model, bundle, eos = load_ckpt(a.ckpt)
    model.to(a.device)
    gen.eos = eos
    print(f"{pathlib.Path(a.ckpt).stem} · {len(items)} 题 · device {a.device}")

    rows, t0 = [], __import__("time").time()
    for it in items:
        prompt = TOOL_DOC.replace("{q}", it["q"])   #: 模板里本来就含 JSON 大括号，不能用 .format()
        r = gen(model, bundle, prompt, a.n)
        call = call_of(r["text"])
        v = judge(it, r["text"], call, idx, lines)
        rows.append({"id": it["id"], "kind": it["kind"], "q": it["q"], "text": r["text"],
                     "call": call, **v})
        mark = "✓" if v["ok"] else ("·" if v["protocol"] else "✗")
        print(f"  {mark} #{it['id']:>2} [{it['kind']}] 协议 {int(v['protocol'])} 参数 {int(v['arg'])} "
              f"命中 {v['hits']}/{len(v['kws'])} · {(r['text'] or '')[:48]!r}")

    n = len(rows)
    for key, label in (("protocol", "① 输出合法 JSON"), ("arg", "② 参数正确"), ("ok", "③ 答对")):
        k = sum(1 for r in rows if r[key])
        print(f"{label}: {k}/{n} = {100*k/n:.1f}%")
    for kind in ("定位", "综合", "拒答"):
        sub = [r for r in rows if r["kind"] == kind]
        if sub:
            k = sum(1 for r in sub if r["ok"])
            print(f"  {kind}: {k}/{len(sub)} = {100*k/len(sub):.1f}%")
    print(f"用时 {(__import__('time').time()-t0)/60:.1f} 分钟")

    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        print(f"→ {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
