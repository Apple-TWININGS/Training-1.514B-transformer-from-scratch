# -*- coding: utf-8 -*-
"""**多轮**读文档探针：真正把工具跑起来（最多 3 轮），而不是只看模型第一句话。

为什么必须多轮：单轮探针下 `N9B`+600 步 doc-SFT 已经做到"定位 15/16"，但**综合 0/10、拒答 0/10**
—— 这不是模型不行，是**尺子不对**：综合题天生要"先检索、再读两处"，拒答题要先看到"无匹配"
才该说"未提及"。单轮只给一次发言机会，等于把多步能力判死。

本脚本的循环（每一轮只让模型输出一个 JSON 或一段最终回答）：
    问题 → [模型出调用] → 执行 → 把结果拼回题面 → 再问 → …（≤3 轮）
    最终判分用 `_doc_probe.judge` 的同一套判据，但 `executed` 累积**所有轮**的检索内容。

用法：
    python ops/_doc_probe_loop.py --ckpt /root/autodl-tmp/N9B_doc.pt --device cuda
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

from ops.doc_tools import read, search  # noqa: E402
from ops._bench_pt_run import load_ckpt  # noqa: E402
from ops._doc_probe import TOOL_DOC, call_of, judge  # noqa: E402

MAX_TURNS = 3
ABSENT_HINT = ("未提及", "没有提到", "文档中没有", "没有相关", "无法回答", "未找到", "不包含",
               "查不到", "没有可靠来源", "无法确认", "文档里没有", "没有这方面的")


def gen_fit(model, bundle, text: str, n: int) -> dict:
    """**按 ids 截断**再生成：多轮会把题面顶过 block_size（1024），截断要保留**最新**上下文。

    第一版直接调 `_bench_pt_run.gen`（传字符串），跑到第二/三轮就 `input exceeds block_size`——
    schema + 问题 + 工具结果 + 上一轮输出已经超过 1024 token。
    """
    dev = next(model.parameters()).device
    bs = int(getattr(model.config, "block_size", 1024))
    ids = bundle.encode(text)
    keep = max(64, bs - n - 8)
    ids = ids[-keep:]
    x = torch.tensor([ids], device=dev)
    out, why = [], "full"
    with torch.no_grad():
        for _ in range(n):
            logits = model(x)[0][:, -1, :].float()
            nxt = int(logits.argmax(-1))
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=dev)], dim=1)
            if nxt == gen_eos[0]:
                out.pop()
                why = "eos"
                break
    return {"text": bundle.decode(out), "n_tokens": len(out), "stop_why": why}


gen_eos = [0]


def exec_call(call: dict, idx: dict, lines: dict) -> tuple[str, bool]:
    tool = call.get("tool")
    if tool and "search" in str(tool) or str(tool) in ("find_in_doc", "lookup", "grep_doc"):
        hits = search(idx, lines, str(call.get("query") or ""), k=3)
        if not hits:
            return "工具结果：无匹配行。", False
        return ("工具结果：\n" + "\n".join(f"[{h['doc']} L{h['line_start']}-{h['line_end']}] {h['snippet']}"
                                          for h in hits), True)
    if tool and "read" in str(tool) or str(tool) in ("open_section", "show_lines"):
        #: 模型可能给出 `start: "RP"` 这种脏参数 —— 绝不能让它把整轮探针搞崩，按"非法调用"处理
        try:
            start, n = int(call.get("start") or 0), int(call.get("n") or 40)
        except (TypeError, ValueError):
            return "工具结果：参数不合法（start/n 必须是整数）。", False
        r = read(lines, str(call.get("doc") or ""), start, n)
        if "error" in r:
            return f"工具结果：{r['error']}", False
        return (f"工具结果（{r['doc']} L{r['line_start']}-{r['line_end']}）：\n{r['text']}", True)
    if tool and "outline" in str(tool) or str(tool) in ("toc", "list_sections"):
        return ("工具结果：\n" + "\n".join(f"{h['doc']} L{h['line']}: {h['heading']}"
                                         for h in idx["headings"][:30]), True)
    return "工具结果：无法识别的调用。", False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", default=str(ROOT / "docs" / "bench" / "doc_bench.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    a = ap.parse_args()

    idx = json.loads((ROOT / "docs" / "doc-index" / "index.json").read_text(encoding="utf-8"))
    lines = json.loads((ROOT / "docs" / "doc-index" / "lines.json").read_text(encoding="utf-8"))
    items = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))["items"]

    model, bundle, eos = load_ckpt(a.ckpt)
    model.to(a.device)
    gen_eos[0] = eos
    print(f"{pathlib.Path(a.ckpt).stem} · {len(items)} 题 · 多轮 ≤{a.max_turns} · device {a.device}")

    rows = []
    for it in items:
        prompt = TOOL_DOC.replace("{q}", it["q"])
        history, executed_all, turns, final = "", "", 0, ""
        for _ in range(a.max_turns):
            turns += 1
            r = gen_fit(model, bundle, prompt + history, a.n)
            call = call_of(r["text"])
            if call is None:
                final = r["text"]
                break
            res, ok = exec_call(call, idx, lines)
            res = res[:420]          #: 工具结果截短，免得一轮吃满窗口
            executed_all += " " + res
            history += f"\n上一轮模型输出：{r['text']}\n{res}\n请基于以上结果继续；若已能回答，直接回答，不要再发 JSON。\n"
            final = res
        v = judge(it, final + " " + executed_all[:2000], call_of(final), idx, lines)
        #: 拒答题：只要最后没编内容、且说过"未提及/查不到"都算对
        if it["kind"] == "拒答":
            said = any(h in (final + history) for h in ABSENT_HINT)
            kws = [str(k).lower() for k in it["expect"]["keywords"]]
            halluc = any(k in final.lower() for k in kws)
            v["ok"] = said and not halluc
        rows.append({"id": it["id"], "kind": it["kind"], "q": it["q"], "turns": turns,
                     "final": final[:300], **{k: v[k] for k in ("protocol", "arg", "ok", "hits")}})
        mark = "✓" if v["ok"] else "✗"
        print(f"  {mark} #{it['id']:>2} [{it['kind']}] {turns} 轮 · {(final or '')[:52]!r}")

    n = len(rows)
    for kind in ("定位", "综合", "拒答"):
        sub = [r for r in rows if r["kind"] == kind]
        if sub:
            k = sum(1 for r in sub if r["ok"])
            print(f"  {kind}: {k}/{len(sub)} = {100*k/len(sub):.1f}%")
    k = sum(1 for r in rows if r["ok"])
    print(f"总计: {k}/{n} = {100*k/n:.1f}%")
    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        print(f"→ {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
