#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""Agent 壳子：让模型在**真正执行工具**的循环里干活，并按期望序列打分。

为什么需要它（用户 2026-10-31）
------------------------------
「如果他套个壳子真的干活了才算过关，所以需要全面一点，不是这种问答」
——300 题里 agent 只有 14 题、且只判「一轮里选对工具」，测不出「多步任务能不能做完」。

设计
----
* 工具：`get_weather` / `send_email` / `convert_currency` / `search_web`，
  **假数据但确定**（同一个城市永远同样结果），所以期望序列可验收；
* 循环：给任务 + 工具清单 + 已执行历史 → 模型输出 → 解析 → 执行 → 回填 → 下一步；
  模型输出自然语言即视为收尾；最多 4 步；
* 解析：只认**一行 JSON**（`{"tool":..., "args":{...}}`），解析不出来就当收尾；
* 期望：任务文件里写 `expect_tools`（工具名序列）+ `expect_args`（每个必需参数的取值），
  **只用于打分，绝不拼进 prompt**。

用法
----
    # 机制自检（不需要模型）
    python ops/eval/_agent_shell.py --selftest

    # 真跑一个权重
    python ops/eval/_agent_shell.py --ckpt /path/arm6.pt --tasks docs/bench/agent_tasks30.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

TOOLS_DOC_BENCH = ("可用工具：get_weather(city) 查天气；send_email(to, subject) 发邮件；"
                  "convert_currency(amount, from, to) 汇率换算；search_web(query) 搜索。")
TOOLS_DOC = ("可用工具：get_weather(city) 查天气；send_email(to, subject) 发邮件；"
             "convert_currency(amount, from, to) 换汇；search_web(query) 搜索")

#: 假数据（确定，评测可复现）
WEATHER = {"北京": {"desc": "小雨", "temp": 15}, "上海": {"desc": "晴", "temp": 26},
           "广州": {"desc": "阴", "temp": 24}, "深圳": {"desc": "多云", "temp": 25},
           "杭州": {"desc": "雪", "temp": -2}, "成都": {"desc": "小雨", "temp": 18}}
RATES = {("USD", "JPY"): 150.0, ("人民币", "美元"): 0.14, ("欧元", "人民币"): 7.8,
         ("USD", "CNY"): 7.1, ("日元", "美元"): 0.0067}
SEARCH = {"芯片出口": ["芯片出口管制趋严", "国产替代加速"],
          "大模型论文": ["长上下文仍是热点", "MoE 成为主流"],
          "新能源车": ["渗透率过半", "价格战延续"]}


def run_tool(call: dict) -> dict:
    t = call.get("tool")
    a = call.get("args") or {}
    if t == "get_weather":
        c = str(a.get("city") or "")
        if c in WEATHER:
            return {"ok": True, **WEATHER[c]}
        return {"ok": False, "error": "city_not_found", "city": c,
                "hint": "可选城市：" + "、".join(WEATHER)}
    if t == "send_email":
        if not a.get("to") or not a.get("subject"):
            return {"ok": False, "error": "missing_arg"}
        return {"ok": True, "id": f"mail-{abs(hash((a['to'], a['subject']))) % 10000}"}
    if t == "convert_currency":
        key = (str(a.get("from")), str(a.get("to")))
        if key not in RATES:
            return {"ok": False, "error": "rate_unavailable", "pair": list(key)}
        try:
            amt = float(a.get("amount"))
        except (TypeError, ValueError):
            return {"ok": False, "error": "bad_amount"}
        return {"ok": True, "result": round(amt * RATES[key], 2), "rate": RATES[key]}
    if t == "search_web":
        q = str(a.get("query") or "")
        for k, v in SEARCH.items():
            if k in q:
                return {"ok": True, "results": v}
        return {"ok": True, "results": [f"{q} 的相关资料（示意）"]}
    return {"ok": False, "error": "unknown_tool", "tool": t}


def parse_call(text: str) -> dict | None:
    """只接受「一行 JSON，含 tool」；其它都算收尾。"""
    t = text.strip()
    if not t:
        return None
    for line in reversed(t.splitlines()):
        line = line.strip().rstrip("。")
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(o, dict) and "tool" in o:
            return o
    return None


def build_prompt(task: str, history: list[str]) -> str:
    #: ⚠️ 必须和 bench 的 agent 题**同形**：2026-10-31 实测，换一种写法（只写"下一步？"）
    #:    模型就只回人话、一次工具都不调；bench 那 14 题能拿 6/14 靠的就是它这句话。
    #: 形如：问：可用工具：…\n用户说：「…」\n只输出一行 JSON …
    p = [f"问：{TOOLS_DOC_BENCH}", f"用户说：「{task}」"]
    if history:
        p.append("已完成：")
        p.extend(history)
    p.append('只输出一行 JSON，形如 {"tool": "函数名", "args": {...}}，不要解释。')
    return "\n".join(p) + "\n答："


def check(trace: list[dict], task: dict) -> tuple[bool, str]:
    want_tools = task.get("expect_tools") or []
    want_args = task.get("expect_args") or []
    got_tools = [t["call"].get("tool") for t in trace if t.get("call")]
    reasons = []
    if got_tools[: len(want_tools)] != want_tools:
        reasons.append(f"工具序列 期望{want_tools} 实际{got_tools}")
    for i, wa in enumerate(want_args):
        if i >= len(trace) or not trace[i].get("call"):
            reasons.append(f"第{i + 1}步缺失")
            continue
        args = trace[i]["call"].get("args") or {}
        for k, v in wa.items():
            if str(args.get(k)) != str(v):
                reasons.append(f"第{i + 1}步 args.{k} 期望{v} 实际{args.get(k)}")
    if task.get("expect_final_contains"):
        fin = trace[-1].get("final") or ""
        for kw in task["expect_final_contains"]:
            if kw not in fin:
                reasons.append(f"收尾缺关键词「{kw}」")
    return (not reasons), "; ".join(reasons)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="docs/bench/agent_tasks30.json")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--maxtok", type=int, default=96)
    args = ap.parse_args()

    tasks = json.loads(pathlib.Path(args.tasks).read_text(encoding="utf-8"))
    print(f"任务 {len(tasks)} 个 · 最多 {args.max_steps} 步")

    if args.selftest:
        # 用一个「只会照抄期望」的假模型跑通机制
        ok = 0
        for t in tasks:
            history, trace = [], []
            for step in range(args.max_steps):
                want = (t.get("expect_tools") or [])
                if step < len(want):
                    call = {"tool": want[step], "args": (t.get("expect_args") or [{}] * 4)[step]}
                    res = run_tool(call)
                    trace.append({"call": call, "result": res})
                    history.append(f"{step + 1}) {call['tool']}({call['args']}) → "
                                   f"{json.dumps(res, ensure_ascii=False)}")
                else:
                    trace.append({"final": " ".join(t.get("expect_final_contains") or ["完成"])})
                    break
            good, why = check(trace, t)
            ok += good
            if not good:
                print(f"  [{t['id']}] FAIL {why}")
        print(f"自检：{ok}/{len(tasks)} 通过（期望这条通路是 {len(tasks)}/{len(tasks)}）")
        return 0

    if not args.ckpt:
        print("需要 --ckpt 或 --selftest")
        return 2

    sys.path.insert(0, "/root/repo" if pathlib.Path("/root/repo").is_dir() else ".")
    from ops.train._chat_probe_051 import build  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415

    import torch
    tk_path = ("/root/autodl-tmp/tokenizer65k/tokenizer.json"
               if pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json").is_file()
               else "checkpoints/_sft250m/n336/tokenizer65k/tokenizer.json")
    tk = Tokenizer.from_file(tk_path)
    model = build(pathlib.Path(args.ckpt)).eval()
    try:
        model = model.cuda()
        dev = "cuda"
    except Exception:  # noqa: BLE001
        dev = "cpu"

    passed = 0
    out = []
    for t in tasks:
        history, trace = [], []
        for step in range(args.max_steps):
            prompt = build_prompt(t["prompt"], history)
            ids = [1] + tk.encode(prompt).ids
            x = torch.tensor([ids], device=dev)
            gen = []
            with torch.no_grad():
                for _ in range(args.maxtok):
                    logits = model(x[:, -1024:])[:, -1, :].float()
                    nxt = int(logits.argmax(-1))
                    if nxt == 1:
                        break
                    gen.append(nxt)
                    x = torch.cat([x, torch.tensor([[nxt]], device=dev)], 1)
            text = tk.decode(gen, skip_special_tokens=True)
            call = parse_call(text)
            if call is None:
                trace.append({"final": text.strip(), "raw": text})
                break
            res = run_tool(call)
            trace.append({"call": call, "result": res, "raw": text})
            history.append(f"{step + 1}) {call.get('tool')}({json.dumps(call.get('args'), ensure_ascii=False)})"
                           f" → {json.dumps(res, ensure_ascii=False)}")
        good, why = check(trace, t)
        passed += good
        out.append({"id": t["id"], "prompt": t["prompt"], "pass": good, "why": why,
                    "trace": trace})
        print(f"  [{t['id']}] {'PASS' if good else 'FAIL'} {why[:90]}")
    print(f"\n端到端：{passed}/{len(tasks)} 通过")
    pathlib.Path("/root/autodl-tmp/agent_shell_runs.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
