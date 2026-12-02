# -*- coding: utf-8 -*-
"""Mini agent-task probe: can small models actually use tools to finish a task?

Protocol: one JSON tool call per turn; harness executes it and feeds back an
observation; up to 8 turns. Tasks are small file/calc/search tasks with a
deterministic success check (workspace + final answer).

Models:
  ours : Laniakea GPT500 ckpt (loaded via ops/eval/_eval610.py build/gen)
  hf   : plain transformers AutoModelForCausalLM + chat template (Qwen / MiniCPM)

Usage (on a GPU box with /root/repo):
  python ops/eval/_agent_probe.py --out /root/agent_report.json \
    --model ours295:/root/autodl-tmp/agent_models/sft_chatfix-mix-b100-lr2.5e-6.pt:ours \
    --model qwen25:/root/autodl-tmp/agent_models/qwen25-1.5b:hf \
    --model cpm5:/root/autodl-tmp/minicpm5-1b:hf
"""
from __future__ import annotations

import argparse
import ast
import gc
import importlib.util
import json
import pathlib
import re
import shutil
import sys
import time
import traceback

import torch

REPO = pathlib.Path("/root/repo")
sys.path.insert(0, str(REPO))

SYS = """你是一个会使用工具的助手。可用工具：
- read_file(path)：读文本文件
- list_dir(path)：列目录
- write_file(path, content)：写文件
- calc(expr)：算四则运算
- search(query)：在 docs 里检索
- finish(answer)：任务完成时回答

规则：每次只输出一个 JSON 对象，不要输出别的文字。格式：
{"tool":"read_file","args":{"path":"data/a.txt"}}
完成时：
{"tool":"finish","args":{"answer":"最终答案"}}

示例：
用户：读 a.txt 告诉我内容
助手：{"tool":"read_file","args":{"path":"a.txt"}}
用户：工具结果：hello
助手：{"tool":"finish","args":{"answer":"a.txt 的内容是 hello"}}
"""

MAX_TURNS = 8


# ───────────────────────── tools ─────────────────────────
def _safe_calc(expr: str) -> str:
    node = ast.parse(expr, mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                return a / b
        raise ValueError("bad expr")

    return str(ev(node))


def exec_tool(ws: pathlib.Path, name: str, args: dict) -> str:
    try:
        if name == "read_file":
            p = ws / str(args.get("path", ""))
            if not p.is_file():
                return f"错误：文件不存在：{args.get('path')}"
            return p.read_text(encoding="utf-8")[:2000]
        if name == "list_dir":
            p = ws / str(args.get("path", "."))
            if not p.is_dir():
                return f"错误：目录不存在：{args.get('path')}"
            return "\n".join(sorted(x.name for x in p.iterdir()))
        if name == "write_file":
            p = ws / str(args.get("path", ""))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args.get("content", "")), encoding="utf-8")
            return "写入成功"
        if name == "calc":
            return _safe_calc(str(args.get("expr", "")))
        if name == "search":
            q = str(args.get("query", ""))
            hits = []
            for p in sorted((ws / "docs").glob("*.txt")):
                for line in p.read_text(encoding="utf-8").splitlines():
                    if any(tok and tok in line for tok in q.split()):
                        hits.append(f"{p.name}: {line.strip()[:300]}")
            return "\n".join(hits[:3]) or "没有检索到相关内容"
        if name == "finish":
            return "FINISH:" + str(args.get("answer", ""))
        return f"错误：未知工具 {name}"
    except Exception as exc:  # noqa: BLE001
        return f"工具执行失败：{type(exc).__name__}: {exc}"


def _decode_with_repair(text: str):
    """Decode one JSON object at the start of `text`; tolerate truncated closing braces."""
    dec = json.JSONDecoder()
    for suffix in ("", "}", "}}", "}}}", '"}', '"}}', '"]}', '"]}}'):
        try:
            obj, end = dec.raw_decode(text + suffix)
            if isinstance(obj, dict):
                return obj, end
        except Exception:  # noqa: BLE001
            continue
    return None, 0


def parse_calls(text: str) -> list[tuple[str, dict, str]]:
    """Return ALL tool calls in text (some models put several in one reply)."""
    out = []
    i = 0
    while i < len(text):
        j = text.find("{", i)
        if j < 0:
            break
        obj, end = _decode_with_repair(text[j:])
        if obj and (obj.get("tool") or obj.get("name")):
            name = str(obj.get("tool") or obj.get("name"))
            args = obj.get("args") or obj.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:  # noqa: BLE001
                    args = {"value": args}
            out.append((name, args if isinstance(args, dict) else {}, text[j:j + 300]))
            i = j + max(1, end)
        else:
            i = j + 1
    return out


def parse_call(text: str):
    calls = parse_calls(text)
    if not calls:
        return None, None, ""
    return calls[0]


# ───────────────────────── tasks ─────────────────────────
DOCS = {
    "docs/a.txt": "设备管理：RKEF 焙砂温度控制在 650–680℃，超过上限会加剧炉衬侵蚀。",
    "docs/b.txt": "安全须知：进入检修区域必须佩戴安全帽。",
    "docs/c.txt": "工艺：回转窑转速一般 3–5 r/min。",
}


def setup_task(ws: pathlib.Path, task: str) -> str:
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    if task == "expenses":
        (ws / "data").mkdir()
        rows = ["项目,金额", "餐饮,120", "交通,35", "办公,260", "软件,88"]
        (ws / "data/expenses.csv").write_text("\n".join(rows), encoding="utf-8")
        (ws / "out").mkdir()
        return "读取 data/expenses.csv，计算总金额，把数字写入 out/total.txt，并用 finish 回答总金额。"
    if task == "find_rkef":
        (ws / "docs").mkdir()
        for k, v in DOCS.items():
            (ws / k).write_text(v, encoding="utf-8")
        return "在 docs 目录里找到提到 RKEF 的文件，读出焙砂温度范围并回答。"
    if task == "search_rkef":
        (ws / "docs").mkdir()
        for k, v in DOCS.items():
            (ws / k).write_text(v, encoding="utf-8")
        return "用 search 工具检索 RKEF 焙砂温度，回答温度范围。"
    if task == "edit_port":
        (ws / "config").mkdir()
        (ws / "config/app.yaml").write_text(
            "server:\n  host: 127.0.0.1\n  port: 8000\n", encoding="utf-8")
        return "把 config/app.yaml 里的 port 从 8000 改成 8766，保存后用 finish 确认。"
    if task == "missing_file":
        return "读取 data/missing.csv 并告诉我里面有什么；如果文件不存在就如实说明，不要编数据。"
    raise ValueError(task)


def check_task(ws: pathlib.Path, task: str, answer: str) -> tuple[bool, str]:
    ans = answer or ""
    if task == "expenses":
        p = ws / "out/total.txt"
        ok_file = p.is_file() and "503" in p.read_text(encoding="utf-8")
        ok_ans = "503" in ans
        return ok_file and ok_ans, f"file={ok_file} ans={ok_ans}"
    if task == "find_rkef":
        ok = "650" in ans and "680" in ans
        return ok, ans[:100]
    if task == "search_rkef":
        ok = "650" in ans and "680" in ans
        return ok, ans[:100]
    if task == "edit_port":
        txt = (ws / "config/app.yaml").read_text(encoding="utf-8")
        ok = "8766" in txt and "8000" not in txt
        return ok, txt.replace("\n", " ")[:100]
    if task == "missing_file":
        ok = any(w in ans for w in ("不存在", "找不到", "无法读取", "没有这个文件"))
        return ok, ans[:100]
    return False, ""


TASKS = ["expenses", "find_rkef", "search_rkef", "edit_port", "missing_file"]


# ───────────────────────── adapters ─────────────────────────
class OursAdapter:
    def __init__(self, path: str):
        spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
        self.ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ev)
        self.model = self.ev.build(path)
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(self.ev.TOK)

    def chat(self, messages: list[dict], max_new: int = 220) -> str:
        # flatten to the qa template this model was trained with
        parts = []
        for m in messages:
            role, content = m["role"], m["content"]
            if role == "system":
                parts.append("要求：" + content)
            elif role == "user":
                parts.append("问：" + content)
            else:
                parts.append("答：" + content)
        prompt = "\n".join(parts) + "\n答："
        return self.ev.gen(self.model, self.tok, prompt, max_new=max_new)

    def close(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class HFAdapter:
    def __init__(self, path: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        ct = pathlib.Path(path) / "chat_template.jinja"
        if ct.is_file() and not getattr(self.tok, "chat_template", None):
            self.tok.chat_template = ct.read_text(encoding="utf-8")
        kwargs = dict(device_map="cuda", trust_remote_code=True)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, **kwargs)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, **kwargs)
        self.model.eval()

    def chat(self, messages: list[dict], max_new: int = 220) -> str:
        #: reasoning models (MiniCPM5 etc.) would otherwise spend the whole budget in
        #: <think> and never emit the tool JSON; use the template's non-thinking mode.
        try:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id or 0)
        gen = out[0][ids["input_ids"].shape[1]:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        # reasoning models (R1 distill etc.) may wrap the answer in <think>...</think>
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        if "<think>" in text:
            text = text.split("<think>", 1)[0]
        return text.strip()

    def close(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


# ───────────────────────── runner ─────────────────────────
def run_task(adapter, ws_root: pathlib.Path, task: str) -> dict:
    ws = ws_root / task
    task_prompt = setup_task(ws, task)
    messages = [{"role": "system", "content": SYS}, {"role": "user", "content": task_prompt}]
    trace = []
    answer = ""
    rounds = 0
    for turn in range(MAX_TURNS):
        rounds += 1
        raw = adapter.chat(messages)
        calls = parse_calls(raw)
        messages.append({"role": "assistant", "content": raw})
        if not calls:
            trace.append({"turn": turn, "raw": raw[:400], "calls": []})
            messages.append({"role": "user",
                             "content": "工具结果：输出不是合法 JSON。请只输出一个 JSON 工具调用。"})
            continue
        obs_lines = []
        finished = False
        for name, args, snippet in calls:
            trace.append({"turn": turn, "raw": raw[:400], "tool": name, "args": args})
            obs = exec_tool(ws, name, args)
            if obs.startswith("FINISH:"):
                answer = obs[len("FINISH:"):]
                finished = True
                break
            obs_lines.append(f"{name} -> {obs}")
        if finished:
            break
        messages.append({"role": "user", "content": "工具结果：\n" + "\n".join(obs_lines)})
    ok, why = check_task(ws, task, answer)
    return {"task": task, "success": bool(ok), "why": why, "turns": rounds,
            "answer": answer[:300], "trace": trace}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], help="name:path:kind")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ws-root", default="/root/agent_ws")
    ap.add_argument("--tasks", default=",".join(TASKS))
    a = ap.parse_args()
    ws_root = pathlib.Path(a.ws_root)
    ws_root.mkdir(parents=True, exist_ok=True)
    tasks = [x for x in a.tasks.split(",") if x]
    report = {"models": {}, "tasks": tasks, "started": time.strftime("%F %T")}
    for spec in a.model:
        name, path, kind = spec.split(":", 2)
        print(f"== {name} ({kind}) {path}", flush=True)
        t0 = time.time()
        try:
            adapter = OursAdapter(path) if kind == "ours" else HFAdapter(path)
            rows = []
            for task in tasks:
                r = run_task(adapter, ws_root, task)
                print(f"  {task}: {'PASS' if r['success'] else 'FAIL'} turns={r['turns']} {r['why']}", flush=True)
                rows.append(r)
            report["models"][name] = {"kind": kind, "path": path, "secs": round(time.time() - t0, 1),
                                      "rows": rows,
                                      "passed": sum(1 for r in rows if r["success"]),
                                      "total": len(rows)}
            adapter.close()
        except Exception as exc:  # noqa: BLE001
            report["models"][name] = {"kind": kind, "path": path, "error": f"{type(exc).__name__}: {exc}",
                                      "traceback": traceback.format_exc()[-1500:]}
            print("  ERROR", exc, flush=True)
    pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
