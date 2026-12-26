# -*- coding: utf-8 -*-
"""跑 **工具调用难度梯子**：我们的 GPT500 ckpt 和 HF 模型（阿里/混元）都支持。

评分（逐级）：
    · 单调用题：解析出 JSON，工具名对不对 + 每个期望参数是否命中（关键词包含即可）；
    · 双调用题：输出里出现的 JSON 对象按序匹配，两步都对才满分；
    · `none` 题：必须显式 `{"tool": "none"}`。
输出每条的结果，便于人工检查"完成质量"。

用法（在 GPU 机上）：
    python ops/_tool_ladder_run.py --bench docs/bench/tool_ladder.json \
        --ckpt <HOME>/.../M500L_S11.pt --tag M500L_S11 --out <HOME>/.../_lesson9/ladder_S11.jsonl
    python ops/_tool_ladder_run.py --hf <HOME>/_hf_models/qwen08base --tag qwen08base ...
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))


def load_ours(ckpt: str):
    import torch
    from research.pretrain500 import GPT500
    from research import tok65k
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ac = ck["meta"]["arch_cfg"]
    wpe = (ck.get("model") or {}).get("wpe.weight")
    max_pos = int(wpe.shape[0]) if wpe is not None else 4096
    m = GPT500(vocab=ac["vocab"], d=ac["d"], n_layer=ac["layers"], n_head=ac["heads"],
               n_kv=ac["kv_heads"], hidden=ac["hidden"], max_seq=max_pos,
               modern=(ck["meta"]["arch"] != "legacy"), tie=ac["tie"])
    m.load_state_dict(ck["model"], strict=False)
    m.eval()
    b = tok65k.load(ck["tokenizer"] if isinstance(ck.get("tokenizer"), str) else None,
                    eos_id=int((ck["meta"].get("posttrain") or {}).get("eos_id") or 1))
    return m, b


def load_hf(path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", trust_remote_code=True)
    model.eval()
    return model, tok


def gen_ours(model, bundle, prompt: str, n: int, device: str) -> str:
    import torch
    ids = bundle.encode(prompt)
    with torch.no_grad():
        for _ in range(n):
            out = model(torch.tensor([ids], device=device))
            out = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
            nxt = int(out.argmax(-1))
            if nxt == bundle.eos_id:
                break
            ids.append(nxt)
    return bundle.decode(ids[len(bundle.encode(prompt)):])


def gen_hf(model, tok, prompt: str, n: int, device: str) -> str:
    import torch
    msgs = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:                                  # noqa: BLE001
        text = prompt
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=n, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def parse_calls(text: str) -> list[dict]:
    """从输出里抽出所有**嵌套合法**的 JSON 对象（args 里还有一层花括号）。

    第一版用的是 `\{[^{}]*\}`，遇到 {"args": {"city": "北京"}} 一个都匹配不到，
    于是全部判 0 —— 这是评测脚本的锅，不是模型的锅。
    """
    calls, i, n = [], 0, len(text)
    while i < n:
        if text[i] == "{":
            depth, j = 0, i
            in_str, esc = False, False
            while j < n:
                ch = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if depth == 0 and j < n:
                try:
                    obj = json.loads(text[i:j + 1])
                    if isinstance(obj, dict) and "tool" in obj:
                        calls.append(obj)
                except Exception:                      # noqa: BLE001
                    pass
                i = j + 1
                continue
        i += 1
    return calls


def score(it: dict, text: str) -> tuple[bool, str]:
    calls = parse_calls(text)
    exp = it["expect"]
    if not calls:
        return False, "没有解析出 JSON 调用"
    got = calls[0]
    if exp[0]["tool"] == "none":
        ok = str(got.get("tool", "")).lower() == "none"
        return ok, "" if ok else f"应返回 none，实际 {got.get('tool')}"
    if str(got.get("tool")) != exp[0]["tool"]:
        return False, f"工具选错：期望 {exp[0]['tool']}，实际 {got.get('tool')}"
    args = got.get("args") or {}
    misses = []
    for k, vals in exp[0]["args"].items():
        v = str(args.get(k, ""))
        if not any(str(x) in v for x in (vals if isinstance(vals, list) else [vals])):
            misses.append(k)
    if misses:
        return False, "参数缺：" + ",".join(misses)
    if len(exp) > 1:
        if len(calls) < 2:
            return False, "只调了一步（期望两步）"
        second = calls[1]
        if str(second.get("tool")) != exp[1]["tool"]:
            return False, f"第二步工具应为 {exp[1]['tool']}"
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="docs/bench/tool_ladder.json")
    ap.add_argument("--ckpt")
    ap.add_argument("--hf")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    items = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    if a.ckpt:
        model, bundle = load_ours(a.ckpt)
        model.to(a.device)
    else:
        model, bundle = load_hf(a.hf)
        model.to(a.device)

    rows, t0 = [], time.time()
    for it in items:
        #: 我们的 GPT500 臂训练格式是 `问：…\n答：`；直接喂裸题面模型会立刻 EOS（输出空）。
        prompt = f"问：{it['q']}\n答：" if a.ckpt else it["q"]
        try:
            text = (gen_ours(model, bundle, prompt, a.n, a.device) if a.ckpt
                    else gen_hf(model, bundle, prompt, a.n, a.device))
        except Exception as exc:                       # noqa: BLE001
            text = f"(err {type(exc).__name__})"
        ok, why = score(it, text)
        rows.append({"qid": it["id"], "difficulty": it["difficulty"], "ok": ok,
                     "why": why, "text": text.strip()[:400]})
    pathlib.Path(a.out).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    import collections
    c = collections.Counter((r["difficulty"], r["ok"]) for r in rows)
    print(f"{a.tag}: " + " · ".join(f"{d} {c[(d, True)]}/{c[(d, True)]+c[(d, False)]}"
                                    for d in ("易", "中", "难"))
          + f" · {time.time()-t0:.0f}s → {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
