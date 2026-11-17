#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""算术留出集判分（2026-11-16）

198 题、六类（加/减/乘/除/多步/应用题），**精确判分**：
  · 整除题：抽答案里最后一个数字，与期望的商比对
  · 带余题：期望形如「商Y余Z」，要求答案里同时出现 Y 和 Z
  · 其它：抽答案里**最后一个数字**，与期望值比对（容差 1e-6）

用法：
  python ops/eval/_grade_arith.py --ckpt a.pt --holdout /root/autodl-tmp/sft/arith_holdout_200.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from research.pretrain500 import GPT500  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def build(ckpt: str):
    from tokenizers import Tokenizer

    ck = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"]
    for p in ("module._orig_mod.", "module.", "_orig_mod."):
        if any(str(k).startswith(p) for k in sd):
            sd = {str(k)[len(p):] if str(k).startswith(p) else str(k): v for k, v in sd.items()}
    ac = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    if isinstance(ck.get("arch"), dict):
        ac.update(ck["arch"])
        for a, b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if a in ck["arch"]:
                ac[b] = int(ck["arch"][a])
    m = GPT500(vocab=int(ck.get("vocab") or 65536), d=int(ac["d"]),
               n_layer=int(ac.get("layers")), n_head=int(ac.get("heads")),
               n_kv=int(ac.get("kv_heads")), hidden=int(ac["hidden"]),
               max_seq=4096, modern=True, tie=bool(ac.get("tie", True)))
    m.load_state_dict(sd, strict=False)
    return m.eval().cuda(), Tokenizer.from_file(TOK)


@torch.no_grad()
def gen(model, tok, prompt: str, n: int = 260, temp: float = 0.0) -> str:
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], device="cuda")
    o = model(x, None, use_cache=True)
    logits, past = o if isinstance(o, tuple) else (o, None)
    got: list[int] = []
    for _ in range(n):
        lg = logits[:, -1, :].float()
        nxt = int(lg.argmax()) if temp == 0 else int(
            torch.multinomial(torch.softmax(lg / temp, dim=-1), 1).item())
        if nxt in (1, 2):
            break
        got.append(nxt)
        o2 = model(torch.tensor([[nxt]], device="cuda"), past, use_cache=True)
        logits, past = o2 if isinstance(o2, tuple) else (o2, past)
    return tok.decode(got, skip_special_tokens=True)


def grade(ans: str, want: str) -> bool:
    if want.startswith("商"):
        m = re.search(r"商\s*(-?\d+)\s*余\s*(-?\d+)", want)
        if not m:
            return False
        q, r = m.group(1), m.group(2)
        return bool(re.search(rf"商\s*{q}\b", ans) and re.search(rf"余\s*{r}\b", ans))
    nums = NUM.findall(ans)
    if not nums:
        return False
    try:
        return abs(float(nums[-1]) - float(want)) < 1e-6
    except ValueError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--holdout", default="/root/autodl-tmp/sft/arith_holdout_200.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/eval/arith_grade.json")
    args = ap.parse_args()

    items = [json.loads(x) for x in open(args.holdout, encoding="utf-8") if x.strip()]
    print(f"留出集 {len(items)} 题")
    report = {}
    for ck in args.ckpt:
        model, tok = build(ck)
        per = {}
        ok_all = 0
        for it in items:
            ans = gen(model, tok, it["q"])
            ok = grade(ans, it["want"])
            k = it["kind"]
            per.setdefault(k, [0, 0])
            per[k][1] += 1
            per[k][0] += 1 if ok else 0
            ok_all += 1 if ok else 0
        print(f"\n=== {pathlib.Path(ck).name}: {ok_all}/{len(items)} = "
              f"{ok_all / len(items) * 100:.1f}% ===")
        for k, (o, n) in sorted(per.items()):
            print(f"  {k:<8}{o:>3}/{n:<4}{o / n * 100:>6.1f}%")
        report[pathlib.Path(ck).name] = {"total": ok_all, "n": len(items), "per_kind": per}
        del model
        torch.cuda.empty_cache()

    pathlib.Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(f"\n写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
