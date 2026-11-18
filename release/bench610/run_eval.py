# -*- coding: utf-8 -*-
"""一条命令复现任意 HF 模型的 610 题跑分（判据 v5.6）。

    python run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --template chat \
        --batch 8 --no-think --out answers/qwen25-1.5b.jsonl

只依赖 transformers + torch（在 `main()` 里才 import，`--help` 不需要装）。
判分调同目录 `judge.py`，不 import 训练仓库。

输出 jsonl 每行：qid / dim / q / text / ok / why（格式见 answers/README.md）。
同时打印逐维通过数；`--out` 写逐题，`--summary` 写逐维汇总（可选）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import judge_item  # noqa: E402

DEFAULT_ITEMS = HERE / "items/610.jsonl"


def load_items(path: Path, limit: int = 0):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if limit:
        rows = rows[:limit]
    return rows


def build_prompt(tok, q: str, template: str, no_think: bool) -> str:
    if template != "chat":
        return f"问：{q}\n答："
    messages = [{"role": "user", "content": q}]
    kw = {"tokenize": False, "add_generation_prompt": True}
    if no_think:
        kw["enable_thinking"] = False
    try:
        return tok.apply_chat_template(messages, **kw)
    except TypeError:
        kw.pop("enable_thinking", None)
        try:
            text = tok.apply_chat_template(messages, **kw)
        except Exception:                                       # noqa: BLE001
            text = f"问：{q}\n答："
        # 有些模板不认 enable_thinking，用软开关
        if no_think and "enable_thinking" not in kw:
            text = text.rstrip() + " /no_think"
        return text
    except Exception:                                           # noqa: BLE001
        return f"问：{q}\n答："


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="610 题尺子 · 任意 HF 模型评测（判据 v5.6；不需要我们的训练仓库）")
    ap.add_argument("--model", required=False, help="HF model id 或本地路径")
    ap.add_argument("--template", choices=["raw", "chat"], default="raw",
                    help="raw: 问：{q}\\n答：；chat: tokenizer.apply_chat_template")
    ap.add_argument("--batch", type=int, default=8, help="批量大小（默认 8；太大分数会掉）")
    ap.add_argument("--no-think", action="store_true", help="关闭 thinking（模板支持时）")
    ap.add_argument("--out", default="", help="逐题 jsonl 输出路径（默认 answers/<model>.jsonl）")
    ap.add_argument("--summary", default="", help="逐维汇总 json 输出路径（可选）")
    ap.add_argument("--items", default=str(DEFAULT_ITEMS), help="题库 jsonl（默认 items/610.jsonl）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（冒烟用）")
    ap.add_argument("--device", default="", help="cuda / cpu / mps（默认自动）")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--max-tok-cap", type=int, default=256, help="单题 max_tok 上限（默认 256）")
    args = ap.parse_args(argv)

    if not args.model:
        ap.print_help()
        return 0

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = load_items(Path(args.items), args.limit)
    if not items:
        print("!! 没读到题", file=sys.stderr)
        return 2

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dtype = {"auto": "auto", "fp16": torch.float16, "bf16": torch.bfloat16,
             "fp32": torch.float32}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map=args.device or "auto",
        trust_remote_code=args.trust_remote_code)
    model.eval()

    out_path = Path(args.out) if args.out else HERE / "answers" / (args.model.replace("/", "__") + ".jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ok_by, n_by = {}, {}
    t0 = time.time()
    with out_path.open("w", encoding="utf-8", newline="\n") as fo:
        for start in range(0, len(items), args.batch):
            chunk = items[start:start + args.batch]
            prompts = [build_prompt(tok, it["q"], args.template, args.no_think) for it in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                      max_length=4096).to(model.device)
            mt = max(1, min(max(int(it.get("max_tok") or 128) for it in chunk), args.max_tok_cap))
            with torch.no_grad():
                gen = model.generate(
                    **enc, max_new_tokens=mt, do_sample=False,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for it, ids in zip(chunk, new):
                text = tok.decode(ids, skip_special_tokens=True).strip()
                v = judge_item(it, text)
                d = it["dim"]
                n_by[d] = n_by.get(d, 0) + 1
                ok_by[d] = ok_by.get(d, 0) + (1 if v["ok"] else 0)
                fo.write(json.dumps({"qid": it["id"], "dim": d, "q": it["q"],
                                     "text": text, "ok": bool(v["ok"]),
                                     "why": v.get("why", "")}, ensure_ascii=False) + "\n")
            done = min(start + args.batch, len(items))
            print(f"\r{done}/{len(items)}  {time.time() - t0:.0f}s", end="", file=sys.stderr)
    print("", file=sys.stderr)

    summary = {"model": args.model, "template": args.template, "no_think": bool(args.no_think),
               "n": len(items), "dims": {}, "total": [sum(ok_by.values()), len(items)]}
    for d in sorted(n_by):
        summary["dims"][d] = [ok_by.get(d, 0), n_by[d]]
    summary["dim_equal_weight"] = round(
        sum(v[0] / v[1] for v in summary["dims"].values()) / len(summary["dims"]) * 100, 2)
    print(f"model={args.model}  total={summary['total'][0]}/{summary['total'][1]}"
          f"  ({summary['total'][0] / summary['total'][1] * 100:.1f}%)"
          f"  dim-avg={summary['dim_equal_weight']}")
    for d, (ok, n) in summary["dims"].items():
        print(f"  {d:12s} {ok:4d}/{n:<4d}")
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(f"answers -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
