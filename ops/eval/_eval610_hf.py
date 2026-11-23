#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""用同一把 610 尺子测**外部 HF 模型**（判据 v5，2026-11-17）

为什么需要：`_eval610.py` 只会构造我们自己的 GPT500；外部模型（Qwen / Llama /
Hunyuan / MiniCPM / Gemma / BitNet）要走 HF 那条路，否则它们的分数只能停在旧判据上，
和新判据不可比。

口径与 `_eval610.py` 完全一致：
  提示词  `问：{q}\n答：`
  生成    greedy（temperature 0），上限取题目的 `max_tok`（≤256）
  判据    `research.bench_judge.judge_item`（v5.6）
  分卷    v3 285 + tool 125 + supp 200 = 610（trick 20 单独报，不计入）

用法：
  python ops/eval/_eval610_hf.py --model Qwen/Qwen2.5-1.5B-Instruct --name qwen25-1.5b
  python ops/eval/_eval610_hf.py --model /root/models/xxx --name xxx --out-dir /root/eval
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

# ── 兼容垫片（2026-11-18）─────────────────────────────────────────────
#: transformers 5.x 删除了 `is_torch_fx_available`，但 MiniCPM4 的自定义 modeling
#: 仍在 import 它。在加载任何模型前补一个同名函数。
try:
    import transformers.utils as _tu
    import transformers.utils.import_utils as _iu

    if not hasattr(_iu, "is_torch_fx_available"):
        def _is_torch_fx_available() -> bool:
            return True

        _iu.is_torch_fx_available = _is_torch_fx_available
        _tu.is_torch_fx_available = _is_torch_fx_available
except Exception:
    pass


ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.bench_judge import judge_item  # noqa: E402

BENCH = {
    "v3": ROOT / "docs/bench/bench300-v3.json",
    "tool": pathlib.Path("/root/autodl-tmp/bench/tool_125.json"),
    "supp": pathlib.Path("/root/autodl-tmp/bench/supp_200.json"),
    "trick": pathlib.Path("/root/autodl-tmp/bench/trick_20.json"),
}


def load_suite(path: pathlib.Path, drop_dims: tuple[str, ...] = ()) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))
    if drop_dims:
        items = [it for it in items if (it.get("dim") not in drop_dims)]
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF 名字或本地目录")
    ap.add_argument("--name", required=True, help="榜单里的名字")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/eval_hf")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help=">0 时只跑前 N 题（调试）")
    ap.add_argument("--batch", type=int, default=8, help="批量生成大小（0/1 = 逐条）")
    ap.add_argument("--no-think", action="store_true",
                    help="Qwen3 等思考模型：apply_chat_template(enable_thinking=False)")
    ap.add_argument("--bench-file", default="", help="自定义题库（如 bench_en_150.json）；给了就跑单卷")
    ap.add_argument("--suite", default="en", help="配合 --bench-file 的卷名")
    ap.add_argument("--template", default="qa", choices=["qa", "chat", "auto"],
                    help="qa=问：…\\n答：；chat=apply_chat_template；auto=有模板就用 chat")
    a = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    model.eval()
    print(f"[{time.strftime('%T')}] 载入 {a.model}（{time.time()-t0:.1f}s）", flush=True)

    outdir = pathlib.Path(a.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    if a.bench_file:
        _raw = json.loads(pathlib.Path(a.bench_file).read_text(encoding="utf-8"))
        plan = [(a.suite, _raw)]
    else:
        plan = [("v3", load_suite(BENCH["v3"], drop_dims=("agent",))),
                ("tool", load_suite(BENCH["tool"])),
                ("supp", load_suite(BENCH["supp"])),
                ("trick", load_suite(BENCH["trick"]))]

    summary, total_ok, total_n = {}, 0, 0
    for suite, items in plan:
        if a.limit:
            items = items[:a.limit]
        ok, recs = 0, []
        t1 = time.time()
        #: 2026-11-17：**批量生成**。逐条时 1.5B 在 A800 上只有 11 s/题（GPU 利用率 39%，
        #: 全是单步 Python 开销），一个模型要 112 分钟；改成 batch=8 后约 5–8 分钟。
        bs = max(1, a.batch)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        #: 2026-11-17：instruct 模型必须走 chat 模板，否则分数被压掉一半以上
        #: （021 实测 hunyuan 3/610、qwen35 74/610 都是这个原因）。
        _tpl = a.template
        if _tpl == "auto":
            _tpl = "chat" if getattr(tok, "chat_template", None) else "qa"
        if _tpl == "chat" and getattr(tok, "chat_template", None):
            def _tpl_one(it):
                msgs = [{"role": "user", "content": it.get("q") or it.get("prompt")}]
                try:
                    return tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True,
                        enable_thinking=not a.no_think)
                except TypeError:
                    return tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True)

            prompts = [_tpl_one(it) for it in items]
        else:
            prompts = [f"问：{it.get('q') or it.get('prompt')}\n答：" for it in items]
        for start in range(0, len(items), bs):
            chunk = items[start:start + bs]
            chunk_prompts = prompts[start:start + bs]
            mx = min(max(int(it.get("max_tok") or a.max_new) for it in chunk), a.max_new)
            enc = tok(chunk_prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=mx, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            new_tok = gen[:, enc["input_ids"].shape[1]:]
            for j, it in enumerate(chunk):
                ans = tok.decode(new_tok[j], skip_special_tokens=True).strip()
                try:
                    v = judge_item(it, ans)
                except Exception as exc:  # noqa: BLE001
                    v = {"ok": False, "why": f"judge error {type(exc).__name__}"}
                ok += 1 if v.get("ok") else 0
                recs.append({"qid": it.get("id") or start + j + 1, "dim": it.get("dim"),
                             "q": it.get("q") or it.get("prompt"), "text": ans,
                             "ok": bool(v.get("ok")), "why": v.get("why", "")})
            done = min(start + bs, len(items))
            if done % 80 < bs:
                print(f"  [{suite}] {done}/{len(items)} · {ok}/{done} · "
                      f"{done/(time.time()-t1):.2f} 题/s", flush=True)
        summary[suite] = {"n": len(items), "ok": ok, "rate": ok / max(1, len(items))}
        if suite != "trick":
            total_ok += ok
            total_n += len(items)
        with (outdir / f"{a.name}_610_{suite}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary["total"] = {"n": total_n, "ok": total_ok, "rate": total_ok / max(1, total_n)}
    (outdir / f"{a.name}_610.json").write_text(
        json.dumps({"name": a.name, "model": a.model, "suites": summary,
                    "judge": "v5.6", "template": _tpl}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{a.name}: {total_ok}/{total_n} = {total_ok/max(1,total_n)*100:.1f}%")
    for k, v in summary.items():
        if k != "total":
            print(f"  {k:<6}{v['ok']:>4}/{v['n']:<4}{v['rate']*100:>6.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
