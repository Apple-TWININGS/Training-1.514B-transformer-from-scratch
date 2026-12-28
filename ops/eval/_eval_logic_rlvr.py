# -*- coding: utf-8 -*-
"""V36 逻辑 RLVR 验证集评测（SynLogic validation + Enigmata-Eval）2026-12-29

复用 `ops/eval/_eval610.py` 的 `build`（ckpt → 模型）与 `gen`（KV-cache 贪心生成），
判定用 `ops/train/_rl_reward_logic.py` 的 `score_answer`（与 GRPO 训练同口径）。

用法（002）：
  /root/miniconda3/bin/python ops/eval/_eval_logic_rlvr.py \
      --ckpt /root/autodl-tmp/ckpt_sft_v102_full.pt \
      --val /root/autodl-tmp/quality_new_experts/logic_rlvr_eval_v36.jsonl \
      --out /root/autodl-tmp/quality_new_experts/eval_v36/logic_eval_v102.json \
      --limit 60 --max-new 256
  · --limit 0 为全量；--limit N 时先按 (source, task) 轮询交错再截断，冒烟能覆盖多任务
  · --reward-module 默认 ops/train/_rl_reward_logic.py；--prompt-template 与 GRPO 对齐
  · 由于逻辑答案常见 “0 0 0 0” 这类短 n-gram 重复，生成时把 _eval610.gen 的 ban 设为 64
    （等价于不封禁 3-gram；_eval610 默认 ban=3 会把正确网格判成重复而截断/改答）
输出：--out 的 JSON（总体/按 source/按 task/按 judge accuracy + reward），
     以及同名的 _records.jsonl（逐题 text/correct/reward/why）。
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import pathlib
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(REPO / rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _load_abs(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _interleave(rows: list[dict]) -> list[dict]:
    """按 (source, task) 轮询交错，保证 --limit 冒烟覆盖多任务。"""
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault((r.get("source"), r.get("task")), []).append(r)
    out = []
    i = 0
    while True:
        added = False
        for k in list(by):
            if i < len(by[k]):
                out.append(by[k][i])
                added = True
        if not added:
            break
        i += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", default="/root/autodl-tmp/quality_new_experts/logic_rlvr_eval_v36.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--ban", type=int, default=64, help="传给 _eval610.gen 的 ban（默认 64≈关闭）")
    ap.add_argument("--reward-module", default="ops/train/_rl_reward_logic.py")
    ap.add_argument("--prompt-template", default="问：{q}\n答：")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--device", default="", help="覆盖 EVAL_DEVICE（cuda/cpu）")
    a = ap.parse_args()

    if a.device:
        os.environ["EVAL_DEVICE"] = a.device
    from tokenizers import Tokenizer

    ev = _load("ev610", "ops/eval/_eval610.py")
    rl = _load_abs("rl_reward_logic", str(REPO / a.reward_module))
    tok = Tokenizer.from_file(a.tok)
    rows = [json.loads(l) for l in open(a.val, encoding="utf-8") if l.strip()]
    if a.limit and a.limit > 0:
        rows = _interleave(rows)[:a.limit]
    print(f"logic eval · {len(rows)} 题 · ckpt {os.path.basename(a.ckpt)} · max_new {a.max_new}", flush=True)
    model = ev.build(a.ckpt)

    t0 = time.time()
    recs = []
    counts = collections.defaultdict(lambda: [0, 0])
    sums = collections.defaultdict(lambda: [0.0, 0.0])
    for i, it in enumerate(rows, 1):
        q = it.get("q") or it.get("prompt") or ""
        prompt = a.prompt_template.format(q=q)
        mt = int(it.get("max_tokens") or a.max_new)
        text = ev.gen(model, tok, prompt, max_new=min(mt, a.max_new), ban=a.ban)
        try:
            v = rl.score_answer(it, text)
        except Exception as exc:  # noqa: BLE001
            v = {"reward": 0.0, "correct": False, "why": "score_error:" + type(exc).__name__}
        ok = bool(v.get("correct", v.get("ok", False)))
        for key in ((it.get("source"),), (it.get("task"),), (it.get("judge"),)):
            k = key[0] or "?"
            counts[k][0] += 1 if ok else 0
            counts[k][1] += 1
            sums[k][0] += float(v.get("reward", 0.0))
            sums[k][1] += 1
        recs.append({"id": it.get("id"), "task": it.get("task"), "source": it.get("source"),
                     "judge": it.get("judge"), "q": q, "gold": str(it.get("gold"))[:500],
                     "text": text, "correct": ok, "reward": v.get("reward"), "why": v.get("why", "")})
        if i % 20 == 0 or i == len(rows):
            n_ok_so_far = sum(1 for r in recs if r["correct"])
            print(f"  {i}/{len(rows)} · acc {n_ok_so_far / i:.1%} "
                  f"· {i / max(1e-6, time.time() - t0):.2f} 题/s", flush=True)

    def pack(prefix):
        out = {}
        srcs = {"source": "source", "task": "task", "judge": "judge"}
        keyf = {"source": lambda r: r.get("source"), "task": lambda r: r.get("task"),
                "judge": lambda r: r.get("judge")}[prefix]
        for r in recs:
            k = keyf(r) or "?"
            d = out.setdefault(k, {"n": 0, "ok": 0, "reward_sum": 0.0})
            d["n"] += 1
            d["ok"] += 1 if r["correct"] else 0
            d["reward_sum"] += float(r["reward"] or 0.0)
        for k, d in out.items():
            d["acc"] = d["ok"] / max(1, d["n"])
            d["reward"] = d["reward_sum"] / max(1, d["n"])
            d.pop("reward_sum", None)
        return dict(sorted(out.items()))

    n_ok = sum(1 for r in recs if r["correct"])
    result = {
        "protocol": "v36_logic_rlvr",
        "ckpt": a.ckpt, "val": a.val, "n": len(recs),
        "limit": a.limit, "max_new": a.max_new, "ban": a.ban,
        "prompt_template": a.prompt_template, "reward_module": a.reward_module,
        "correct": n_ok, "accuracy": n_ok / max(1, len(recs)),
        "mean_reward": sum(float(r["reward"] or 0) for r in recs) / max(1, len(recs)),
        "by_source": pack("source"), "by_task": pack("task"), "by_judge": pack("judge"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rec_path = str(out).replace(".json", "_records.jsonl")
    with open(rec_path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n=== V36 逻辑验证集 · {os.path.basename(a.ckpt)} ===", flush=True)
    print(f"  总体 {n_ok}/{len(recs)} = {n_ok / max(1, len(recs)):.1%} · mean reward {result['mean_reward']:.3f}", flush=True)
    for k, d in result["by_source"].items():
        print(f"  {k:<18}{d['ok']:>4}/{d['n']:<4}{d['acc']:>7.1%}", flush=True)
    print(f"  → {out}  (+ {rec_path})  · {result['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
