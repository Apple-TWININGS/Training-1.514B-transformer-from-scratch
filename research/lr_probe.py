"""上全量之前先定 lr：小规模 LR 探针 —— 并把「两个口径的起始 loss」一起钉住。

**判据（本模块存在的唯一理由）**

============================  ==================================================
现象                           成因
============================  ==================================================
loss 量级 ~6.98 **且不回落**    id 空间错位（错的分词器产物 ⇒ 每个 token 都错位）
                              ——6.98 = ln(1074)，正好是「另有一套词表的随机猜」
loss **先冲高再回落**           学习率过高（暂态），回落能到基线以下
============================  ==================================================

⚠️ 这两者在本项目里**被混为一谈过**：症状都是「起始 loss 很高、曲线还在动」。
实测 2026-10-05：``lr=3e-4`` 先冲到 5.43（**高于 4.7588 基线**）再回落到 4.4606，
而 ``lr=1e-4`` 全程单调（4.73 → 4.3354）。同一条数据、同一个权重、同一台机器 ——
差别只有 lr。所以「曲线在下降」本身不是证据，**「有没有冲高过基线」才是**。

起始 loss 必须报**两个口径**：单批 16 条（4.5384）只是那 16 条的运气，
``baseline_n`` 个批次的均值（4.7588）才代表起始水平 —— 用小样本口径当基准，
会把「运气」读成「变差了」。

用法::

    python -m research.lr_probe run --init checkpoints/runs/e1e04d0216beee28.pt \\
        --data /root/autodl-tmp/sft-bulk/sft-bulk-data.json --out-json research/results/lr-probe.json
    python -m research.lr_probe from-log --log lrprobe.txt --meta probe-meta.json \\
        --out-json research/results/lr-probe.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research import posttrain as PT  # noqa: E402

#: 「id 空间错位」的量级参照。6.98 = ln(1074)，见模块 docstring。
ID_MISMATCH_LOG = 6.98
#: ``from-log`` 要解析的三行：基线、每 50 步的窗口均值、每档的收尾行。
_RE_BASE = re.compile(r"基座在 (\d+) 条随机样本上平均 loss = ([0-9.]+)（单批 16 条首步值 ([0-9.]+)）")
_RE_STEP = re.compile(r"lr=([0-9.e+-]+) step (\d+)/(\d+) 窗口均值 ([0-9.]+)\s+\(([0-9.]+) s/step\)")
_RE_TAIL = re.compile(r"lr=([0-9.e+-]+) 末 50 步均值 ([0-9.]+) 用时 (\d+)s")
_RE_THRUP = re.compile(r"batch=(\d+) (\d+) 步 用时 ([0-9.]+)s → ([0-9.]+) s/step，样本/秒 ([0-9.]+)")
_RE_OOM = re.compile(r"Tried to allocate ([0-9.]+) GiB.*?which ([0-9.]+) GiB is free.*?"
                     r"Process (\d+) has ([0-9.]+) GiB.*?this process has ([0-9.]+) GiB", re.S)


def _batches(enc, n, batch, seed):
    rng = random.Random(seed)
    for _ in range(n):
        yield [enc[rng.randrange(len(enc))] for _ in range(batch)]


def _materialise(picks, device):
    import torch

    width = max(len(i) for i, _ in picks)
    x = torch.full((len(picks), width - 1), 0, dtype=torch.long)
    y = torch.full((len(picks), width - 1), PT.IGNORE, dtype=torch.long)
    for r, (ids, plen) in enumerate(picks):
        t = torch.tensor(ids, dtype=torch.long)
        x[r, :len(ids) - 1] = t[:-1]
        y[r, :len(ids) - 1] = t[1:]
        y[r, :max(0, plen - 1)] = PT.IGNORE
    return x.to(device), y.to(device)


def measure_baseline(model, enc, *, n_batches: int, batch: int, seed: int,
                     device: str) -> dict:
    """两个口径的起始 loss：``n_batches`` 个批次的均值，与**第一个批次**的值。"""
    import torch
    import torch.nn.functional as F

    model.eval()
    total = 0.0
    first = None
    with torch.no_grad():
        for i, picks in enumerate(_batches(enc, n_batches, batch, seed)):
            x, y = _materialise(picks, device)
            with PT._autocast(device, "bf16"):
                logits, _ = model(x)
            loss = float(F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                         y.reshape(-1), ignore_index=PT.IGNORE))
            total += loss
            if i == 0:
                first = loss
    return {"n_samples": n_batches * batch, "batch": batch, "seed": seed,
            "mean_over_batches": total / n_batches, "first_batch": first,
            "text": "mean_over_batches 才是起始水平；first_batch 只是那一批的运气"}


def run_lr(model0, enc, lr: float, *, steps: int, batch: int, seed: int,
           warmup: int, device: str) -> dict:
    """从 ``model0`` 的权重拷一份，按 ``lr`` 跑 ``steps`` 步，记**逐 step 原始 loss**。"""
    import time

    import torch
    import torch.nn.functional as F

    model = type(model0)(model0.config)
    model.load_state_dict(model0.state_dict())
    model.train().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    losses = []
    t0 = time.time()
    for step, picks in enumerate(_batches(enc, steps, batch, seed)):
        for g in opt.param_groups:
            g["lr"] = PT.lr_at(step, steps, lr, warmup)
        x, y = _materialise(picks, device)
        with PT._autocast(device, "bf16"):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   y.reshape(-1), ignore_index=PT.IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    return {"lr": lr, "steps": steps, "batch": batch, "warmup": warmup,
            "wall_s": round(time.time() - t0, 1), "series": losses,
            "window50": [round(sum(losses[max(0, i - 50):i]) / len(losses[max(0, i - 50):i]), 4)
                         for i in range(50, steps + 1, 50)]}


def _verdict(arm: dict, baseline: float) -> dict:
    """由数据算出「有没有冲高过基线」——判据不靠肉眼读曲线。"""
    peak = max(arm["series"][:max(1, arm["steps"] // 4)])
    tail = sum(arm["series"][-50:]) / min(50, len(arm["series"]))
    return {"peak_in_first_quarter": round(peak, 4),
            "peak_above_baseline": peak > baseline, "final_50_mean": round(tail, 4),
            "fell_below_baseline": tail < baseline,
            "overshoot": round(peak - baseline, 4), "net_gain": round(baseline - tail, 4)}


def cmd_run(args) -> int:
    """在 GPU 上跑探针，落完整逐 step 数列（要开机器的作业，别在共享卡上随手跑）。"""
    import pathlib as _pl

    from research.qualitative import resolve_checkpoint
    from research.sample import resolve_tokenizer

    ck = resolve_checkpoint(args.init)
    model, meta = PT.load_ckpt(ck, args.device)
    bundle = resolve_tokenizer(meta)
    pairs = json.loads(_pl.Path(args.data).read_text(encoding="utf-8"))["sft"]
    enc = PT.encode_sft(pairs, bundle, args.seq_len)
    base = measure_baseline(model, enc, n_batches=args.baseline_batches,
                            batch=args.batch, seed=args.seed, device=args.device)
    print(f"  起始 loss（{base['n_samples']} 条）={base['mean_over_batches']:.4f}"
          f"  单批 {base['first_batch']:.4f}", flush=True)
    arms = []
    for lr in args.lrs:
        a = run_lr(model, enc, lr, steps=args.steps, batch=args.batch, seed=args.seed,
                   warmup=args.warmup, device=args.device)
        a["verdict"] = _verdict(a, base["mean_over_batches"])
        arms.append(a)
        print(f"  lr={lr:.0e} 末 50 步 {a['verdict']['final_50_mean']:.4f} "
              f"峰值 {a['verdict']['peak_in_first_quarter']:.4f}", flush=True)
    _write(args.out_json, {"mode": "run", "init": str(ck), "tokenizer": bundle.family,
                           "vocab_size": bundle.vocab_size, "seq_len": args.seq_len,
                           "baseline": base, "arms": arms,
                           "id_mismatch_log": ID_MISMATCH_LOG}, args)
    return 0


def cmd_from_log(args) -> int:
    """把一次**已跑过**的探针 stdout 解析成产物（数字仍由代码算出，不手抄）。"""
    text = pathlib.Path(args.log).read_text(encoding="utf-8", errors="replace")
    m = _RE_BASE.search(text)
    if not m:
        raise SystemExit(f"{args.log} 里没有基线行；格式变了？")
    baseline = {"n_samples": int(m.group(1)), "mean_over_batches": float(m.group(2)),
                "first_batch": float(m.group(3)), "batch": args.batch, "seed": args.seed,
                "text": "mean_over_batches 才是起始水平；first_batch 只是那一批的运气"}
    arms: dict[float, dict] = {}
    for lr, step, total, val, sps in _RE_STEP.findall(text):
        a = arms.setdefault(float(lr), {"lr": float(lr), "steps": int(total),
                                        "batch": args.batch, "warmup": args.warmup,
                                        "window50": [], "series": None,
                                        "s_per_step": []})
        a["window50"].append(float(val))
        a["s_per_step"].append(float(sps))
    for lr, val, secs in _RE_TAIL.findall(text):
        a = arms.setdefault(float(lr), {})
        a["final_50_mean"] = float(val)
        a["wall_s"] = int(secs)
    for a in arms.values():
        a.setdefault("final_50_mean", a.get("window50", [None])[-1])
        a["verdict"] = {"peak_window": max(a.get("window50") or [0.0]),
                        "peak_above_baseline": max(a.get("window50") or [0.0])
                        > baseline["mean_over_batches"],
                        "final_50_mean": a["final_50_mean"],
                        "fell_below_baseline": a["final_50_mean"] < baseline["mean_over_batches"]}
    thrup = [{"batch": int(b), "steps": int(s), "wall_s": float(w),
              "s_per_step": float(sp), "samples_per_s": float(sp2)}
             for b, s, w, sp, sp2 in _RE_THRUP.findall(text)]
    oom = _RE_OOM.search(text)
    payload = {"mode": "from-log", "log": pathlib.Path(args.log).name,
               "seq_len": args.seq_len, "seed": args.seed,
               "baseline": baseline, "arms": [arms[k] for k in sorted(arms)],
               "throughput": thrup, "id_mismatch_log": ID_MISMATCH_LOG,
               "series_recorded": False,
               "series_note": "这一次只打了每 50 步的窗口均值（临时脚本）；"
                              "research.lr_probe run 会落逐 step 原始数列"}
    if oom:
        payload["oom"] = {"tried_gib": float(oom.group(1)), "free_gib": float(oom.group(2)),
                          "other_pid": int(oom.group(3)), "other_gib": float(oom.group(4)),
                          "this_process_gib": float(oom.group(5))}
    _write(args.out_json, payload, args)
    return 0


def _write(out_json, payload: dict, args) -> None:
    meta = {}
    if getattr(args, "meta", None) and pathlib.Path(args.meta).is_file():
        meta = json.loads(pathlib.Path(args.meta).read_text(encoding="utf-8"))
        payload["env"] = meta
    p = pathlib.Path(out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8",
                 newline="\n")
    print(f"  → {p}")


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="SFT/CPT 上全量前的小规模 LR 探针")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("run")
    a.add_argument("--init", required=True)
    a.add_argument("--data", required=True)
    a.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-4])
    a.add_argument("--steps", type=int, default=300)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--seq-len", type=int, default=512)
    a.add_argument("--warmup", type=int, default=30)
    a.add_argument("--baseline-batches", type=int, default=60)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--meta", default=None, help="机器/torch/权重 sha 的 JSON")
    a.add_argument("--out-json", required=True)
    a.set_defaults(fn=cmd_run)

    b = sub.add_parser("from-log")
    b.add_argument("--log", required=True)
    b.add_argument("--batch", type=int, default=16)
    b.add_argument("--seq-len", type=int, default=512)
    b.add_argument("--warmup", type=int, default=30)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--meta", default=None)
    b.add_argument("--out-json", required=True)
    b.set_defaults(fn=cmd_from_log)

    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
