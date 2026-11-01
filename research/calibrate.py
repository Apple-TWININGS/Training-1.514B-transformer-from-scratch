"""``research/calibrate.py`` —— 实测训练吞吐，把 ``ASSUMED_TFLOPS`` 从假设换成实测。

为什么必须有这个工具
--------------------
``research/scales.py`` 里那张表是**拍的**：

    ASSUMED_TFLOPS = {"S": 30.0, "M": 45.0, "L": 55.0, ...}
    # A800 有效吞吐假设（bf16 dense 峰值 156 TFLOPS）
    # 这些是**假设**，不是实测 —— 上云第一件事应该是实测你那份实现的 tok/s。

而文档里的成本表（由 ``research/budget.py`` 生成）与论文的算力披露都以它为准。
假设值错多少，预算判断就错多少 —— 而「这个实验要不要做」正是靠预算判断的。

首次实测（2026-10-01，AutoDL A800 80GB PCIe，torch 2.11.0+cu128）::

    L 档：170,900 token/s × 771.0 MFLOPs/token = 131.8 TFLOPS
    假设 55.0  ⇒  实测是假设的 2.40 倍
    ⇒ 文档里 pilot-l 的「140 卡时 / ¥1,121」实际约 58 卡时 ≈ ¥327

为什么单次短测不能直接写进配置
------------------------------
短测（60 步、小语料、``probes=False``）会**低估固定开销、高估吞吐**。
所以本工具给出的是**候选值**：真正落配置前，要用长跑（pilot-s 的 18 个 run）
复核。工具本身不修改任何文件 —— 一个会进入论文算力披露的数字，
不该由一次 60 步的测量自动覆盖掉。

用法::

    python -m research.calibrate --tier L --steps 60 \\
        --corpus corpus/pilot-v1 --tokenizer char --vocab-pad 32000 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.flops import train_flops  # noqa: E402
from research.runner import DEFAULTS, deep_merge, run_one  # noqa: E402
from research.scales import ASSUMED_TFLOPS, SCALES  # noqa: E402
from console_utf8 import enable_utf8_output


def calibrate(
    tier: str,
    *,
    steps: int = 60,
    corpus: str = "corpus/pilot-v1",
    tokenizer: str = "char",
    vocab_pad: int | None = 32000,
    seq_len: int | None = None,
    batch: int = 32,
    device: str | None = "cuda",
    price_per_gpu_hour: float = 0.0,
) -> dict:
    """跑一小段真实配置，返回实测吞吐字典。"""
    if tier not in SCALES:
        raise ValueError(f"未知档位 {tier!r}，可选 {sorted(SCALES)}")
    scale = SCALES[tier]
    seq_len = seq_len or scale["block_size"]

    cfg = deep_merge(DEFAULTS, {
        "model": dict(scale),
        "train": {
            "steps": steps, "batch": batch, "grad_accum": 1,
            "lr": 1e-3, "warmup_steps": max(1, steps // 10),
            "eval_every": steps,
        },
        "data": {
            "corpus": corpus, "tokenizer": tokenizer, "seq_len": seq_len,
            "val_frac": 0.0, "eval_windows": 2,
            # 探针在 Python 侧逐字符算 bigram PMI，短测里会完全淹没训练耗时
            "probes": False,
            "vocab_pad": vocab_pad,
        },
        # assumed_tflops 必须是正数：run_one 会用它算 gpu_hours_est，
        # 而 gpu_hours() 对非正值直接抛 ValueError（不能填 0 图省事）。
        # 这里填该档的假设值，只为让记录里的 gpu_hours_est 仍有意义 ——
        # 本工具给出的实测值**不**取自它。
        "cost": {
            "price_per_gpu_hour": price_per_gpu_hour,
            "assumed_tflops": ASSUMED_TFLOPS.get(tier, 55.0),
        },
    })

    res = run_one(cfg, 0, device=device, verbose=True)

    tok_s = float(res["tokens_per_s"])
    n_tok = int(res["tokens_seen"])
    non_emb = int(res["params"]["non_embedding"])
    model_vocab = int(res["vocab_size"])
    fpt = train_flops(non_emb, 1, scale["n_layer"], scale["n_embd"], seq_len,
                      vocab_size=model_vocab)
    tflops = fpt * tok_s / 1e12 if tok_s else 0.0

    return {
        "tier": tier,
        "steps": steps,
        "batch": batch,
        "seq_len": seq_len,
        "vocab_pad": vocab_pad,
        "tokenizer": tokenizer,
        "corpus": corpus,
        "device": res["device"],
        "torch": None,
        "non_embedding": non_emb,
        "model_vocab_size": model_vocab,
        "flops_per_token": fpt,
        "tokens_seen": n_tok,
        "wall_s": float(res["wall_s"]),
        "tokens_per_s": tok_s,
        "measured_tflops": tflops,
        "assumed_tflops": ASSUMED_TFLOPS.get(tier),
        "ratio": (tflops / ASSUMED_TFLOPS[tier]) if ASSUMED_TFLOPS.get(tier) else None,
    }


def format_report(r: dict, *, tokens_per_run: int | None = None,
                  n_runs: int | None = None, price: float | None = None) -> str:
    out: list[str] = []
    a = out.append
    a("=" * 68)
    a(f"吞吐实测：{r['tier']} 档")
    a("=" * 68)
    a(f"设备            : {r['device']}")
    a(f"配置            : {r['steps']} 步 × batch {r['batch']} × seq {r['seq_len']}"
      f"  vocab_pad={r['vocab_pad']}")
    a(f"语料/分词器     : {r['corpus']} / {r['tokenizer']}")
    a(f"非嵌入参数      : {r['non_embedding']:,}")
    a(f"模型侧词表      : {r['model_vocab_size']:,}")
    a("")
    a(f"实测吞吐        : {r['tokens_per_s']:,.1f} token/s")
    a(f"每 token FLOPs  : {r['flops_per_token'] / 1e6:.1f} M（含输出投影 6·V·d）")
    a(f"训练墙钟        : {r['wall_s']:.1f}s（{r['tokens_seen']:,} token）")
    a("")
    a(f"有效 TFLOPS     : {r['measured_tflops']:.1f}")
    a(f"假设值          : {r['assumed_tflops']}")
    if r["ratio"]:
        a(f"实测 / 假设     : {r['ratio']:.2f}×")
        if r["ratio"] > 1.5:
            a("")
            a(f"⚠️ 假设值偏**保守** {r['ratio']:.1f} 倍 —— 成本表会高估同等倍数的花费。")
        elif r["ratio"] < 0.7:
            a("")
            a(f"⚠️ 假设值偏**乐观** —— 成本表低估了 {1 / r['ratio']:.1f} 倍。按假设值排预算会不够。")
    if tokens_per_run and n_runs:
        need = train_flops(r["non_embedding"], tokens_per_run, SCALES[r["tier"]]["n_layer"],
                           SCALES[r["tier"]]["n_embd"], r["seq_len"],
                           vocab_size=r["model_vocab_size"])
        gh = need / (r["measured_tflops"] * 1e12) / 3600 if r["measured_tflops"] else float("inf")
        a("")
        a(f"按实测外推      : 单 run {gh:.2f} 卡时 × {n_runs} = {gh * n_runs:.0f} 卡时")
        if price:
            a(f"                : ¥{gh * n_runs * price:,.0f}（按 ¥{price}/卡时）")
    a("")
    if r["measured_tflops"] < 1.0:
        # 关键护栏：CPU（或极小规模）上测出来的值不能拿来校准 ASSUMED_TFLOPS。
        # 少了这一条，一次 `--device cpu` 的误用会建议把 0 写进配置 ——
        # 而那个数字会进成本表、进论文的算力披露。
        a(f"⚠️ 实测只有 {r['measured_tflops']:.2f} TFLOPS —— 这**几乎肯定是 CPU**")
        a("   （或规模小到没有意义）的测量。ASSUMED_TFLOPS 是 **GPU 有效吞吐**，")
        a("   两者不可比。**不要拿这个数去改配置。**")
        a("   请在 GPU 机上重跑：--device cuda")
    else:
        a("⚠️ **这是短测**（步数少、小语料、probes 关）。它低估固定开销、因此倾向")
        a("   高估吞吐。落配置前请用长跑（pilot-s 的 18 个 run）复核。")
        a("")
        a("复核通过后要改两处（都在 GPU 机上做）：")
        a(f"  1. research/scales.py: ASSUMED_TFLOPS['{r['tier']}'] = {r['measured_tflops']:.1f}")
        a("  2. research/sweeps/*.yaml: cost.assumed_tflops（budget.py 读的是这里）")
        a("  然后 python -m research.budget --write 重新生成文档里的成本表")
    a("=" * 68)
    return "\n".join(out)


def from_results(
    path: Path,
    *,
    tier: str | None = None,
    price: float | None = None,
) -> dict:
    """从**真实跑完的 run** 反推有效吞吐 —— 比 60 步短测可靠得多。

    为什么值得单独做一个入口
    ------------------------
    短测（``calibrate()``）会低估固定开销、因此**高估**吞吐；
    而真实 run 的 ``wall_s`` 里**含评测与探针开销**，据此算出的吞吐偏低，
    正好是**保守**方向 —— 排预算时宁可偏保守。

    所以这里给出的数字语义要说清：它是「含评测开销的有效吞吐」，
    也就是**你实际按小时付费的那部分**，不是纯训练 kernel 的 TFLOPS。
    两个口径都打印出来，避免混用。

    每 token 的 FLOPs 用记录里的 ``flops / tokens_seen`` ——
    那是 ``run_one`` 用同一套 :func:`research.flops.train_flops` 算的，
    含输出投影 ``6·V·d``，与成本表同源。
    """
    from research.jsonl import describe_bad, read_jsonl

    rows, report = read_jsonl(path, require=("run_id", "wall_s", "tokens_seen", "flops"))
    # 与 aggregate 一致：坏行跳过但必须报到 stderr。半行往往正是被回收的那一次
    # 留下的，静默丢掉会让「少了一个 run」看起来像「本来就只有这些」。
    describe_bad(report)
    if not rows:
        raise SystemExit(f"{path} 里没有可用的 run")

    tot_tok = sum(int(r["tokens_seen"]) for r in rows)
    tot_wall = sum(float(r["wall_s"]) for r in rows)
    tot_flops = sum(float(r["flops"]) for r in rows)
    if tot_wall <= 0:
        raise SystemExit(f"{path} 的 wall_s 全为 0，无法反推吞吐")

    per_variant: dict[str, dict] = {}
    for r in rows:
        v = str(r.get("variant", "?"))
        d = per_variant.setdefault(v, {"n": 0, "tok": 0, "wall": 0.0, "flops": 0.0})
        d["n"] += 1
        d["tok"] += int(r["tokens_seen"])
        d["wall"] += float(r["wall_s"])
        d["flops"] += float(r["flops"])
    for d in per_variant.values():
        d["tokens_per_s"] = d["tok"] / d["wall"] if d["wall"] else 0.0
        d["tflops"] = d["flops"] / d["wall"] / 1e12 if d["wall"] else 0.0

    tflops = tot_flops / tot_wall / 1e12
    return {
        "source": str(path),
        "n_runs": len(rows),
        "tokens_seen": tot_tok,
        "wall_s": tot_wall,
        "flops": tot_flops,
        "flops_per_token": tot_flops / tot_tok,
        "tokens_per_s": tot_tok / tot_wall,
        "measured_tflops": tflops,
        "tier": tier,
        "assumed_tflops": ASSUMED_TFLOPS.get(tier) if tier else None,
        "ratio": (tflops / ASSUMED_TFLOPS[tier]) if tier and ASSUMED_TFLOPS.get(tier) else None,
        "per_variant": per_variant,
        "price": price,
    }


def format_results_report(r: dict) -> str:
    out: list[str] = []
    a = out.append
    a("=" * 68)
    a("从真实 run 反推吞吐")
    a("=" * 68)
    a(f"结果文件        : {r['source']}")
    a(f"run 数          : {r['n_runs']}")
    a(f"总 token        : {r['tokens_seen']:,}")
    a(f"每 token FLOPs  : {r['flops_per_token'] / 1e6:.1f} M")
    a(f"总墙钟          : {r['wall_s']:,.0f}s（{r['wall_s'] / 3600:.2f} 小时）")
    a("")
    a(f"有效吞吐        : {r['tokens_per_s']:,.1f} token/s")
    a(f"含评测开销 TFLOPS: {r['measured_tflops']:.1f}")
    if r.get("assumed_tflops"):
        a(f"假设值（{r['tier']} 档）  : {r['assumed_tflops']}")
        a(f"实测 / 假设     : {r['ratio']:.2f}×")
    a("")
    a("⚠️ 这个数**包含评测与探针开销** —— 也就是你实际按小时付费的部分。")
    a("   纯训练 kernel 的 TFLOPS 会比它更高。排预算时用这个更保守。")
    a("")
    if r.get("per_variant"):
        a("按分词器拆（等算力协议下本该基本相等；明显偏离说明有问题）：")
        a(f"  {'分词器':<22}{'run':>4}{'token/s':>14}{'TFLOPS':>10}")
        for v in sorted(r["per_variant"]):
            d = r["per_variant"][v]
            a(f"  {v:<22}{d['n']:>4}{d['tokens_per_s']:>14,.0f}{d['tflops']:>10.1f}")
    a("=" * 68)
    return "\n".join(out)


def main() -> None:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="实测训练吞吐，校准 ASSUMED_TFLOPS")
    p.add_argument("--tier", default="L", choices=sorted(SCALES))
    p.add_argument("--from-results", default=None, metavar="JSONL",
                   help="不跑短测，改为从真实结果反推吞吐（更保守、更可信）")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--corpus", default="corpus/pilot-v1")
    p.add_argument("--tokenizer", default="char")
    p.add_argument("--vocab-pad", type=int, default=32000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tokens-per-run", type=int, default=None,
                   help="外推用：单个 run 的 token 数（如 pilot-l 的 1998848000）")
    p.add_argument("--n-runs", type=int, default=None)
    p.add_argument("--price", type=float, default=0.0, help="卡时单价（元）")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    if args.from_results:
        r = from_results(Path(args.from_results), tier=args.tier, price=args.price or None)
        print()
        print(format_results_report(r))
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n已写入 {args.json_out}")
        return

    r = calibrate(
        args.tier, steps=args.steps, batch=args.batch, seq_len=args.seq_len,
        corpus=args.corpus, tokenizer=args.tokenizer, vocab_pad=args.vocab_pad,
        device=args.device, price_per_gpu_hour=args.price,
    )
    print()
    print(format_report(r, tokens_per_run=args.tokens_per_run, n_runs=args.n_runs,
                        price=args.price or None))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {args.json_out}")


if __name__ == "__main__":
    main()
