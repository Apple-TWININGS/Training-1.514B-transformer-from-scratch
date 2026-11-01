"""同配置同 seed、只改 ``data.save_checkpoint_seeds`` 的 A/B：证明它不在训练路径上。

为什么必须做实测而不是读代码
----------------------------
``pilot-l-s2.yaml`` 与 ``pilot-l.yaml`` 的**唯一**差异就是这个字段（`[0]` → `[0,3,4]`），
而它进了 ``run_id``（``_RUN_ID_EXCLUDED_TOP_LEVEL`` 只排除 ``cost``）。于是「这个差异
不影响训练结果」这句话必须能被检查，否则整条加固臂的可比性只是口头保证。

读代码得到的结论是：该字段只在 ``run_one`` **训练彻底结束之后**被读到，唯一作用是
要不要 ``torch.save``。但「读代码认为它不在训练路径上」在本项目里已经被证伪过几次 ——
所以要跑一遍：同配置、同 seed，只换这个字段，逐字段比全部指标。

比对范围覆盖：``curve`` / ``curve_train``（学习率计划的效果都在里面）、
``val_bpb`` / ``best_val_bpb`` / ``train_bpb``、两边的 NLL、
``probe_bpb`` / ``probe_gaps``（探针路径也要走一遍，它同样是「训练之后」的一步）、
``tokens_seen`` / ``params`` / ``flops`` / ``gpu_hours_est``。

唯一允许不同的是 ``checkpoint``（这正是自变量）、``run_id`` 与 ``config``
（两者都由配置算出来，配置变了它们必然变 —— 那是设计，不是事故）。

用法::

    python -m research.ab_save_checkpoint --out research/results/save-checkpoint-ab.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402

#: 逐字段比对清单。**显式列出**而不是「除去几个」—— 后者会在 runner 新增字段时
#: 静默放过它（新字段恰恰最可能是「训练之后」的副作用，最需要被这次 A/B 覆盖）。
COMPARED = (
    "val_bpb", "best_val_bpb", "train_bpb", "val_nll", "train_nll", "val_ppl",
    "curve", "curve_train", "probe_bpb", "probe_gaps", "probe_curve", "probe_version",
    "tokens_seen", "params", "flops", "gpu_hours_est", "cost_cny_est", "vocab_size",
    "overfit_gap", "val_bpb_rising", "corpus_tokens", "device",
)

#: A/B 在**训练路径之外**必然不同的是这三项，理由写进产物，免得被当成不通过。
EXPECTED_DIFFERENT = {
    "checkpoint": "自变量本身：点名了就存、没点名就不存",
    "run_id": "run_id = sha1(配置 + seed)，配置里改了 save_checkpoint_seeds 必然变",
    "config": "同上：配置改了，记录下来的配置当然不同",
}

#: 探针参数压到很小，好让**探针路径也真的执行**（默认 512/32 在这个小语料上会跳过）。
TINY = {
    "model": {"n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 128},
    "train": {"steps": 12, "batch": 4, "warmup_steps": 3, "eval_every": 6},
    "data": {"corpus": "docs/reports/training_data.txt", "tokenizer": "char", "seq_len": 128,
             "eval_windows": 3, "probes": True, "probe_window": 128,
             "probe_n_per_group": 4, "probe_null_reps": 2, "probe_window_reps": 2},
    "cost": {"price_per_gpu_hour": 5.59, "assumed_tflops": 132.0},
}


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run_ab(seed: int = 0, device: str | None = None) -> dict:
    """跑两遍（不点名 / 点名该 seed），逐字段比对。"""
    from research import runner as R
    from research.runner import DEFAULTS, deep_merge

    out: dict = {"seed": seed, "device_label": device or "auto", "compared": list(COMPARED),
                 "expected_different": EXPECTED_DIFFERENT,
                 "code_sha256": {str(p.relative_to(PROJECT)): _sha(p) for p in (
                     PROJECT / "research" / "runner.py", PROJECT / "models" / "gpt.py")}}
    with tempfile.TemporaryDirectory() as td:
        saved = R.CHECKPOINT_ROOT
        R.CHECKPOINT_ROOT = pathlib.Path(td) / "ckpt"
        try:
            res = {}
            for tag, extra in (("no_save", {"save_checkpoint_seeds": []}),
                               ("save", {"save_checkpoint_seeds": [seed]})):
                cfg = deep_merge(deep_merge(DEFAULTS, TINY), {"data": extra})
                res[tag] = R.run_one(cfg, seed, device=device)
        finally:
            R.CHECKPOINT_ROOT = saved

    rows = []
    for k in COMPARED:
        a, b = res["no_save"].get(k), res["save"].get(k)
        rows.append({"field": k, "identical": a == b,
                     "no_save": _brief(a), "save": _brief(b)})
    out["fields"] = rows
    out["fields_identical"] = all(r["identical"] for r in rows)
    out["probe_ran"] = bool(res["no_save"].get("probe_bpb"))
    out["n_probe_groups"] = len(res["no_save"].get("probe_bpb") or {})
    out["checkpoint_saved_only_when_asked"] = (
        res["no_save"]["checkpoint"] is None and res["save"]["checkpoint"] is not None
    )
    out["checkpoint_path_example"] = res["save"]["checkpoint"]
    out["all_ok"] = bool(out["fields_identical"] and out["checkpoint_saved_only_when_asked"])
    return out


def _brief(v):
    """产物里只留可比对的小摘要，不要把整条 curve 抄进 JSON。"""
    if isinstance(v, (list, dict)):
        s = json.dumps(v, ensure_ascii=False, sort_keys=True)
        return s if len(s) <= 120 else f"<{type(v).__name__} len={len(v)}>"
    return v


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="save_checkpoint_seeds 的 A/B（它不在训练路径上）")
    p.add_argument("--out", default="research/results/save-checkpoint-ab.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    r = run_ab(seed=a.seed, device=a.device)
    pathlib.Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1),
                                   encoding="utf-8", newline="\n")
    bad = [x["field"] for x in r["fields"] if not x["identical"]]
    print(f"  逐字段相同: {r['fields_identical']}（比对 {len(COMPARED)} 项，不同 {bad or '无'}）")
    print(f"  探针路径跑到了: {r['probe_ran']}（{r['n_probe_groups']} 个组）")
    print(f"  只在点名时存 checkpoint: {r['checkpoint_saved_only_when_asked']}")
    print(f"  → {a.out}")
    if not r["all_ok"]:
        raise SystemExit("A/B 不通过：save_checkpoint_seeds 看起来在训练路径上，"
                         "加固臂与历史臂不可比 —— 先查清再跑那 12 个 run。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
