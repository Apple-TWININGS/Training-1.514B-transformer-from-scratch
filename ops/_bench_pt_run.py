# -*- coding: utf-8 -*-
"""给**任意一个 .pt 权重**跑整把尺子（不需要网页服务、不需要 CUDA）。

为什么单独写一份：`ops/_bench_local_run.py` 走的是 `webchat`（那是页面用的、带 63 条臂的
索引）；补课在**老盒子**上做，那边只有仓库代码和权重，没有 `webchat.py`。这里只依赖
`models.gpt` + `research.sample` + 仓库里的尺子 JSON，本机和盒子都能跑。

口径与网页/盒子上的跑分**完全一致**：贪心（temp 0 · seed 1）、硬禁 3-gram（只禁已生成 token）、
遇 EOS 停、上限 256 token。

用法：
    python ops/_bench_pt_run.py --ckpt /path/sftXL-L1.pt --out L1.jsonl [--n 256] [--qids 1,2,3]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))


def load_ckpt(path: str):
    from research.sample import resolve_tokenizer  # noqa: PLC0415
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck.get("meta") or {}

    #: 现代栈（GQA + RoPE + SwiGLU + tied）的权重要用 GPT500 装；老栈走 models.gpt。
    #: 判据是 ckpt 里的 meta.arch —— 由 `research/sft_modern.py` 写出。
    #: legacy 也是 GPT500（只是 modern=False，带 wpe），别掉进最下面"老 models.gpt"的分支
    if meta.get("arch") in ("modern", "legacy"):
        _wpe = ck["model"].get("wpe.weight")
        _wpe_rows = int(_wpe.shape[0]) if _wpe is not None else 4096
        from research.pretrain500 import GPT500  # noqa: PLC0415
        ac = meta["arch_cfg"]
        model = GPT500(vocab=ac["vocab"], d=ac["d"], n_layer=ac["layers"],
                       n_head=ac["heads"], n_kv=ac["kv_heads"], hidden=ac["hidden"],
                       max_seq=_wpe_rows if ac.get('arch') == 'legacy' else 4096,
                       modern=ac.get("arch") != "legacy", tie=ac["tie"])
        model.load_state_dict(ck["model"], strict=False)
        model.eval()
        from research import tok65k  # noqa: PLC0415
        bundle = tok65k.load(eos_id=int((meta.get("posttrain") or {}).get("eos_id") or 1))
        eos = int((meta.get("posttrain") or {}).get("eos_id") or bundle.vocab_size)
        return model, bundle, eos

    from models.gpt import GPT, GPTConfig  # noqa: PLC0415
    cfg = ck["config"]
    cfg = GPTConfig(**cfg) if isinstance(cfg, dict) else cfg
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    bundle = resolve_tokenizer(meta)
    eos = int((meta.get("posttrain") or {}).get("eos_id") or bundle.vocab_size)
    return model, bundle, eos


def gen(model, bundle, prompt: str, n: int, no_repeat: int = 3,
        temp: float = 0.0, rep_penalty: float = 1.0, seed: int = 1) -> dict:
    """生成：默认贪心 + 硬禁 n-gram；`temp>0` 时走网页同款温度采样 + 重复惩罚。

    用户 2026-10-31 实测：网页（temp 0.8–1.0、rp 1.15–1.3）的回答明显比跑分里流畅，
    因为跑分一直是**贪心**——小模型贪心很容易陷入复读或跑偏。要评估"用起来怎么样"，
    必须能复现网页那套采样参数。
    """
    dev = next(model.parameters()).device
    ids = bundle.encode(prompt)
    x = torch.tensor([ids], device=dev)
    out, why = [], "full"
    counts: dict[int, int] = {}
    if temp > 0:
        torch.manual_seed(seed)
    with torch.no_grad():
        for _ in range(n):
            logits_out = model(x)
            #: GPT500 直接返回张量；老 GPT 返回元组 —— 两种都兼容。
            #: ⚠️ 变量名不能复用 `out`（那是 token 列表），上一版就是在这里撞了名、缩进也错了。
            logits = (logits_out[0] if isinstance(logits_out, tuple) else logits_out)[:, -1, :].float()
            if no_repeat and len(out) >= no_repeat:
                tail = tuple(out[-(no_repeat - 1):])
                for i in range(len(out) - no_repeat + 1):
                    if tuple(out[i:i + no_repeat - 1]) == tail:
                        logits[0, out[i + no_repeat - 1]] = float("-inf")
            #: 重复惩罚（HF 口径）：出现过的 token，正 logit 除以系数、负的乘以系数
            if rep_penalty and rep_penalty != 1.0 and counts:
                for tok_id in counts:
                    v = logits[0, tok_id]
                    logits[0, tok_id] = v / rep_penalty if v > 0 else v * rep_penalty
            if temp > 0:
                probs = torch.softmax(logits[0] / temp, dim=-1)
                nxt = int(torch.multinomial(probs, 1))
            else:
                nxt = int(logits.argmax(-1))
            out.append(nxt)
            counts[nxt] = counts.get(nxt, 0) + 1
            x = torch.cat([x, torch.tensor([[nxt]], device=dev)], dim=1)
            if nxt == gen.eos:
                out.pop()
                why = "eos"
                break
    return {"text": bundle.decode(out), "n_tokens": len(out), "stop_why": why}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", default=str(R / "docs" / "bench" / "bench200.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="0 = 用题面 max_tok（默认，和盒子上一致）")
    ap.add_argument("--qids", default="")
    ap.add_argument("--no-repeat", type=int, default=3)
    ap.add_argument("--device", default="cpu", help="cuda / cpu（盒子上用 cuda 快 20 倍）")
    ap.add_argument("--temp", type=float, default=0.0, help="0=贪心；网页实测 0.8–1.0")
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="网页实测 1.15–1.3")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    items = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    if a.qids:
        want = {int(x) for x in a.qids.split(",") if x.strip()}
        items = [it for it in items if it["id"] in want]

    model, bundle, eos = load_ckpt(a.ckpt)
    if a.device.startswith("cuda"):
        model = model.to(a.device)
    gen.eos = eos
    name = pathlib.Path(a.ckpt).stem
    n_params = (model.num_params() if hasattr(model, "num_params")
                else sum(p.numel() for p in model.parameters()))
    print(f"{name}: 参数 {n_params:,} · vocab {bundle.vocab_size} · eos {eos} · {len(items)} 题", flush=True)

    out = pathlib.Path(a.out)
    done: set[int] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["qid"])
                except Exception:                       # noqa: BLE001
                    pass
        if done:
            print(f"  续跑：已有 {len(done)} 题", flush=True)
            items = [it for it in items if it["id"] not in done]
    t0 = time.time()
    for k, it in enumerate(items, 1):
        prompt = "问：" + it["q"] + "\n答："
        cap = int(a.n or it.get("max_tok") or 64)
        r = gen(model, bundle, prompt, cap, a.no_repeat,
                temp=a.temp, rep_penalty=a.rep_penalty, seed=a.seed)
        rec = {"model": name, "qid": it["id"], "dim": it["dim"], "cls": it["cls"],
               "q": it["q"], "text": r["text"], "max_tok": cap,
               "no_repeat": a.no_repeat, "temp": a.temp, "rep_penalty": a.rep_penalty,
               "tpl": "qa", "prompt_exact": prompt,
               "n_tokens": r["n_tokens"], "stop_why": r["stop_why"]}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if k % 50 == 0:
            print(f"  {k}/{len(items)} · {(time.time() - t0) / k:.2f}s/题", flush=True)
    print(f"→ {out} · 用时 {(time.time() - t0) / 60:.1f} 分", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
