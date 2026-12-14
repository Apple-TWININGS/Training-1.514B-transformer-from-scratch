# -*- coding: utf-8 -*-
"""**现代架构**（GQA + RoPE + SwiGLU + tied）的 SFT：给 N336 / 之后的 1B 用。

为什么必须单独写一份：`research/posttrain.py` 只认老的 `models/gpt.py`（MHA + 绝对位置编码），
而 N336（337,694,720 参数）是 modern 栈，checkpoint 里只有 `{model, head, step, done}`、
没有 `config` —— 直接喂给 posttrain 会 `KeyError: 'config'`，架构也对不上。
（这也是 `_n336_after.py` 那个看护进程真正的坑：它在 10-19 就死了，而且即使活着也会在这里挂。）

做法：
    1. 用 arch 参数把 `GPT500` 建出来（默认就是 N336 的配置）；
    2. 把 `{model, head}` 权重装进去（键名一致，已核对）；
    3. 在 SFT 数据上**只对答案算 loss**（prompt 段 mask 掉），这是 posttrain 的老口径；
    4. 存成评测器能读的格式：`{"model", "head", "meta": {"arch": "modern", "arch_cfg": {...}}}`。

用法：
    python -m research.sft_modern --init /root/autodl-tmp/n336/N336.latest.pt \
        --sft /root/autodl-tmp/_lesson9/n336_sft.json --out /root/autodl-tmp/n336/N336S.pt \
        --steps 3000 --lr 2e-5
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from research.pretrain500 import GPT500  # noqa: E402

ARCH_DEFAULT = dict(d=1024, layers=24, heads=16, kv_heads=4, hidden=2816, tie=True,
                    vocab=65536, arch="modern")


def load_arch(ck_path: str) -> dict:
    """arch 参数从哪来：优先 ckpt 同目录的 `*.done.json`，否则用 N336 的默认值。

    ⚠️ 命名有好几种：`N336.done.json` / `M500L.done.json` / 也可能叫 `<stem>.done.json`，
    所以除了精确匹配，还要按"去掉 .latest/.best 后的 tag"去同目录找 —— 否则会拿默认的
    1024/2816 去建模型，加载 M500L（1280/3456/26 层）时直接 size mismatch。
    """
    p = pathlib.Path(ck_path)
    tag = p.stem
    for suffix in (".latest", ".best"):
        if tag.endswith(suffix):
            tag = tag[: -len(suffix)]
    cands = [p.with_suffix(".done.json"), p.parent / f"{p.stem}.done.json",
             p.parent / f"{tag}.done.json"]
    cands += sorted(p.parent.glob(f"{tag}*.done.json"))
    for cand in cands:
        if cand.is_file():
            d = json.loads(cand.read_text(encoding="utf-8"))
            return {"d": d["d"], "layers": d["layers"], "heads": d["heads"],
                    "kv_heads": d["kv_heads"], "hidden": d["hidden"], "tie": bool(d["tie"]),
                    "vocab": 65536, "arch": d.get("arch") or "modern"}
    return dict(ARCH_DEFAULT)


def build(arch: dict, max_seq: int) -> GPT500:
    modern = arch.get("arch", "modern") != "legacy"
    return GPT500(vocab=arch["vocab"], d=arch["d"], n_layer=arch["layers"],
                  n_head=arch["heads"], n_kv=arch["kv_heads"], hidden=arch["hidden"],
                  max_seq=max_seq, modern=modern, tie=arch["tie"])


def make_batches(samples: list[dict], bundle, seq: int, batch: int, steps: int, rng):
    """把 (prompt, answer) 拼成定长样本，返回 (x, y, mask)。"""
    pool = []
    for s in samples:
        pid = bundle.encode(s["prompt"])
        aid = bundle.encode(s["answer"]) + [bundle.eos_id]
        if len(aid) > seq - 8:
            aid = aid[: seq - 8]
        if len(pid) > seq - len(aid) - 2:
            pid = pid[-(seq - len(aid) - 2):]
        ids = pid + aid
        if len(ids) < 16:
            continue
        pool.append((ids, len(pid)))
    if not pool:
        raise SystemExit("✗ SFT 数据为空")
    for _ in range(steps):
        xs, ys, ms = [], [], []
        for _ in range(batch):
            ids, cut = pool[rng.randrange(len(pool))]
            pad = seq - len(ids) + 1
            x = ids + [bundle.eos_id] * pad
            x = x[: seq + 1]
            xs.append(x[:-1])
            ys.append(x[1:])
            m = [0] * len(xs[-1])
            for i in range(len(xs[-1])):
                #: 只对答案段（含 EOS）算 loss：位置 i 预测第 i+1 个 token
                if i + 1 >= cut:
                    m[i] = 1
            ms.append(m)
        yield (torch.tensor(xs), torch.tensor(ys), torch.tensor(ms))


def main() -> int:
    from console_utf8 import enable_utf8_output
    enable_utf8_output()
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--arch", choices=["auto", "modern", "legacy"], default="auto",
                    help="auto=读 done.json；legacy=M500L 这种带 wpe 的老栈")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = __import__("random").Random(a.seed)
    from research import tok65k  # noqa: PLC0415

    arch = load_arch(a.init)
    if a.arch != "auto":
        arch["arch"] = a.arch
    print("arch:", arch)
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    #: ⭐ 如果起点是我们自己 SFT 出来的 ckpt（如 M500L_S8.pt），它的 meta 里**存了 arch_cfg**，
    #: 直接用它 —— 否则 `load_arch` 会按文件名找 done.json（`M500L_S8.done.json` 不存在），
    #: 掉回 N336 的默认 1024/2816，然后 size mismatch。
    _meta_cfg = (ck.get("meta") or {}).get("arch_cfg")
    if _meta_cfg:
        arch.update({k: _meta_cfg[k] for k in ("d", "layers", "heads", "kv_heads", "hidden", "tie", "vocab")
                     if k in _meta_cfg})
        arch["arch"] = (ck.get("meta") or {}).get("arch") or arch.get("arch", "modern")
    #: ⚠️ 老栈（legacy）有 `wpe`（绝对位置嵌入），它的行数由**预训练时的序列长度**决定
    #: （M500L 是 4096），跟这里 SFT 用的 seq（512）不是一回事。按 wpe 实际行数建模型，
    #: 否则 `load_state_dict` 直接报 size mismatch。训练时仍按 a.seq 切样本。
    _wpe = ck["model"].get("wpe.weight")
    max_pos = int(_wpe.shape[0]) if _wpe is not None else a.seq
    model = build(arch, max_seq=max(max_pos, a.seq))
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if missing:
        print(f"⚠️ 缺键 {len(missing)}（例：{missing[:3]}）")
    if unexpected:
        print(f"⚠️ 多键 {len(unexpected)}（例：{unexpected[:3]}）")
    eos = 1
    bundle = tok65k.load(eos_id=eos)

    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))

    samples = json.loads(pathlib.Path(a.sft).read_text(encoding="utf-8"))["sft"]
    print(f"SFT {len(samples)} 条 · steps {a.steps} · batch {a.batch} · seq {a.seq} · lr {a.lr}")
    t0, run = time.time(), []
    for step, (x, y, m) in enumerate(make_batches(samples, bundle, a.seq, a.batch, a.steps, rng)):
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        loss = (loss * m.reshape(-1)).sum() / m.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run.append(loss.item())
        if (step + 1) % a.log_every == 0:
            el = time.time() - t0
            print(f"  step {step+1}/{a.steps} · loss {sum(run)/len(run):.4f} · "
                  f"{el/(step+1):.2f}s/step · eos {eos}", flush=True)
            run = []

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "head": None,
                "meta": {"arch": arch.get("arch", "modern"), "arch_cfg": arch,
                         "posttrain": {"eos_id": eos, "sft_samples": len(samples),
                                       "steps": a.steps, "lr": a.lr, "seq": a.seq},
                         "tokenizer": "tok65k"}}, out)
    print(f"→ {out}  {out.stat().st_size/1e6:.0f} MB · 用时 {(time.time()-t0)/60:.1f} 分")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
