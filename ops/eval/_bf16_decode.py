"""整模型 bf16 能不能救 CPU 解码：单层 GEMV 上 bf16 比 fp32 快 1.6-1.7×，但整模型
之前测出来「bf16 = 111.0 ms vs fp32 117.4 ms，只有 5%」。差别要么来自 attention 的
CPU flash 路径不认 bf16，要么来自当时还是「平衡」电源方案。现在电源已切高性能
（`powercfg /setactive SCHEME_MIN`，2026-10-30 03:40），重测一次。

判据：**逐 token 必须一致**（bf16 只该影响末位，不该改 argmax），否则不能当默认。
跑法::

    python ops/eval/_bf16_decode.py --ckpt checkpoints/m500l/M500L_S16.pt --steps 24
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

PROJECT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import torch  # noqa: E402

from ops.chat.webchat import _load  # noqa: E402  页面用的同一套加载逻辑
from research.pretrain500 import wrap_cached  # noqa: E402

PROMPT = "问：茶我喝了，酒也干了。回炉就不必了，带着你那 500M 的骨气，在群里好好活下去。\n答："


def decode(model, ids, steps: int, bf16: bool, eos: int):
    """贪心解码：返回 (token 列表, 秒)。bf16 时权重与输入都换 dtype。"""
    # `Cached500.to()` 走 __getattr__ 会返回**底层** nn.Module（丢掉 wrapper），
    # 所以转完 dtype 必须重新套一层，否则 forward 只回 logits、解包就炸。
    m = wrap_cached(model.to(torch.bfloat16)) if bf16 else model
    dtype = torch.bfloat16 if bf16 else torch.float32
    x = torch.tensor([ids], dtype=torch.long)
    past, out = None, []
    t0 = time.perf_counter()
    with torch.no_grad():
        cur = x
        for _ in range(steps):
            logits, past = m(cur, past)
            nxt = int(logits[0, -1].argmax())
            out.append(nxt)
            if nxt == eos:
                break
            cur = x.new_tensor([[nxt]])
    dt = time.perf_counter() - t0
    if bf16:                       # 还原，免得影响下一次测量
        model.to(torch.float32)
    return out, dt


def main() -> int:
    ap = argparse.ArgumentParser(description="整模型 bf16 vs fp32 解码对比")
    #: `_load` 要的是页面里的臂名（不是权重路径），它自己按 MODELS/_PATH_FIX 找文件
    ap.add_argument("--arm", default="M500L_S16")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="docs/evidence-20261030/bf16_decode.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    model, bundle, eos = _load(a.arm)   # 三元组：(模型, 分词器, eos_id)
    model = wrap_cached(model)          # 幂等：确保走 KV cache，否则比的是无 cache 口径
    # bundle.encode() 给的是 tokenizers.Encoding（有 .ids），不是 list
    enc = bundle.encode(PROMPT)
    ids = list(getattr(enc, "ids", enc))

    res = {}
    for name, flag in (("fp32", False), ("bf16", True)):
        toks, dt = decode(model, ids, a.steps, flag, eos)
        res[name] = {"tokens": toks, "n": len(toks), "seconds": round(dt, 3),
                     "ms_per_tok": round(dt / max(1, len(toks)) * 1000, 1)}
        time.sleep(0.5)
    res["identical"] = res["fp32"]["tokens"] == res["bf16"]["tokens"]
    res["speedup"] = round(res["fp32"]["ms_per_tok"] / res["bf16"]["ms_per_tok"], 2)
    out = PROJECT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("逐 token 相同" if res["identical"] else "❌ 输出变了，不能当默认")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
