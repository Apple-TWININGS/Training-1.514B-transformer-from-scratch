# -*- coding: utf-8 -*-
"""推测解码冒烟：在 CPU 上跑（避免和训练抢 GPU），比较基线与推测的输出/耗时/接受率。"""
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from ops.chat.spec_decode import build_draft, greedy, load_ckpt, spec   # noqa: E402
from ops.tok.unified import get                                       # noqa: E402

CKPT = "/root/autodl-tmp/ckpt_31b_v2/latest.pt"
PROMPT = "请用一句话说明什么是内部控制。"
N_NEW = 24
K = 4
N_LAYERS = 8


def main():
    u = get()
    t0 = time.time()
    arch, vocab, sd, step = load_ckpt(CKPT)
    print(f"ckpt step {step:,} · arch {arch} · 载入 {time.time()-t0:.1f}s")

    t0 = time.time()
    target = build_draft(arch, vocab, sd, arch["n_layer"])[0]
    print(f"target 就绪（{arch['n_layer']} 层）· {time.time()-t0:.1f}s")
    t0 = time.time()
    draft, darch = build_draft(arch, vocab, sd, N_LAYERS)
    print(f"draft 就绪（{N_LAYERS} 层）· {time.time()-t0:.1f}s")

    ids = u.encode(PROMPT)
    print(f"\nprompt {len(ids)} token: {PROMPT}")

    torch.set_num_threads(16)
    out_g, tg = greedy(target, ids, N_NEW, "cpu")
    print(f"\n基线 {N_NEW} token · {tg:.2f}s · {N_NEW/tg:.2f} tok/s")
    print("  ", u.decode(out_g)[:120].replace("\n", " "))

    out_s, ts, acc, nprop, nfwd = spec(target, draft, ids, N_NEW, k=K, device="cpu")
    print(f"\n推测 {N_NEW} token · {ts:.2f}s · {N_NEW/ts:.2f} tok/s · "
          f"接受率 {100*acc:.1f}%（{nprop} 提案 · target 前向 {nfwd} 次）")
    print("  ", u.decode(out_s)[:120].replace("\n", " "))
    same = out_g == out_s
    print(f"\n输出与基线一致: {same}")
    print(f"加速比 {tg/ts:.2f}×（<1 说明 draft 太弱或 k 太大）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
