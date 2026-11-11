# -*- coding: utf-8 -*-
"""draft 强度扫描：截断层数 × k → 接受率与相对速度。

结论要点：接受率随层数上升，但 draft 单步成本也线性上升；
只有当「target 很大 + draft 很小」时，推测解码才净赚。我们用 1.5B 自身截断，先量出曲线。
"""
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from ops.chat.spec_decode import build_draft, greedy, load_ckpt, spec   # noqa: E402
from ops.tok.unified import get                                       # noqa: E402

CKPT = "/root/autodl-tmp/ckpt_31b_v2/latest.pt"
PROMPTS = ["请用一句话说明什么是内部控制。", "写一句关于合同违约责任的说明。"]
N_NEW = 16


def main():
    u = get()
    torch.set_num_threads(16)
    arch, vocab, sd, step = load_ckpt(CKPT)
    target = build_draft(arch, vocab, sd, arch["n_layer"])[0]
    print(f"target {arch['n_layer']} 层 · ckpt step {step:,}")

    base = {}
    for p in PROMPTS:
        ids = u.encode(p)
        out, sec = greedy(target, ids, N_NEW, "cpu")
        base[p] = (out, sec)
        print(f"基线 {sec:.2f}s · {N_NEW/sec:.2f} tok/s")

    print(f"\n{'层数':>4} {'k':>3} {'接受率':>7} {'耗时':>7} {'加速比':>7} {'一致':>5}")
    for n in (4, 8, 14, 20):
        t0 = time.time()
        draft, _ = build_draft(arch, vocab, sd, n)
        for k in (2, 4):
            accs, secs, ok = [], [], True
            for p in PROMPTS:
                ids = u.encode(p)
                out_s, sec, acc, nprop, nfwd = spec(target, draft, ids, N_NEW, k=k, device="cpu")
                accs.append(acc)
                secs.append(sec)
                ok = ok and (out_s == base[p][0])
            a = sum(accs) / len(accs)
            s = sum(secs) / len(secs)
            bs = sum(v[1] for v in base.values()) / len(base)
            print(f"{n:>4} {k:>3} {100*a:6.1f}% {s:6.2f}s {bs/s:6.2f}× {'✓' if ok else '✗':>5}")
        del draft


if __name__ == "__main__":
    main()
