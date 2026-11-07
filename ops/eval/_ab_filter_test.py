# -*- coding: utf-8 -*-
"""决定性对照：同一份权重，在「原始数据里含长重复的块」vs「过滤后的块」上算 teacher-forced loss。

为什么这个比"等两个 profile 同窗口"更硬：
  · 同一份权重、同一时刻 —— 排除步数与学习率的影响
  · 唯一差异就是**数据是否含块内长重复**
  · 不需要任何训练，纯前向，约 1 分钟

局限（必须写进结论）：
  当前权重已在过滤后数据上训了约 2000 步，所以对过滤数据略有适应，
  这会让对比**偏向过滤数据**（loss 更低）。因此若结果仍是"病理块 loss 显著更低"，
  说明真实差距比测出来的还要大。
"""
import argparse

import numpy as np
import torch

import sys
sys.path.insert(0, "/root/repo")

NEW = "/root/autodl-tmp/corpus-v21/megamath"          # 过滤后
OLD = "/root/autodl-tmp/new4/megamath_bins"           # 原始（含重复）
K, W, KW = 64, 4, 16
MUL = np.uint64(1099511628211)


def longest_repeat(a: np.ndarray) -> int:
    """块内最长连续重复（用 64-gram 哈希找候选，再延伸）。"""
    m = len(a) // W
    if m < KW:
        return 0
    w = a[:m * W].reshape(m, W).astype(np.uint64)
    packed = (w[:, 0] | (w[:, 1] << 16) | (w[:, 2] << 32) | (w[:, 3] << 48)).ravel()
    n = m - KW + 1
    h = np.zeros(n, dtype=np.uint64)
    for j in range(KW):
        h *= MUL
        h += packed[j:j + n]
    order = np.argsort(h, kind="stable")
    hs, ps = h[order], order.astype(np.int64) * W
    same = hs[1:] == hs[:-1]
    gap = np.diff(ps)
    sel = same & (gap > 0)
    P, Q = ps[:-1][sel], ps[1:][sel]
    if not len(P):
        return 0
    idx = np.arange(K, dtype=np.int64)
    ok = (a[P[:, None] + idx] == a[Q[:, None] + idx]).all(axis=1)
    best = 0
    for p, q in zip(P[ok].tolist(), Q[ok].tolist()):
        L = K
        lim = min(q, len(a) - q)
        while L < lim and a[p + L] == a[q + L]:
            L += 1
        best = max(best, L)
    return best


def sample_blocks(d, n, block, seed, want_repeat):
    import random
    shards = sorted(x for x in __import__("pathlib").Path(d).glob("*.bin")
                    if x.stat().st_size > block * 2 + 4)
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 400:
        tries += 1
        sh = rng.choice(shards)
        sz = sh.stat().st_size // 2
        off = rng.randrange(0, sz - block - 1)
        mm = np.memmap(sh, dtype=np.uint16, mode="r")
        a = np.asarray(mm[off:off + block], dtype=np.int64)
        del mm
        a = a[(a != 0) & (a != 1)]
        if len(a) < block // 2:
            continue
        L = longest_repeat(a)
        if want_repeat and L < 100:
            continue
        if (not want_repeat) and L > 64:
            continue
        out.append(a)
    return out


@torch.no_grad()
def loss_of(m, a, device):
    x = torch.tensor(a[:-1], dtype=torch.long, device=device)[None, :]
    y = torch.tensor(a[1:], dtype=torch.long, device=device)[None, :]
    logits, _ = m(x, None)
    return float(torch.nn.functional.cross_entropy(
        logits[0].float(), y[0], reduction="mean"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_31b_v2/latest.pt")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--block", type=int, default=2048)
    ap.add_argument("--cap-gb", type=float, default=10.0)
    a = ap.parse_args()

    from research.pretrain500 import GPT500, wrap_cached
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    sd = {k.split("module.")[-1].split("_orig_mod.")[-1]: v for k, v in ck["model"].items()}
    model = GPT500(vocab=ck["vocab"], modern=True, tie=True, **ck["arch"])
    model.load_state_dict(sd, strict=True)
    model.eval()
    torch.cuda.set_per_process_memory_fraction(min(0.99, a.cap_gb / 81.92))
    m = wrap_cached(model.to("cuda"))
    print("权重 step = %d · cap %.0f GB" % (ck.get("step", -1), a.cap_gb), flush=True)

    bad = sample_blocks(OLD, a.n, a.block, 11, want_repeat=True)
    good = sample_blocks(NEW, a.n, a.block, 11, want_repeat=False)
    print("抽到：原始含长重复块 %d 个 · 过滤后无长重复块 %d 个" % (len(bad), len(good)), flush=True)

    def run(name, blocks):
        v = [loss_of(m, b, "cuda") for b in blocks]
        print("  %-18s n=%d 均值 %.3f · 中位 %.3f · 区间 %.2f-%.2f"
              % (name, len(v), np.mean(v), np.median(v), min(v), max(v)), flush=True)
        return v

    lb = run("原始(含长重复)", bad)
    lg = run("过滤后(无长重复)", good)
    print("\n差值：过滤后 - 原始 = %+.3f（= 每 token 多 %.2f nat）"
          % (np.mean(lg) - np.mean(lb), np.mean(lg) - np.mean(lb)))


if __name__ == "__main__":
    main()
