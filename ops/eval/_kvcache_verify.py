"""验证 KV cache 实现：正确性（逐 token 相同）+ 速度提升。

两项检查
--------
① 正确性：同一 prompt、贪心解码 64 token，有 cache 与无 cache 的输出 token **必须完全一致**。
   不一致说明 cache 的 mask/位置编码/RoPE 偏移写错了（这类 bug 极难在生成质量上发现）。
② 速度：分别计时，算出加速比。CPU 上应该接近 O(T) vs O(T²) 的差距。
"""
from __future__ import annotations

import pathlib
import sys
import time

import torch

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))
from research.pretrain500 import GPT500  # noqa: E402

CKPT = None
for c in (pathlib.Path(r"E:\模型权重备份\_sft250m\sft250m-r22L.pt"),
          REPO / "checkpoints" / "_sft250m" / "sft250m-r22L.pt",
          pathlib.Path(r"E:\模型权重备份\_sft250m\sft250m-r19b.pt")):
    if c.is_file():
        CKPT = c
        break
if CKPT is None:
    print("找不到 250M 权重，退而用随机初始化模型验证正确性")
    CKPT = None


def build():
    if CKPT is not None:
        raw = torch.load(CKPT, map_location="cpu", weights_only=False)
        meta = raw.get("meta") or {}
        cfg = meta.get("arch_cfg") or {}
        vocab = int(cfg.get("vocab", 65536))
        m = GPT500(vocab, d=int(cfg.get("d", 1536)), n_layer=int(cfg.get("layers", 32)),
                   n_head=int(cfg.get("heads", 12)), n_kv=int(cfg.get("kv_heads", 2)),
                   hidden=int(cfg.get("hidden", 5120)), max_seq=2048,
                   modern=(meta.get("arch", "modern") == "modern"),
                   tie=bool(cfg.get("tie", True)))
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in raw["model"].items()}
        m.load_state_dict(sd, strict=False)
        print(f"载入 {CKPT.name} · vocab {vocab}")
    else:
        m = GPT500(1024, d=256, n_layer=4, n_head=4, n_kv=2, hidden=768, max_seq=512,
                   modern=True, tie=True)
    m.eval()
    return m


@torch.no_grad()
def gen_nocache(model, ids, n):
    out = list(ids)
    x = torch.tensor([ids], dtype=torch.long)
    for _ in range(n):
        logits = model(x[:, -model_max(model):])      #: 无 cache：整段重算
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    return out


@torch.no_grad()
def gen_cache(model, ids, n):
    out = list(ids)
    x = torch.tensor([ids], dtype=torch.long)
    logits, past = model(x, use_cache=True)           #: prefill
    nxt = int(logits[0, -1].argmax())
    out.append(nxt)
    for _ in range(n - 1):
        x1 = torch.tensor([[nxt]], dtype=torch.long)
        logits, past = model(x1, past=past, use_cache=True)
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
    return out


def model_max(m):
    return getattr(getattr(m, "config", None), "block_size", 2048) or 2048


def main():
    torch.manual_seed(0)
    m = build()
    ids = [100 + i % 50 for i in range(24)]
    n = 32

    t0 = time.time()
    a = gen_nocache(m, ids, n)
    t1 = time.time()
    b = gen_cache(m, ids, n)
    t2 = time.time()

    same = a == b
    print(f"\n无 cache: {(t1-t0):.1f}s（{(t1-t0)/n*1000:.0f} ms/token）")
    print(f"有 cache: {(t2-t1):.1f}s（{(t2-t1)/n*1000:.0f} ms/token）")
    print(f"加速比: {(t1-t0)/max(t2-t1,1e-9):.2f}×")
    print(f"输出一致: {'✅ 逐 token 相同' if same else '❌ 不一致'}")
    if not same:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(f"  首个分歧在第 {i} 个 token: {x} vs {y}")
                break
        print(f"  无cache: {a[-12:]}")
        print(f"  有cache: {b[-12:]}")


if __name__ == "__main__":
    main()
