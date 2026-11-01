"""量一个**真实页面臂**接上 KV cache 之后到底快多少（本机 CPU，和聊天页同一条路径）。

为什么单独写一个：`ops/eval/_kvcache_verify.py` 量的是 1B（`GPT500` d1536/32 层），
而聊天页面上跑的是 500M（d1280/24 层）和更小的臂。这两者的加速比不一样 ——
小模型每步的计算占比更小、`cat` 与内存搬运占比更大，所以不能拿 1B 的数去顶。

判据两条，缺一不可：
1. **逐 token 相同**：有 cache 与无 cache 的贪心解码输出完全一致（不是"差不多"）；
2. 每 token 的墙钟时间真的降下来。

跑法（本机 CPU，约 1-2 分钟）::

    python ops/eval/_kv_page_bench.py                       # 默认 M500L_S16
    python ops/eval/_kv_page_bench.py --ckpt checkpoints/n336/N336_S6.pt --steps 32

输出写 `docs/evidence-20261029/kv_page_bench.json`。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

PROJECT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import torch  # noqa: E402

from research.pretrain500 import GPT500, wrap_cached  # noqa: E402

OUT = PROJECT / "docs" / "evidence-20261029" / "kv_page_bench.json"
DEFAULT_CKPT = PROJECT / "checkpoints" / "m500l" / "M500L_S16.pt"


def build(ckpt: pathlib.Path):
    """照 `ops/chat/webchat.py` 的 `_load` 一模一样地建模型（同一份 arch_cfg 解读）。"""
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    ac = dict((raw.get("meta") or {})["arch_cfg"])
    wpe = (raw.get("model") or {}).get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else 4096
    m = GPT500(vocab=int(ac.get("vocab") or 65536), d=int(ac["d"]),
               n_layer=int(ac["layers"]), n_head=int(ac["heads"]),
               n_kv=int(ac["kv_heads"]), hidden=int(ac["hidden"]),
               max_seq=max_seq, modern=(raw["meta"].get("arch") != "legacy"),
               tie=bool(ac["tie"]))
    missing, unexpected = m.load_state_dict(raw["model"], strict=False)
    m.eval()
    return m, list(missing), list(unexpected), dict(raw["meta"])


def prompt_ids(n: int) -> list[int]:
    """尽量用真分词器造题面；拿不到就用固定随机 id（只影响内容，不影响计时）。"""
    try:
        from research import tok65k  # noqa: PLC0415

        hint = PROJECT / "docs" / "doc-index" / "_tok65k.json"
        b = tok65k.load(str(hint) if hint.is_file() else None, eos_id=1)
        ids = b.encode("问：什么是内存泄漏？为什么会出现，怎么排查？")
        return (ids * 4)[:n]
    except Exception:  # noqa: BLE001
        g = torch.Generator().manual_seed(0)
        return torch.randint(0, 1000, (n,), generator=g).tolist()


def bench_plain(m, ids: list[int], steps: int) -> tuple[list[int], float]:
    """改动前的行为：每次把整段重算（页面里 `_Flat500` 返回 `(logits, None)` 就是这个）。"""
    seq = list(ids)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(steps):
            logits = m(torch.tensor([seq], dtype=torch.long))
            seq.append(int(logits[0, -1].argmax()))
    return seq, time.perf_counter() - t0


def bench_cached(m, ids: list[int], steps: int) -> tuple[list[int], float]:
    """改动后：prefill 一次，之后每步只算一个新 token。"""
    w = wrap_cached(m)
    seq = list(ids)
    past = None
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(steps):
            cur = torch.tensor([seq if past is None else seq[-1:]], dtype=torch.long)
            logits, past = w(cur, past)
            seq.append(int(logits[0, -1].argmax()))
    return seq, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="量真实页面臂的 KV cache 加速")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--prompt", type=int, default=32)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    ckpt = pathlib.Path(a.ckpt)
    m, missing, unexpected, meta = build(ckpt)
    n_par = sum(p.numel() for p in m.parameters())
    ids = prompt_ids(a.prompt)
    print(f"载入 {ckpt.name} · {n_par/1e6:.1f}M 参数 · arch {meta.get('arch')} · "
          f"missing {len(missing)} / unexpected {len(unexpected)}")

    plain_seq, plain_s = bench_plain(m, ids, a.steps)
    cached_seq, cached_s = bench_cached(m, ids, a.steps)
    assert cached_seq == plain_seq, "有 cache 与无 cache 输出不一致 —— 不能上页面"

    n_new = a.steps
    rec = {
        "ckpt": str(ckpt.relative_to(PROJECT)) if ckpt.is_relative_to(PROJECT) else str(ckpt),
        "arch": meta.get("arch"), "params": n_par,
        "prompt_tokens": len(ids), "new_tokens": n_new,
        "ms_per_token_plain": round(plain_s * 1000 / n_new, 1),
        "ms_per_token_cached": round(cached_s * 1000 / n_new, 1),
        "speedup": round(plain_s / cached_s, 2),
        "tokens_identical": True,
        "missing_keys": len(missing), "unexpected_keys": len(unexpected),
        "where": "laptop CPU · 与 ops/chat/webchat.py 同一条 _load 路径",
    }
    print(f"无 cache {rec['ms_per_token_plain']} ms/token · "
          f"有 cache {rec['ms_per_token_cached']} ms/token · "
          f"**{rec['speedup']}×**（{n_new} 个新 token，逐 token 相同）")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if out.is_file():
        try:
            rows = json.loads(out.read_text(encoding="utf-8"))
            rows = rows if isinstance(rows, list) else [rows]
        except json.JSONDecodeError:
            rows = []
    rows = [r for r in rows if r.get("ckpt") != rec["ckpt"]] + [rec]
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已写入 {out.relative_to(PROJECT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
