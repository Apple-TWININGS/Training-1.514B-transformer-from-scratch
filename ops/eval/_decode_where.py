"""把「一个 token 的 145 ms」拆开：到底花在搬运、算子调度，还是真算力上。

用户（2026-10-30 03:30）的质疑很具体：500M 在 i7-1260P 上应该能跑 10–20 tok/s，
而页面实测 ~7 tok/s。这个脚本不辩论，只给四个数：

1. **形状证据**：第 2、3 步喂进模型的 `cur` 是不是 `[1, 1]`、`past` 是不是每层一对
   `(k, v)` 且长度在长 —— 证明 cache 真的在用（而不是「改了等于没改」）。
2. **每 token 墙钟**：prefill / decode 分开计时。
3. **bf16 权重**：把权重降一半字节，看是否变成带宽瓶颈（输出是否逐 token 相同）。
4. **算子级归因**：`torch.profiler` 里 self CPU time 前 12 项 —— 如果时间均匀散在
   几百个小算子上，那就是调度开销，不是算力；如果能压到一个大 matmul 上，那才是带宽。

跑法（本机 CPU，约 3–6 分钟）::

    python ops/eval/_decode_where.py
    python ops/eval/_decode_where.py --ckpt checkpoints/m500l/M500L_S16.pt --steps 32

输出写 `docs/evidence-20261030/decode_where.json`，并逐行打印给人看。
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

OUT = PROJECT / "docs" / "evidence-20261030" / "decode_where.json"
DEFAULT_CKPT = PROJECT / "checkpoints" / "m500l" / "M500L_S16.pt"


def build(ckpt: pathlib.Path):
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
    return m, list(missing), list(unexpected), dict(raw["meta"]), ac


def prompt_ids(ckpt: pathlib.Path, n: int = 28) -> list[int]:
    """用真分词器造题面；拿不到就退化成固定 id（只影响内容、不影响计时）。"""
    try:
        sys.path.insert(0, str(PROJECT / "research"))
        from research import tok65k  # noqa: PLC0415

        hint = PROJECT / "docs" / "doc-index" / "_tok65k.json"
        if hint.is_file():
            b = tok65k.load(str(hint), eos_id=1)
            ids = list(b.encode("问：为什么我的 Python 跑得比 C++ 还快？\n答："))
            return ids[:n] if len(ids) >= 8 else ids + [1] * (8 - len(ids))
    except Exception:  # noqa: BLE001
        pass
    return [1000 + (i * 37) % 60000 for i in range(n)]


def decode_loop(model, ids: list[int], steps: int, tag: str = "", trace_steps: int = 0,
                keep_logits: bool = False):
    """贪婪解码 steps 步，返回 (ms_per_token, prefill_ms, toks, shape_notes, logits_list)。"""
    x = torch.tensor([ids], dtype=torch.long)
    notes: list[str] = []
    logits_list: list[torch.Tensor] = []
    past = None
    with torch.inference_mode():
        model(x)                                  # 预热 + prefill 计时单独做
        t0 = time.perf_counter()
        model(x)
        prefill_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        n_done = 0
        for i in range(steps):
            cur = x[:, -1:] if past is not None else x
            if trace_steps and i < trace_steps:
                nk = len(past) if past is not None else 0
                notes.append(f"step{i}: cur={tuple(cur.shape)} past_layers={nk}"
                             + (f" k0={tuple(past[0][0].shape)}" if nk else ""))
            out = model(cur, past)
            if isinstance(out, tuple):
                logits, past = out
            else:                                      # 没有 cache 的路径
                logits, past = out, None
            nxt = int(logits[:, -1:].argmax(-1).item())
            if keep_logits:
                logits_list.append(logits[:, -1].float().clone())
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            n_done += 1
        dt = time.perf_counter() - t0
    return (dt * 1000 / max(1, n_done), prefill_ms, n_done, notes, logits_list)


def profile_one_step(model, ids: list[int], steps: int = 8):
    """用 profiler 量 decode 阶段：self CPU time 前 12 项。"""
    x = torch.tensor([ids], dtype=torch.long)
    past = None
    with torch.inference_mode():
        model(x)
        out = model(x)
        if isinstance(out, tuple):
            _, past = out
        for _ in range(3):                          # 预热几步，避免首步 compile/alloc 干扰
            cur = x[:, -1:]
            logits, past = model(cur, past)
            nxt = int(logits[:, -1:].argmax(-1).item())
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
        from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(steps):
                cur = x[:, -1:]
                logits, past = model(cur, past)
                nxt = int(logits[:, -1:].argmax(-1).item())
                x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    evts = sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)[:12]
    total = sum(e.self_cpu_time_total for e in prof.key_averages())
    return [{"op": e.key, "self_ms": round(e.self_cpu_time_total / 1000 / steps, 3),
             "share_pct": round(100 * e.self_cpu_time_total / max(1.0, total), 1),
             "calls_per_token": round(e.count / steps, 1)} for e in evts], \
        round(total / 1000 / steps, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description="把单 token 的耗时拆开：形状 / 墙钟 / bf16 / 算子归因")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--threads", type=int, default=0, help="0 = 不动当前设置")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)
    ckpt = pathlib.Path(a.ckpt)
    if not ckpt.is_absolute():
        ckpt = PROJECT / ckpt
    m, missing, unexpected, meta, ac = build(ckpt)
    ids = prompt_ids(ckpt)
    print(f"权重 {ckpt.name} · {sum(p.numel() for p in m.parameters())/1e6:.1f}M 参数"
          f" · modern={meta.get('arch') != 'legacy'} · missing={len(missing)}"
          f" · threads={torch.get_num_threads()} · 题面 {len(ids)} token", flush=True)

    w = wrap_cached(m)
    ms, prefill, n, notes, _ = decode_loop(w, ids, a.steps, trace_steps=3)
    print(f"\n[cache] decode {ms:.1f} ms/token = {1000/ms:.2f} tok/s · prefill {prefill:.0f} ms")
    for line in notes:
        print("        " + line)

    #: 无 cache 对照（应当明显更慢，且随步数增长）
    no_cache_ms, _, _, _, _ = decode_loop(m, ids, min(a.steps, 16))
    print(f"[无 cache] decode {no_cache_ms:.1f} ms/token = {1000/no_cache_ms:.2f} tok/s"
          f" · 加速比 {no_cache_ms/ms:.2f}×")

    rec = {"ckpt": ckpt.name, "params": sum(p.numel() for p in m.parameters()),
           "threads": torch.get_num_threads(), "prompt_tokens": len(ids), "steps": a.steps,
           "shape_evidence": notes,
           "fp32": {"ms_per_token": round(ms, 2), "tok_per_s": round(1000 / ms, 2),
                    "prefill_ms": round(prefill, 1)},
           "no_cache": {"ms_per_token": round(no_cache_ms, 2),
                        "tok_per_s": round(1000 / no_cache_ms, 2),
                        "speedup": round(no_cache_ms / ms, 2)}}

    if not a.no_bf16:
        try:
            mb = wrap_cached(build(ckpt)[0].to(torch.bfloat16))
            ms_b, _, _, _, lg_b = decode_loop(mb, ids, a.steps, keep_logits=True)
            ms_f, _, _, _, lg_f = decode_loop(wrap_cached(build(ckpt)[0]), ids, a.steps,
                                              keep_logits=True)
            same = sum(int((x.argmax() == y.argmax()).item()) for x, y in zip(lg_b, lg_f))
            print(f"[bf16]    decode {ms_b:.1f} ms/token = {1000/ms_b:.2f} tok/s"
                  f" · 逐 token 与 fp32 相同 {same}/{len(lg_f)}")
            rec["bf16"] = {"ms_per_token": round(ms_b, 2), "tok_per_s": round(1000 / ms_b, 2),
                           "same_tokens": same, "n": len(lg_f)}
        except Exception as e:  # noqa: BLE001
            print(f"[bf16]    失败：{type(e).__name__}: {e}")
            rec["bf16"] = {"error": f"{type(e).__name__}: {e}"}

    ops, total_ms = profile_one_step(w, ids, steps=6)
    print(f"\n[算子归因] 每 token {total_ms:.1f} ms，self CPU time 前 12：")
    for o in ops:
        print(f"        {o['self_ms']:7.2f} ms {o['share_pct']:5.1f}%  x{o['calls_per_token']:5.1f}"
              f"  {o['op'][:70]}")
    rec["profile"] = {"ms_per_token_total": total_ms, "top_ops": ops}

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"\n写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
