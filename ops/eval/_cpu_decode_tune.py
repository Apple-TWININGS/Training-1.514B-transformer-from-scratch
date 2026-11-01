"""本机 CPU 解码调参：一次载入，扫「线程数 / denormal / bf16 / int8」四轴。

背景：worker 的那台机器解码很快（它已经吃上了 KV cache），本机页面慢。KV cache 已经
在 `research.pretrain500.Cached500` 里接好（同一份权重 2.06×），剩下的是**每 token 的
固定开销**——本机是 i7-1260P（12 核 16 线程，Alder Lake：P 核 + E 核混排），线程数和
数值格式都可能比"越多越好"更差。

做法上刻意保守：
- 每一档都用**同一段题面 + 贪心解码**（不是随机采样），只比速度；
- 除 int8 之外的所有档位都要求**输出 token 与基准逐个相同**（bf16 会改数值，单列出来
  报差异 token 数，不会因为"看起来还行"就当成等价）；
- int8 只报速度与文本，**不当默认**：真模型上量化误差要吃 A/B 才能定。

跑法::

    python ops/eval/_cpu_decode_tune.py --ckpt checkpoints/n336/N336S6.pt --steps 32

输出写 `docs/evidence-20261029/cpu_decode_tune.json`。
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import sys
import time

PROJECT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import torch  # noqa: E402

from research.pretrain500 import GPT500, wrap_cached  # noqa: E402

OUT = PROJECT / "docs" / "evidence-20261029" / "cpu_decode_tune.json"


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
    m.load_state_dict(raw["model"], strict=False)
    m.eval()
    return m, dict(raw["meta"])


def prompt_ids(n: int) -> list[int]:
    try:
        from research import tok65k  # noqa: PLC0415

        hint = PROJECT / "docs" / "doc-index" / "_tok65k.json"
        b = tok65k.load(str(hint) if hint.is_file() else None, eos_id=1)
        return (b.encode("问：什么是内存泄漏？为什么会出现，怎么排查？") * 4)[:n]
    except Exception:  # noqa: BLE001
        g = torch.Generator().manual_seed(0)
        return torch.randint(0, 1000, (n,), generator=g).tolist()


def decode(m, ids: list[int], steps: int, *, bf16: bool) -> tuple[list[int], float]:
    """带 cache 的贪心解码，返回 (整段 token, 秒)。"""
    w = wrap_cached(m)
    seq = list(ids)
    past = None
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        for _ in range(steps):
            cur = torch.tensor([seq if past is None else seq[-1:]], dtype=torch.long)
            logits, past = w(cur, past)
            seq.append(int(logits[0, -1].argmax()))
    return seq, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="本机 CPU 解码调参")
    ap.add_argument("--ckpt", default=str(PROJECT / "checkpoints" / "n336" / "N336S6.pt"))
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--prompt", type=int, default=32)
    ap.add_argument("--threads", default="4,8,12,16")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    ckpt = pathlib.Path(a.ckpt)
    m, meta = build(ckpt)
    ids = prompt_ids(a.prompt)
    n_par = sum(p.numel() for p in m.parameters())
    print(f"载入 {ckpt.name} · {n_par/1e6:.1f}M · {meta.get('arch')} · "
          f"{torch.__version__} · cpu {os.cpu_count()} 逻辑核")

    rows = []
    base = None
    for threads, flush, bf16 in itertools.product(
            [int(t) for t in a.threads.split(",")], [False, True], [False, True]):
        torch.set_num_threads(threads)
        torch.set_flush_denormal(flush)
        seq, sec = decode(m, ids, a.steps, bf16=bf16)
        rec = {"threads": threads, "flush_denormal": flush, "bf16": bf16,
               "ms_per_token": round(sec * 1000 / a.steps, 1),
               "tok_per_s": round(a.steps / sec, 2)}
        if not bf16 and not flush:
            base = seq
        if base is not None:
            same = sum(1 for x, y in zip(seq, base) if x == y)
            rec["tokens_identical"] = f"{same}/{len(base)}"
        rows.append(rec)
        print(f"threads {threads:2d} flush {int(flush)} bf16 {int(bf16)} → "
              f"{rec['ms_per_token']:6.1f} ms/token · {rec['tok_per_s']:5.2f} tok/s · "
              f"同基准 {rec.get('tokens_identical', '-')}")

    #: int8 动态量化单独一档：速度诱人，但**改了数值**，只报数不当默认。
    torch.set_num_threads(int(a.threads.split(",")[-1]))
    try:
        q = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        q.eval()
        seq_q, sec_q = decode(q, ids, a.steps, bf16=False)
        same = sum(1 for x, y in zip(seq_q, base) if x == y) if base else 0
        rec = {"int8_dynamic": True, "threads": int(a.threads.split(",")[-1]),
               "ms_per_token": round(sec_q * 1000 / a.steps, 1),
               "tok_per_s": round(a.steps / sec_q, 2),
               "tokens_identical": f"{same}/{len(base) if base else 0}"}
        rows.append(rec)
        print(f"int8 动态量化 → {rec['ms_per_token']:6.1f} ms/token · "
              f"{rec['tok_per_s']:5.2f} tok/s · 同基准 {rec['tokens_identical']}（有损，仅参考）")
    except Exception as e:  # noqa: BLE001
        print(f"int8 量化跳过：{type(e).__name__}: {e}")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ckpt": str(ckpt.relative_to(PROJECT)), "steps": a.steps,
               "torch": torch.__version__, "cpu": "i7-1260P 12C/16T",
               "rows": rows}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    best = max(rows, key=lambda r: r["tok_per_s"])
    print(f"最快档：threads {best.get('threads')} flush {int(best.get('flush_denormal', 0))} "
          f"bf16 {int(best.get('bf16', 0))} int8 {int(best.get('int8_dynamic', 0))} → "
          f"{best['tok_per_s']} tok/s")
    print(f"已写入 {out.relative_to(PROJECT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
