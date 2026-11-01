# -*- coding: utf-8 -*-
"""效率轴（SHIFT 的 F/T 轴）：**tokens/s + 峰值内存**，本机 CPU 实测。

为什么必须测：小模型是拿去端侧跑的，「答得对」只是半张卷子；同样 336M 的两条臂，
如果一条 9 tok/s、另一条 4 tok/s，那它们的部署价值差一倍。
本机是 16 核 CPU、无 GPU —— 这就是「断网、无显卡、只有 CPU」的端侧上限参照。

量三件事：
    load_s      权重从盘上到能算第一 token 的时间（冷启动延迟）
    decode_tps  纯生成速度（固定提示词 + 固定 64 token，贪心，同样的解码政策）
    peak_rss_mb 进程峰值内存（`psutil` 采进程 RSS，不看显存）

用法： python ops/_bench_efficiency.py xlv16 xlv17 r22L --out docs/bench/效率-本机.md
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import psutil

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
sys.path.insert(0, r"D:\my_projects\_dsh_gpu")

PROMPT = "问：什么是大模型？\n答："
N_TOKENS = 64


def peak_rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1024 / 1024


def measure(arm: str) -> dict:
    import webchat  # noqa: PLC0415  这里才 import：它要载 torch，很重

    base = peak_rss_mb()
    t0 = time.time()
    with webchat._LOCK:
        model, bundle, eos_id = webchat._load(arm)
        load_s = time.time() - t0
        after_load = peak_rss_mb()
        #: 预热一次（第一次前向要建 kernel），再正式计时
        list(webchat._gen_events(model, bundle, PROMPT, 4, 3, temp=0.0, seed=1,
                                 eos_id=eos_id, rep_penalty=1.0, stream=False))
        t1 = time.time()
        out = None
        for kind, payload in webchat._gen_events(model, bundle, PROMPT, N_TOKENS, 3,
                                                temp=0.0, seed=1, eos_id=eos_id,
                                                rep_penalty=1.0, stream=False):
            if kind == "done":
                out = payload
        dt = time.time() - t1
        text, meta = out if out else ("", {})
        n = int(meta.get("n_tokens") or 0)
        peak = peak_rss_mb()
    return {"arm": arm, "load_s": round(load_s, 1),
            "decode_s": round(dt, 2), "n_tokens": n,
            "decode_tps": round(n / dt, 2) if dt > 0 else 0.0,
            "rss_load_mb": round(after_load, 0), "peak_rss_mb": round(peak, 0),
            "rss_delta_mb": round(peak - base, 0),
            "sample": str(text)[:40], "stop_why": meta.get("stop_why")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = []
    for arm in a.arms:
        try:
            r = measure(arm)
        except Exception as e:                             # noqa: BLE001
            print(f"  {arm}: 失败 {type(e).__name__}: {e}")
            continue
        rows.append(r)
        print(f'  {r["arm"]:<10} 载入 {r["load_s"]:>5.1f}s · 生成 {r["decode_tps"]:>6.2f} tok/s'
              f' · 峰值内存 {r["peak_rss_mb"]:>7.0f} MB · 例：{r["sample"]}')
    store = R / "docs" / "bench" / "_efficiency.json"
    keep = {}
    if store.exists():
        keep = json.loads(store.read_text(encoding="utf-8"))
    for r in rows:
        keep[r["arm"]] = r
    store.write_text(json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [keep[k] for k in sorted(keep)]
    print(f"（累计 {len(rows)} 个臂）")
    if a.out and rows:
        L = ["# 效率轴：本机 CPU 实测（tokens/s 与峰值内存）", "",
             "> 机器：16 核 CPU / 无 GPU / Windows · torch 2.11 CPU 版 · 贪心 + 硬禁 3-gram · "
             f"固定提示词 `{PROMPT.strip()}`、目标 {N_TOKENS} token", "",
             "| 臂 | 冷启动 | 生成速度 | 峰值内存 | 增量内存 | 停因 |",
             "|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f'| `{r["arm"]}` | {r["load_s"]} s | **{r["decode_tps"]} tok/s** | '
                     f'{r["peak_rss_mb"]:.0f} MB | +{r["rss_delta_mb"]:.0f} MB | {r["stop_why"]} |')
        L += ["", "口径说明：", "",
              "- **tokens/s** 是纯 decode（已预热一次），不含载入；同一台机器上比才有意义。",
              "- **峰值内存** 是进程 RSS，包含 torch 框架本身的约 300–400 MB，所以看**增量**更接近「模型有多重」。",
              "- 端侧可行性按 SHIFT 的分档看：增量内存 < 2 GB 属「树莓派/IoT」档，2–4 GB 属「手机」档。",
              "- ⚠️ 我们的臂是 fp32 权重（`.pt`），**没有做 int8/int4 量化** —— 量化后内存约可再降 3–4 倍，"
              "这条不测就没有数，不写「应该差不多」。"]
        pathlib.Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
        print(f"→ {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
