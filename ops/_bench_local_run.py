# -*- coding: utf-8 -*-
"""在**本机**把一整把尺子跑完（走 `webchat` 的载入与解码，不经过网页服务）。

为什么不用 HTTP 接口：`/bench/run` 和聊天共用一把生成锁，跑分期间用户的
页面会被堵住（实测过：页面一直转圈）。这里直接 import `webchat`，用自己的进程
和锁，页面完全不受影响。

用法：
    python ops/_bench_local_run.py xlSFv3ctl xlv11 --out-dir D:\\my_projects\\_dsh_gpu
产物：`<out-dir>/_bench_local_<arm>.jsonl`（一行一题，字段与盒子上的跑分一致）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))
sys.path.insert(0, str(G))

N_TOKENS = 256          # 与盒子上的「干净一遍」同口径


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--out-dir", default=str(G))
    ap.add_argument("--bench", default=str(R / "docs" / "bench" / "bench200.json"))
    ap.add_argument("--n", type=int, default=N_TOKENS)
    ap.add_argument("--only", default="", help="只跑这些题号（逗号分隔）")
    a = ap.parse_args()

    import webchat  # noqa: PLC0415

    items = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    if a.only:
        want = {int(x) for x in a.only.split(",") if x.strip()}
        items = [it for it in items if it["id"] in want]

    for arm in a.arms:
        out = pathlib.Path(a.out_dir) / f"_bench_local_{arm}.jsonl"
        #: **断点续跑**：已经有产物的题号跳过（这条跑一次要 10 分钟，中途被杀很常见）
        done: set[int] = set()
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        done.add(json.loads(line)["qid"])
                    except Exception:               # noqa: BLE001
                        pass
            print(f"{arm}: 已有 {len(done)} 题，续跑剩下的", flush=True)
        todo = [it for it in items if it["id"] not in done]
        t0 = time.time()
        with webchat._LOCK:
            model, bundle, eos_id = webchat._load(arm)
            print(f"===== {arm} 已载入（eos={eos_id}），{len(todo)} 题待跑", flush=True)
            for k, it in enumerate(todo, 1):
                prompt = "问：" + it["q"] + "\n答："
                cap = int(a.n or it.get("max_tok") or 64)
                try:
                    evs = list(webchat._gen_events(
                        model, bundle, prompt, cap, 3, temp=0.0, seed=1,
                        eos_id=eos_id, rep_penalty=1.0, stream=False))
                    done = next((p for kind, p in evs if kind == "done"), None)
                    text, meta = done if done else ("", {})
                except Exception as e:                     # noqa: BLE001
                    text, meta = f"（生成失败：{type(e).__name__}）", {"stop_why": "error"}
                rec = {"model": arm, "qid": it["id"], "dim": it["dim"], "cls": it["cls"],
                       "q": it["q"], "text": text, "max_tok": cap,
                       "no_repeat": 3, "tpl": "qa", "prompt_exact": prompt,
                       **{kk: meta.get(kk) for kk in ("n_tokens", "stop_why")}}
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if k % 25 == 0:
                    print(f"  {k}/{len(todo)} · {(time.time() - t0) / k:.1f}s/题", flush=True)
        print(f"→ {out} · 用时 {(time.time() - t0) / 60:.1f} 分", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
