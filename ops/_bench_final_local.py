# -*- coding: utf-8 -*-
"""期末考：把**本地**的臂（我们自己的 SFT 权重）在期末卷上跑一遍。

为什么在本机跑：老盒子上只放了几条补课臂的权重（L1–L5、v4xl 与 v3 系列），
`xlv16/xlv17/xlv11/xlclong/xlv8` 这些只有本机有；上传 1.3 GB × 5 走 SFTP 要好几小时。

代价是本机 CPU（约 8 tok/s、无 KV cache），所以按"每题一次前向"的朴素实现计时长一点。
断点续跑：产物按题号去重，中断后重跑会接着来。

用法：python ops/_bench_final_local.py --arms xlv16,xlv17,... [--limit 118]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

R = pathlib.Path(__file__).resolve().parent.parent
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
sys.path.insert(0, str(R))

WEIGHTS = pathlib.Path(r"D:\my_projects\_sft250m")


def load(path: pathlib.Path):
    from models.gpt import GPT, GPTConfig  # noqa: PLC0415
    from research.sample import resolve_tokenizer  # noqa: PLC0415
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg = GPTConfig(**cfg) if isinstance(cfg, dict) else cfg
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    bundle = resolve_tokenizer(ck["meta"])
    eos = int((ck["meta"].get("posttrain") or {}).get("eos_id") or bundle.vocab_size)
    return model, bundle, eos


def gen(model, bundle, prompt: str, n: int, eos: int, no_repeat: int = 3) -> dict:
    ids = bundle.encode(prompt)
    x = torch.tensor([ids])
    out, why = [], "full"
    with torch.no_grad():
        for _ in range(n):
            logits = model(x)[0][:, -1, :].float()
            if no_repeat and len(out) >= no_repeat:
                tail = tuple(out[-(no_repeat - 1):])
                for i in range(len(out) - no_repeat + 1):
                    if tuple(out[i:i + no_repeat - 1]) == tail:
                        logits[0, out[i + no_repeat - 1]] = float("-inf")
            nxt = int(logits.argmax(-1))
            if nxt == eos:
                why = "eos"
                break
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    return {"text": bundle.decode(out), "n_tokens": len(out), "stop_why": why}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--bench", default=str(R / "docs" / "bench" / "bench_final.json"))
    ap.add_argument("--cap", type=int, default=128)
    ap.add_argument("--out-dir", default=str(G))
    a = ap.parse_args()

    items = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        cand = WEIGHTS / f"sftXL-{arm}.pt"
        if not cand.exists():
            cand = WEIGHTS / f"sft250m-{arm}.pt"
        if not cand.exists():
            print(f"  {arm}: 没有权重，跳过")
            continue
        out = pathlib.Path(a.out_dir) / f"_final_{arm}.jsonl"
        done = set()
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        done.add(json.loads(line)["qid"])
                    except Exception:                       # noqa: BLE001
                        pass
        todo = [it for it in items if it["id"] not in done]
        if not todo:
            print(f"  {arm}: 已经跑完 {len(done)} 题")
            continue
        model, bundle, eos = load(cand)
        print(f"===== {arm} 载入完成（eos={eos}）· 待跑 {len(todo)} 题", flush=True)
        t0 = time.time()
        for k, it in enumerate(todo, 1):
            cap = min(a.cap, int(it.get("max_tok") or 64))
            r = gen(model, bundle, "问：" + it["q"] + "\n答：", cap, eos)
            rec = {"model": arm, "qid": it["id"], "dim": it["dim"], "cls": it["cls"],
                   "q": it["q"], "text": r["text"], "max_tok": cap, "no_repeat": 3,
                   "tpl": "qa", "n_tokens": r["n_tokens"], "stop_why": r["stop_why"]}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if k % 20 == 0:
                print(f"  {k}/{len(todo)} · {(time.time() - t0) / k:.2f}s/题", flush=True)
        print(f"→ {out} · {(time.time() - t0) / 60:.1f} 分", flush=True)
        del model
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
