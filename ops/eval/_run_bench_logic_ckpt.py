"""直接对 ckpt 跑 bench_logic 16 题，输出答案 jsonl（供 _bench_logic_eval.py 离线判分）。

为什么不用 webchat
------------------
webchat 的 MODELS 里没有新 ckpt，改它要重启服务；而这里只需要跑 16 题，
直接加载权重更省事，也不会和训练抢服务端口。

用法（在 002 上）：
    python _run_bench_logic_ckpt.py --ckpt /root/autodl-tmp/ckpt_arm_v7b.pt \
        --out /root/autodl-tmp/answers_arm_v7b.jsonl --n 120 --temp 0.8
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch
from tokenizers import Tokenizer

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500          # noqa: E402

BENCH = pathlib.Path("/root/repo/docs/bench/bench_logic.json")
TOK = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")


def build_from_meta(ck: dict):
    meta = ck.get("meta") or {}
    cfg = meta.get("arch_cfg") or {}
    if not cfg:
        raise SystemExit("ckpt 里没有 meta.arch_cfg，无法重建结构")
    #: GPT500 的位置参数是全部必填（含 max_seq），不能只传部分
    return GPT500(vocab=cfg.get("vocab", 65536),
                  d=cfg["d"], n_layer=cfg["layers"], n_head=cfg["heads"],
                  n_kv=cfg["kv_heads"], hidden=cfg["hidden"],
                  max_seq=cfg.get("max_seq", 4096),
                  modern=True, tie=cfg.get("tie", True))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=120, help="最多生成多少 token")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tpl", default="qa")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    tk = Tokenizer.from_file(str(TOK))
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    model = build_from_meta(ck).cuda().eval()
    sd = ck.get("model") or ck.get("model_state") or ck
    model.load_state_dict(sd, strict=False)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"载入 {a.ckpt} · {n_par/1e9:.3f}B 参数")

    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    out_path = pathlib.Path(a.out)
    n_done = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for it in bench["items"]:
            prompt = "问：" + it["q"] + "\n答："
            ids = tk.encode(prompt).ids
            x = torch.tensor([ids], dtype=torch.long, device="cuda")
            t0 = time.time()
            #: GPT500.forward 只在 use_cache=True 时返回 (logits, past)，
            #: 否则只返回 logits —— 所以要兼容两种返回值形状。
            cur = x
            for _ in range(a.n):
                with torch.no_grad():
                    out = model(cur)
                logits = out[0] if isinstance(out, tuple) else out
                nxt = logits[:, -1:, :].argmax(-1)
                cur = torch.cat([cur, nxt], dim=1)
                if int(nxt) == 1:
                    break
            gen = cur[0, x.shape[1]:]
            text = tk.decode([int(t) for t in gen], skip_special_tokens=True)
            fh.write(json.dumps({"id": it["id"], "type": it["type"], "q": it["q"],
                                 "answer": text, "sec": round(time.time()-t0, 1)},
                                ensure_ascii=False) + "\n")
            fh.flush()
            n_done += 1
            print(f"  {it['id']} {len(text):4d} 字 {time.time()-t0:5.1f}s", flush=True)
    print(f"\n{n_done} 题 → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
