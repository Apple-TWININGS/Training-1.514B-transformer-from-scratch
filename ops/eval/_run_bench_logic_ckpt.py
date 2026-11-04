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
    """按 ckpt 自带的 meta 重建**正确架构**。

    ⚠️ 2026-11-04 踩过的坑：第一版无脑用 `modern=True`（RoPE+SwiGLU），
    但 M500L_S16 这条线是 **legacy**（`wpe.weight` 可学习位置嵌入、MLP 是
    `fc`+`proj`、`ln1.bias` 存在、`head` 不绑定）。再叠加 `strict=False`
    静默跳过所有不匹配的键 → 模型跑的是随机权重，输出中英混杂的词汤。

    正确做法：读 `meta.arch`，legacy 就用 `modern=False`。
    """
    meta = ck.get("meta") or {}
    cfg = meta.get("arch_cfg") or {}
    if not cfg:
        raise SystemExit("ckpt 里没有 meta.arch_cfg，无法重建结构")
    arch = (cfg.get("arch") or meta.get("arch") or "legacy").lower()
    modern = arch == "modern"
    print(f"  架构判定: {arch} → modern={modern} · tie={cfg.get('tie', False)}")
    return GPT500(vocab=cfg.get("vocab", 65536),
                  d=cfg["d"], n_layer=cfg["layers"], n_head=cfg["heads"],
                  n_kv=cfg["kv_heads"], hidden=cfg["hidden"],
                  max_seq=cfg.get("max_seq", 4096),
                  modern=modern, tie=bool(cfg.get("tie", False)))


def load_strict_report(model, sd: dict) -> None:
    """加载权重，并**显式报告**不匹配的键——不允许静默失败。"""
    own = model.state_dict()
    missing = [k for k in own if k not in sd]
    unexpected = [k for k in sd if k not in own]
    bad_shape = [(k, tuple(own[k].shape), tuple(sd[k].shape))
                 for k in own if k in sd and own[k].shape != sd[k].shape]
    if missing or unexpected or bad_shape:
        print(f"  ⚠️ 键不匹配：缺 {len(missing)} · 多 {len(unexpected)} · 形状不符 {len(bad_shape)}")
        for k in missing[:5]:
            print(f"     缺: {k}")
        for k in unexpected[:5]:
            print(f"     多: {k}")
        for k, a2, b2 in bad_shape[:5]:
            print(f"     形状: {k} 模型{a2} vs ckpt{b2}")
        if len(missing) > max(3, len(own) * 0.05):
            raise SystemExit(f"缺 {len(missing)}/{len(own)} 个键，架构不匹配，停止")
    else:
        print("  ✅ 权重键完全匹配")
    model.load_state_dict(sd, strict=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=120, help="最多生成多少 token")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tpl", default="qa")
    ap.add_argument("--no-repeat", type=int, default=3,
                    help="禁止 n-gram 重复（webchat 用 3）")
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    tk = Tokenizer.from_file(str(TOK))
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    model = build_from_meta(ck).cuda().eval()
    sd = ck.get("model") or ck.get("model_state") or ck
    load_strict_report(model, sd)          #: 不再静默 strict=False
    #: ckpt 里 head 是独立的（legacy untied），要一起载入
    head = ck.get("head")
    if head is not None and hasattr(model, "head"):
        model.head.load_state_dict(head, strict=False)
        print("  独立 head 已载入")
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
            #: ⚠️ 2026-11-04 修正：**必须带重复惩罚 + no-repeat-3gram + 温度**。
            #: 第一版只做了 argmax，结果每条回答都在「公开公开公开…」里循环——
            #: 这是贪心解码的典型退化，不是模型坏了。webchat 用的就是
            #: rep_penalty=1.15 / no_repeat=3 / temp=0.8，这里必须对齐口径。
            cur = x
            gen_ids: list[int] = []
            prompt_len = x.shape[1]
            with torch.no_grad():
                for _ in range(a.n):
                    out = model(cur[:, -(min(cur.shape[1], 1024)):])
                    logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :].float()
                    #: 重复惩罚（对已出现过的 token 降权）
                    if gen_ids and a.rep_penalty > 1.0:
                        uniq = torch.tensor(sorted(set(gen_ids)), device=logits.device)
                        vals = logits[0, uniq]
                        logits[0, uniq] = torch.where(vals > 0, vals / a.rep_penalty,
                                                     vals * a.rep_penalty)
                    #: 禁止 3-gram 重复
                    if a.no_repeat and len(gen_ids) >= a.no_repeat:
                        banned = set()
                        for i in range(len(gen_ids) - a.no_repeat + 1):
                            prefix = tuple(gen_ids[i:i + a.no_repeat - 1])
                            #: 找历史上该前缀之后出现过的 token，全部禁掉
                            for j in range(len(gen_ids) - a.no_repeat + 1):
                                if tuple(gen_ids[j:j + a.no_repeat - 1]) == prefix:
                                    banned.add(gen_ids[j + a.no_repeat - 1])
                        if banned:
                            logits[0, torch.tensor(sorted(banned), device=logits.device)] = -1e9
                    #: 温度采样
                    if a.temp and a.temp > 0:
                        probs = torch.softmax(logits / a.temp, dim=-1)
                        nxt = torch.multinomial(probs, 1)
                    else:
                        nxt = logits.argmax(-1, keepdim=True)
                    tid = int(nxt)
                    gen_ids.append(tid)
                    cur = torch.cat([cur, nxt], dim=1)
                    if tid == 1:
                        break
            gen = torch.tensor(gen_ids, dtype=torch.long)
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
